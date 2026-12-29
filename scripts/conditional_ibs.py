"""Conditional inverse-binomial scores, in bits, on canonical CSR edge IDs."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math
from typing import NamedTuple
import numpy as np
from numba import njit

import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from util.util import _graph_dijkstra, _graph_mix64, query_labels


def derive_seed(seed, *parts):
    """Deterministic independent namespaces, unaffected by run order or resumption."""
    payload = json.dumps([int(seed), *parts], separators=(",", ":"), default=str)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little") >> 1


class Scores(NamedTuple):
    entropies: np.ndarray
    inner_calls: np.ndarray
    capped: np.ndarray
    values: np.ndarray  # rows = sets, columns = paired outer replicates
    singleton_fraction: np.ndarray
    max_wait: np.ndarray


@njit(cache=True)
def _batch(
    u,
    v,
    weights,
    p,
    offsets,
    reverse,
    reverse_ids,
    directed,
    descending,
    derive,
    attr,
    seen_f,
    seen_b,
    dist_f,
    dist_b,
    parents_f,
    parents_b,
    pe_f,
    pe_b,
    source,
    target,
    labels,
    keys,
    ids,
    states,
    boolean,
    bound,
    first_stamp,
    active,
    counts,
    harmonic,
    block,
    limit,
):
    # Use bounded blocks to avoid wrapping the graph's uint32 visit stamps.
    empty_ids = np.empty(0, np.uint32)
    bloom = np.empty(0, np.uint64)
    stamp = first_stamp
    misses = 0
    keep = 0
    for idx in range(len(active)):
        i = active[idx]
        matched = False
        for _ in range(block):
            j = counts[i] + 1
            seed = _graph_mix64(keys[i] + np.uint64(j))
            distance, _, _, _ = _graph_dijkstra(
                u,
                v,
                weights,
                p,
                offsets,
                reverse,
                reverse_ids,
                directed,
                descending,
                derive,
                attr,
                source,
                target,
                seed,
                ids,
                states[i],
                -1,
                stamp,
                seen_f,
                seen_b,
                dist_f,
                dist_b,
                parents_f,
                parents_b,
                pe_f,
                pe_b,
                empty_ids,
                bloom,
            )
            stamp += 1
            counts[i] = j
            ans = int(distance >= 0 and (bound < 0 or distance <= bound)) if boolean else distance
            if ans == labels[i]:
                matched = True
                break
            harmonic[i] += 1.0 / j
            if j == limit:
                misses += 1
                break
        if not matched and counts[i] != limit:
            active[keep] = i
            keep += 1
    return keep, misses


def score_sets(
    graph, source, target, sets, *, task="shortest-path", max_hops=None, trials=128, seed=0, cap=None
):
    """Return conditional entropy per fixed set, with signed paired differences available.

    If cap is given, include the last harmonic term when all cap trials miss.
    The resulting estimator is truncated, not unbiased. In the absence of a
    cap, blocks continue until every replicate finds its own first match.
    """
    if isinstance(trials, bool) or not isinstance(trials, (int, np.integer)) or trials < 1:
        raise ValueError("trials must be a positive integer")
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, np.integer)) or cap < 1):
        raise ValueError("cap must be a positive integer or None")
    if max_hops is not None and max_hops < 0:
        raise ValueError("max_hops must be nonnegative")
    if graph.derive_probabilities:
        raise ValueError("IBS needs explicit edge probabilities")
    sets = [tuple(sorted(map(int, s))) for s in sets]
    if not sets:
        raise ValueError("At least one set is required")
    rng = np.random.default_rng(seed)
    outer, keys = rng.bit_generator.random_raw((2, trials))
    labels = np.asarray(
        query_labels(graph.sample_distances(source, target, outer), task, max_hops), dtype=np.int64
    )
    scores = np.zeros((len(sets), trials))
    total = np.zeros(len(sets), dtype=np.int64)
    capped = np.zeros_like(total)
    max_wait = np.zeros_like(total)
    fraction = np.zeros(len(sets))
    graph_args = (*graph._kernel_args(), *graph._workspace())
    for k, edges in enumerate(sets):
        if len(set(edges)) != len(edges):
            raise ValueError("Repeated edge in evidence")
        ids = np.asarray(edges, dtype=np.int64)
        states = graph.states_for_edges(outer, ids).astype(np.int8)
        if len(edges):
            packed = np.packbits(states, axis=1)
            _, sizes = np.unique(packed.view("V%d" % packed.shape[1]), return_counts=True)
            fraction[k] = np.count_nonzero(sizes == 1) / trials
        else:
            fraction[k] = float(trials == 1)
        counts = np.zeros(trials, dtype=np.int64)
        active = np.arange(trials, dtype=np.int64)
        block = 8
        while len(active):
            stamp = graph._reserve_stamps(len(active) * block)
            keep, misses = _batch(
                *graph_args,
                int(source),
                int(target),
                labels,
                keys,
                ids,
                states,
                task == "reachability",
                -1 if max_hops is None else int(max_hops),
                stamp,
                active,
                counts,
                scores[k],
                block,
                -1 if cap is None else int(cap),
            )
            capped[k] += misses
            active = active[:keep]
            block = min(1024, 2 * block)
        total[k] = counts.sum()
        max_wait[k] = counts.max()
    scores /= math.log(2)
    return Scores(scores.mean(axis=1), total, capped, scores, fraction, max_wait)
