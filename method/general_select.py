"""Select edge bundles from representative worlds for a fixed verification budget."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from itertools import combinations, islice
import heapq
import math
from numba import njit
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from util.util import (
    _graph_state,
    TASKS,
    SelectionResult,
    build_array_graph,
    grouped_categorical_entropy,
    load_catalog_graph,
    load_query_graph,
    measure_selection,
    parse_terminals,
    partition_ids,
    query_labels,
    run_selection_cli,
    selection_parser,
    validate_budget,
)
from scripts.conditional_ibs import derive_seed, score_sets

SCORING = ("mc", "plugin", "ibs")
SINGLETON_POOLS = ("all", "certificate")
GENERAL_POLICIES = ("legacy", "entropy")
WEIGHT_MODES = ("distance-stratified", "exact-probability")
ABSENT_WITNESS_LIMIT = 64


def resolve_policy(general_policy=None, singleton_pool=None):
    """Resolve the scoring policy and singleton pool."""
    if general_policy is None:
        general_policy = "entropy" if singleton_pool == "all" else "legacy"
    if singleton_pool is None:
        singleton_pool = "certificate" if general_policy == "legacy" else "all"
    if general_policy not in GENERAL_POLICIES or singleton_pool not in SINGLETON_POOLS:
        raise ValueError("Invalid GeneralSelect policy or singleton pool")
    if general_policy == "legacy" and singleton_pool != "certificate":
        raise ValueError(
            "Original GeneralSelect uses only certificate edges. Use --general-policy entropy for all edges."
        )
    return general_policy, singleton_pool


def add_policy_options(parser):
    parser.add_argument(
        "--general-policy",
        choices=GENERAL_POLICIES,
        help="GeneralSelect: legacy gain per edge (default) or entropy reduction per bundle",
    )
    parser.add_argument(
        "--singleton-pool",
        choices=SINGLETON_POOLS,
        help="Default: certificate in legacy mode, all in entropy mode. Explicit all implies entropy.",
    )


def _cached_witness(graph, source, target, seed, *, absent_limit, cache=None, mode=-1):
    """Reuse full-graph bidirectional searches within one preparation only."""
    key = (int(seed), int(absent_limit), mode)
    if cache is None:
        return graph.witness(source, target, seed, absent_limit=absent_limit, mode=mode)
    if key not in cache:
        cache[key] = graph.witness(source, target, seed, absent_limit=absent_limit, mode=mode)
    return cache[key]


def world_certificates(
    graph,
    source,
    target,
    seed,
    distance,
    *,
    task,
    max_hops=None,
    absent_limit=ABSENT_WITNESS_LIMIT,
    witness_cache=None,
):
    """Full signed witnesses; incomplete absent traces never become certificates.

    The graph's witness API uses bidirectional Dijkstra (or its descending-DAG
    specialization), reusing search arrays instead of a new one-sided traversal.
    """
    if source == target:
        return ()
    witness = _cached_witness(graph, source, target, seed, absent_limit=absent_limit, cache=witness_cache)
    if witness["distance"] != distance:
        raise RuntimeError("Certificate world differs from its sampled distance.")
    present = tuple(sorted({int(e) for e in witness["path"] if 0 < float(graph.p[e]) < 1}))
    absent = (
        tuple(sorted({int(e) for e in witness["absent"] if 0 < float(graph.p[e]) < 1}))
        if witness["absent_complete"]
        else ()
    )
    reachability = task == "reachability"
    positive = distance >= 0 and (not reachability or max_hops is None or distance <= max_hops)
    if not positive:
        return (("unreachable", (), absent),) if absent else ()
    if reachability:
        return (("reachable", present, ()),) if present else ()
    certificates = []
    if present:
        certificates.append(("upper", present, ()))
    if absent:
        certificates.append(("lower", (), absent))
    if present or absent:
        certificates.append(("union", present, absent))
    return tuple(certificates)


def _representative_worlds(distances, limit):
    """Allocate rows round-robin, prioritizing more frequent strata on ties in quota."""
    _, strata, counts = np.unique(distances, return_inverse=True, return_counts=True)
    rows = np.argsort(strata, kind="stable")
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    assigned = np.zeros(len(counts), dtype=np.intp)
    active = sorted(range(len(counts)), key=lambda i: (-counts[i], i))
    while limit and active:
        available = []
        for i in active[:limit]:
            assigned[i] += 1
            limit -= 1
            if assigned[i] < counts[i]:
                available.append(i)
        active = available
    for i in np.flatnonzero(assigned):
        weight = math.log(int(counts[i]) / (len(distances) * int(assigned[i])))
        for row in rows[starts[i] : starts[i] + assigned[i]]:
            yield int(row), weight


def _certificate_weights(
    graph,
    source,
    target,
    seeds,
    distances,
    eligible,
    *,
    task,
    max_hops,
    weight_mode,
    representatives,
    absent_limit=ABSENT_WITNESS_LIMIT,
    witness_cache=None,
    general_policy="legacy",
):
    """Stratify by distance for both tasks under the default policy."""
    weights = {}
    legacy = general_policy == "legacy"
    certificates = world_certificates if legacy else _complete_world_certificates
    strata = distances if legacy else query_labels(distances, task, max_hops)
    for row, log_mass in _representative_worlds(strata, representatives):
        records = certificates(
            graph,
            source,
            target,
            seeds[row],
            int(distances[row]),
            task=task,
            max_hops=max_hops,
            absent_limit=absent_limit,
            witness_cache=witness_cache,
        )
        for certificate in records:
            kind, present, absent = certificate
            if eligible is not None:
                present = tuple(edge for edge in present if edge in eligible)
                absent = tuple(edge for edge in absent if edge in eligible)
            if not present and not absent:
                continue
            certificate = kind, present, absent
            if weight_mode == "distance-stratified":
                weights[certificate] = np.logaddexp(weights.get(certificate, -math.inf), log_mass)
            elif certificate not in weights:
                present_mass = math.fsum(math.log(float(graph.p[e])) for e in present)
                absent_mass = math.fsum(math.log1p(-float(graph.p[e])) for e in absent)
                weights[certificate] = present_mass + absent_mass
    return weights


def _edge_log_importance(weights):
    """Log of sum_C(w(C)/|C|) for each edge in signed witness-derived bundles."""
    importance = {}
    for (_, present, absent), log_weight in weights.items():
        edges = set((*present, *absent))
        if not edges:
            continue
        share = log_weight - math.log(len(edges))
        for edge in edges:
            importance[edge] = float(np.logaddexp(importance.get(edge, -math.inf), share))
    return importance


class _PreparedCertificates:
    """Maintain canonical and importance-ranked edge orders for each support."""

    def __init__(self, weights, edge_log_importance):
        self.weights = weights
        self.edge_log_importance = edge_log_importance
        supports = {}
        entries = []
        for (kind, present, absent), log_weight in weights.items():
            support = frozenset((*present, *absent))
            orders = supports.get(support)
            if orders is None:
                canonical = tuple(sorted(support))
                ranked = tuple(sorted(canonical, key=lambda e: (-edge_log_importance.get(e, -math.inf), e)))
                orders = supports[support] = canonical, ranked
            entries.append((kind, *orders, log_weight))
        self.entries = tuple(entries)


def _screen_certificates(weights, selected, remaining, edge_log_importance, k_c, k_p, *, prepared=None):
    """Use the full subset count as the denominator even when k_p truncates enumeration."""
    from heapq import nsmallest

    if prepared is None:
        entries = (
            (kind, sorted(set((*present, *absent)) - selected), None, log_weight)
            for (kind, present, absent), log_weight in weights.items()
        )
    else:
        if prepared.weights is not weights or prepared.edge_log_importance is not edge_log_importance:
            raise ValueError("Prepared certificates belong to different weights or edge importance.")
        entries = (
            (kind, tuple(e for e in edges if e not in selected), ranked, log_weight)
            for kind, edges, ranked, log_weight in prepared.entries
        )

    by_kind = defaultdict(dict)
    for kind, residual, ranked_edges, log_weight in entries:
        if not residual:
            continue
        if len(residual) <= remaining:
            proposals = [tuple(residual)]
            candidate_count = 1
        else:
            candidate_count = math.comb(len(residual), remaining)
            if ranked_edges is None:
                residual.sort(key=lambda e: (-edge_log_importance.get(e, -math.inf), e))
            else:
                residual = tuple(e for e in ranked_edges if e not in selected)
            proposals = [tuple(sorted(edges)) for edges in islice(combinations(residual, remaining), k_p)]

        share = log_weight - math.log(candidate_count)
        scores = by_kind[kind]
        for proposal in proposals:
            scores[proposal] = np.logaddexp(scores.get(proposal, -math.inf), share)

    result = set()
    for scores in by_kind.values():
        result.update(
            nsmallest(k_c, scores, key=lambda edges: (math.log(len(edges)) - scores[edges], edges))
        )
    return result


def _maximal_candidates(candidates):
    """Prune strict subsets as a heuristic before scoring gain per edge."""
    maximal = []
    supports = []
    for proposal in sorted(candidates, key=lambda edges: (-len(edges), edges)):
        support = set(proposal)
        if not any(support < other for other in supports):
            maximal.append(proposal)
            supports.append(support)
    return maximal


class _EntropyScorer:
    """Cache sampled edge states and conditional entropies for one query."""

    def __init__(
        self,
        graph,
        seeds,
        labels,
        weights,
        *,
        max_state_bytes=32 * 1024 * 1024,
        max_entropy_entries=4096,
        max_prefix_bytes=8 * 1024 * 1024,
    ):
        self.graph, self.seeds, self.labels, self.weights = graph, seeds, labels, weights
        self._labels = np.asarray(labels, dtype=np.int64)
        self._weights = np.asarray(weights, dtype=float)
        self._class_count = int(self._labels.max()) + 1 if len(self._labels) else 0
        self._label_bits = max(0, self._class_count - 1).bit_length()
        self._unsigned_labels = self._labels.astype(np.uint64)
        self.max_state_bytes = max_state_bytes
        self.max_state_columns = 32768
        self.max_entropy_entries = max_entropy_entries
        self.columns = OrderedDict()
        self.state_bytes = 0
        self.entropies = OrderedDict()
        self.prefixes = OrderedDict()
        self.prefix_bytes = 0
        self.max_prefix_bytes = max_prefix_bytes
        self.max_prefix_entries = 128

    def state_columns(self, edges):
        """Return direct columns, without rebuilding an N-by-candidate matrix."""
        columns, missing = {}, []
        for edge in dict.fromkeys(edges):
            column = self.columns.get(edge)
            if column is None:
                missing.append(edge)
            else:
                columns[edge] = column
                self.columns.move_to_end(edge)
        if missing:
            new_states = self.graph.states_for_edges(self.seeds, missing)
            for edge, new_column in zip(missing, new_states.T):
                column = np.array(new_column, dtype=np.bool_, copy=True)
                columns[edge] = column
                column_bytes = len(self.seeds)
                if column_bytes > self.max_state_bytes:
                    continue
                while self.columns and (
                    self.state_bytes + column_bytes > self.max_state_bytes
                    or len(self.columns) >= self.max_state_columns
                ):
                    _, evicted = self.columns.popitem(last=False)
                    self.state_bytes -= evicted.nbytes
                self.columns[edge] = column
                self.state_bytes += column.nbytes
        return columns

    def states_for_edges(self, edges):
        """Compatibility matrix API; the selection loop uses columns directly."""
        columns = self.state_columns(edges)
        return (
            np.column_stack([columns[edge] for edge in edges])
            if len(edges)
            else np.empty((len(self.seeds), 0), dtype=np.bool_)
        )

    def cached_prefix(self, edges):
        keys = self.prefixes.get(edges)
        if keys is not None:
            self.prefixes.move_to_end(edges)
        return keys

    def prefix_keys(self, edges, columns):
        """The common selected-edge partition, encoded once for all proposals."""
        keys = self.cached_prefix(edges)
        if keys is not None:
            return keys
        keys = self.extend_keys(None, 0, edges, columns)
        if keys.nbytes <= self.max_prefix_bytes and len(edges) <= 256:
            while self.prefixes and (
                self.prefix_bytes + keys.nbytes > self.max_prefix_bytes
                or len(self.prefixes) >= self.max_prefix_entries
            ):
                _, evicted = self.prefixes.popitem(last=False)
                self.prefix_bytes -= evicted.nbytes
            self.prefixes[edges] = keys
            self.prefix_bytes += keys.nbytes
        return keys

    def extend_keys(self, prefix, prefix_length, bundle, columns):
        """Append observations while preserving partition_ids' exact key order."""
        length = prefix_length + len(bundle)
        if sys.byteorder == "little" and length <= 64:
            keys = np.zeros(len(self.seeds), np.uint64) if prefix is None else prefix.copy()
            for position, edge in enumerate(bundle, start=prefix_length):
                bit = 8 * (position // 8) + 7 - position % 8
                np.bitwise_or(keys, np.uint64(1 << bit), out=keys, where=columns[edge])
            return keys

        width = max(1, (length + 7) // 8)
        storage_width = next((size for size in (1, 2, 4, 8) if size >= width), width)
        packed = np.zeros((len(self.seeds), storage_width), dtype=np.uint8)
        if prefix is not None and prefix_length:
            prefix_width = (prefix_length + 7) // 8
            packed[:, :prefix_width] = prefix.view(np.uint8).reshape(len(self.seeds), -1)[:, :prefix_width]
        for position, edge in enumerate(bundle, start=prefix_length):
            column = packed[:, position // 8]
            np.bitwise_or(column, np.uint8(1 << (7 - position % 8)), out=column, where=columns[edge])
        dtype = np.dtype(f"u{storage_width}") if width <= 8 else np.dtype((np.void, width))
        return packed.view(dtype).reshape(-1)

    def cached_entropy(self, edges):
        value = self.entropies.get(edges)
        if value is not None:
            self.entropies.move_to_end(edges)
        return value

    def entropy(self, edges, states, index):
        """Compatibility scoring API for explicitly supplied world tables."""
        value = self.cached_entropy(edges)
        if value is not None:
            return value
        columns = {edge: np.asarray(states[:, index[edge]], dtype=np.bool_) for edge in edges}
        keys = self.extend_keys(None, 0, edges, columns)
        return self.entropy_from_keys(edges, keys)

    def entropy_from_keys(self, edges, keys):
        """Count observation/answer cells with at most one joint sort."""
        value = self.cached_entropy(edges)
        if value is not None:
            return value
        dense_limit = min(max(4096, 8 * len(self.seeds)), 1024 * 1024)
        if (
            sys.byteorder == "little"
            and len(edges) <= 12
            and (1 << len(edges)) * self._class_count <= dense_limit
        ):
            padding = (-len(edges)) % 8
            if len(edges) <= 8:
                groups = (keys >> np.uint64(padding)).astype(np.int64)
            else:
                groups = (
                    (keys & np.uint64(255)) | ((keys >> np.uint64(padding)) & ~np.uint64(255))
                ).astype(np.int64)
            joint = np.bincount(groups * self._class_count + self._labels, weights=self._weights)
            occupied = np.flatnonzero(joint > 0)
            cell = joint[occupied]
            mass = np.bincount(groups, weights=self._weights)
            value = max(0.0, float(-np.sum(cell * np.log2(cell / mass[occupied // self._class_count]))))
        else:
            if keys.dtype.kind == "u" and int(keys.max()).bit_length() + self._label_bits <= 64:
                combined = (
                    keys.astype(np.uint64, copy=False) << np.uint64(self._label_bits)
                ) | self._unsigned_labels
                occupied, inverse = np.unique(combined, return_inverse=True)
                observed = occupied >> np.uint64(self._label_bits)
                starts = np.r_[True, observed[1:] != observed[:-1]]
                joint_group = np.cumsum(starts, dtype=np.int64) - 1
                joint = np.bincount(inverse, weights=self._weights)
                mass = np.bincount(joint_group[inverse], weights=self._weights)
            else:
                # Wide keys require lexicographic joint ordering. Scatter IDs
                # back before bincount: summing sorted weights would change the
                # floating-point result and potentially break strict ties.
                order = np.lexsort((self._labels, keys))
                observed, labels = keys[order], self._labels[order]
                starts = np.r_[True, observed[1:] != observed[:-1]]
                cell_starts = starts.copy()
                cell_starts[1:] |= labels[1:] != labels[:-1]
                ordered_groups = np.cumsum(starts, dtype=np.int64) - 1
                ordered_cells = np.cumsum(cell_starts, dtype=np.int64) - 1
                groups = np.empty(len(keys), dtype=np.int64)
                cells = np.empty(len(keys), dtype=np.int64)
                groups[order], cells[order] = ordered_groups, ordered_cells
                joint = np.bincount(cells, weights=self._weights)
                mass = np.bincount(groups, weights=self._weights)
                joint_group = ordered_groups[cell_starts]
            positive = joint > 0
            cell = joint[positive]
            value = max(0.0, float(-np.sum(cell * np.log2(cell / mass[joint_group[positive]]))))

        if self.max_entropy_entries > 0 and len(edges) <= 256:
            self.entropies[edges] = value
            while len(self.entropies) > self.max_entropy_entries:
                self.entropies.popitem(last=False)
        return value


def _choose_bundle(
    graph, seeds, selected, candidates, labels, weights, *, scorer=None, general_policy="legacy", stats=None
):
    """Score the remaining bundles using the current observation partition."""
    if scorer is None:
        scorer = _EntropyScorer(graph, seeds, labels, weights)
    elif (
        scorer.graph is not graph
        or scorer.seeds is not seeds
        or scorer.labels is not labels
        or scorer.weights is not weights
    ):
        raise ValueError("Entropy scorer belongs to a different sampled-world preparation.")
    observed = tuple(sorted(selected))
    observations = dict.fromkeys([observed, *(observed + tuple(bundle) for bundle in candidates)])
    values, missing = {}, []
    for edges in observations:
        value = scorer.cached_entropy(edges)
        if value is None:
            missing.append(edges)
        else:
            values[edges] = value
    if missing:
        prefix = scorer.cached_prefix(observed)
        edges = {edge for observation in missing for edge in observation[len(observed) :]}
        if prefix is None:
            edges.update(observed)
        columns = scorer.state_columns(sorted(edges))
        if prefix is None:
            prefix = scorer.prefix_keys(observed, columns)
        for observation in missing:
            bundle = observation[len(observed) :]
            keys = scorer.extend_keys(prefix, len(observed), bundle, columns) if bundle else prefix
            values[observation] = scorer.entropy_from_keys(observation, keys)
    if general_policy == "entropy":
        return _best(candidates, [values[observed + tuple(c)] for c in candidates], stats)
    current_entropy = values[observed]

    def score(bundle):
        posterior_entropy = values[observed + tuple(bundle)]
        gain_per_edge = (current_entropy - posterior_entropy) / len(bundle)
        return -gain_per_edge, len(bundle), bundle

    if stats is None:
        return min(candidates, key=score)

    scores = [score(c) for c in candidates]
    best = min(scores)
    stats["ties"] += int(sum(key[0] == best[0] for key in scores) > 1)
    return best[2]


class _PreparedSelection(NamedTuple):
    seeds: np.ndarray
    label_ids: np.ndarray
    world_weights: np.ndarray
    ranking: np.ndarray
    certificate_weights: dict
    edge_log_weights: dict | None = None
    entropy_scorer: _EntropyScorer | None = None
    certificate_cache: _PreparedCertificates | None = None
    source: int | None = None
    target: int | None = None
    task: str = "shortest-path"
    max_hops: int | None = None
    seed: int = 0
    general_policy: str = "legacy"
    mc_seed: int | None = None


def _prepare_selection(
    graph,
    source,
    target,
    *,
    task,
    max_hops,
    allowed,
    weight_mode,
    samples,
    representatives,
    seed,
    k_s=16,
    singleton_pool=None,
    general_policy=None,
    mc_seed=None,
):
    """Cache representative certificates, their edge weights and ranking once."""
    if type(k_s) is not int or k_s < 0:
        raise ValueError("k_s must be a nonnegative integer.")
    general_policy, singleton_pool = resolve_policy(general_policy, singleton_pool)
    allowed = None if allowed is None else set(map(int, allowed))
    if allowed is not None and any(edge < 0 or edge >= graph.m for edge in allowed):
        raise ValueError("allowed must contain valid canonical edge IDs.")
    if not graph.m or allowed == set():
        return None

    if mc_seed is None:
        mc_seed = seed if general_policy == "legacy" else derive_seed(seed, "general", "screen")
    rng = np.random.default_rng(mc_seed)
    seeds = rng.integers(0, np.iinfo(np.uint64).max, size=samples, dtype=np.uint64)
    distances = graph.sample_distances(source, target, seeds)
    labels = query_labels(distances, task, max_hops)
    _, label_ids = np.unique(labels, return_inverse=True)
    world_weights = np.full(samples, 1.0 / samples)
    certificate_weights = _certificate_weights(
        graph,
        source,
        target,
        seeds,
        distances,
        allowed,
        task=task,
        max_hops=max_hops,
        weight_mode=weight_mode,
        representatives=representatives,
        witness_cache={},
        general_policy=general_policy,
    )
    edge_log_weights = _edge_log_importance(certificate_weights)

    if general_policy == "entropy" and k_s:
        ranking = _entropy_ranking(graph, seeds, singleton_pool, allowed, edge_log_weights, label_ids)
    else:
        ranking = np.asarray(
            sorted(edge_log_weights, key=lambda e: (-edge_log_weights[e], e)), dtype=np.int64
        )
    return _PreparedSelection(
        seeds,
        label_ids,
        world_weights,
        ranking,
        certificate_weights,
        edge_log_weights,
        _EntropyScorer(graph, seeds, label_ids, world_weights),
        _PreparedCertificates(certificate_weights, edge_log_weights),
        int(source),
        int(target),
        task,
        max_hops,
        seed,
        general_policy,
        int(mc_seed),
    )


def _select_from_prepared(
    graph,
    prepared,
    budget,
    *,
    k_s,
    k_c,
    k_p,
    scoring="mc",
    ibs_trials=128,
    ibs_cap=None,
    prune=True,
    stats=None,
):
    """Run a single independent budget from prepared candidates and map to input rows."""
    if scoring == "ibs":
        for field, value in (("ibs_trials", ibs_trials), ("ibs_cap", ibs_cap)):
            if field == "ibs_cap" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} must be a positive integer")
    if scoring not in SCORING:
        raise ValueError("scoring must be mc, plugin or ibs")
    if scoring != "ibs" and ibs_cap is not None:
        raise ValueError("ibs_cap requires scoring='ibs'")
    if stats is not None:
        stats.update(
            scoring=scoring,
            general_policy=prepared.general_policy if prepared is not None else None,
            mc_seed=prepared.mc_seed if prepared is not None else None,
            screening_calls=len(prepared.seeds) if prepared is not None else 0,
            candidate_count=len(prepared.ranking) if prepared is not None else 0,
            rounds=0,
            proposals=0,
            retained=0,
            ties=0,
            inner_calls=0,
            capped=0,
            outer_calls=0,
            conditional_trials=0,
        )
    if budget == 0 or prepared is None:
        return []
    ranking, certificate_weights = prepared.ranking, prepared.certificate_weights
    importance = prepared.edge_log_weights
    if importance is None:
        importance = _edge_log_importance(certificate_weights)
        ranking = sorted(ranking, key=lambda e: (-importance.get(e, -math.inf), e))
    budget = min(budget, len(ranking))
    scorer = prepared.entropy_scorer
    if scorer is None:
        scorer = _EntropyScorer(graph, prepared.seeds, prepared.label_ids, prepared.world_weights)
    certificate_cache = prepared.certificate_cache
    if certificate_cache is None:
        certificate_cache = _PreparedCertificates(certificate_weights, importance)
    selected = set()
    step = 0
    while len(selected) < budget:
        remaining = budget - len(selected)
        candidates = _screen_certificates(
            certificate_weights, selected, remaining, importance, k_c, k_p, prepared=certificate_cache
        )
        if k_s > 0:
            singletons = islice((int(e) for e in ranking if e not in selected), k_s)
            candidates.update((edge,) for edge in singletons)
        if not candidates:
            break
        retained = _maximal_candidates(candidates) if prune else sorted(candidates)
        if stats is not None:
            stats["rounds"] += 1
            stats["proposals"] += len(candidates)
            stats["retained"] += len(retained)
        if scoring == "ibs":
            winner = _choose_ibs_bundle(
                graph, prepared, selected, retained, step, ibs_trials, ibs_cap, stats
            )
        else:
            winner = _choose_bundle(
                graph,
                prepared.seeds,
                selected,
                retained,
                prepared.label_ids,
                prepared.world_weights,
                scorer=scorer,
                general_policy=prepared.general_policy,
                stats=stats,
            )
        selected.update(winner)
        step += 1
    rows = getattr(graph, "input_rows", None)
    return sorted(selected) if rows is None else sorted(int(rows[e]) for e in selected)


def _select(
    graph,
    source,
    target,
    budget,
    *,
    task,
    max_hops,
    allowed,
    weight_mode,
    samples,
    representatives,
    k_s,
    k_c,
    k_p,
    seed,
    scoring="mc",
    ibs_trials=128,
    ibs_cap=None,
    prune=True,
    singleton_pool=None,
    general_policy=None,
    mc_seed=None,
    stats=None,
):
    prepared = None
    if budget and source != target:
        prepared = _prepare_selection(
            graph,
            source,
            target,
            task=task,
            max_hops=max_hops,
            allowed=allowed,
            weight_mode=weight_mode,
            samples=samples,
            representatives=representatives,
            seed=seed,
            k_s=k_s,
            singleton_pool=singleton_pool,
            general_policy=general_policy,
            mc_seed=mc_seed,
        )
    return _select_from_prepared(
        graph,
        prepared,
        budget,
        k_s=k_s,
        k_c=k_c,
        k_p=k_p,
        scoring=scoring,
        ibs_trials=ibs_trials,
        ibs_cap=ibs_cap,
        prune=prune,
        stats=stats,
    )


def _validate_options(budget, task, weight_mode, samples, representatives, k_s, k_c, k_p, seed):
    validate_budget(budget)
    if task not in TASKS:
        raise ValueError("Task must be shortest-path, distance, or reachability.")
    if weight_mode not in WEIGHT_MODES:
        raise ValueError("Weight mode must be distance-stratified or exact-probability.")
    for name, value in (("samples", samples), ("k_c", k_c), ("k_p", k_p)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if type(k_s) is not int or k_s < 0:
        raise ValueError("k_s must be a nonnegative integer.")
    if representatives is not None and (
        type(representatives) is not int or not 1 <= representatives <= samples
    ):
        raise ValueError("representatives must be an integer between 1 and samples.")
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a nonnegative integer.")
    return max(1, samples // 50) if representatives is None else representatives


def general_select_on_graph(
    graph,
    budget: int,
    *,
    task: str = "shortest-path",
    lengths=None,
    weight_mode: str = "distance-stratified",
    samples: int = 1000,
    representatives: int | None = None,
    k_s: int = 16,
    k_c: int = 16,
    k_p: int = 16,
    seed: int = 0,
    scoring="mc",
    ibs_trials=128,
    ibs_cap=None,
    prune=True,
    singleton_pool=None,
    general_policy=None,
    stats=None,
) -> SelectionResult:
    """Run Algorithm 1 on a loaded JSON-style Graph with input-order edge IDs."""
    representatives = _validate_options(
        budget, task, weight_mode, samples, representatives, k_s, k_c, k_p, seed
    )
    max_hops = graph.max_hops if task == "reachability" else None
    if task == "reachability" or lengths is None:
        weights = np.ones(graph.m, dtype=np.uint8)
    else:
        weights = np.asarray(lengths)
        if weights.shape != (graph.m,) or weights.dtype.kind not in "iuf":
            raise ValueError("Provide one finite nonnegative length for each edge.")
    source = np.fromiter((e.u for e in graph.edges), dtype=np.uint32, count=graph.m)
    target = np.fromiter((e.v for e in graph.edges), dtype=np.uint32, count=graph.m)
    model = build_array_graph(
        graph.n, source, target, graph.probabilities, weights, graph.directed, allow_zero_lengths=True
    )
    allowed = graph.candidate_edge_ids
    if allowed is not None:
        if model.input_rows is not None:
            allowed = np.flatnonzero(np.isin(model.input_rows, allowed))
        allowed = set(allowed)
    return measure_selection(
        lambda: _select(
            model,
            graph.s,
            graph.t,
            budget,
            task=task,
            max_hops=max_hops,
            allowed=allowed,
            weight_mode=weight_mode,
            samples=samples,
            representatives=representatives,
            k_s=k_s,
            k_c=k_c,
            k_p=k_p,
            seed=seed,
            scoring=scoring,
            ibs_trials=ibs_trials,
            ibs_cap=ibs_cap,
            prune=prune,
            singleton_pool=singleton_pool,
            general_policy=general_policy,
            stats=stats,
        )
    )


def general_select(
    dataset: str | Path,
    query: str | tuple[int, int] | None,
    budget: int,
    *,
    task: str = "shortest-path",
    weight_mode: str = "distance-stratified",
    samples: int = 1000,
    representatives: int | None = None,
    k_s: int = 16,
    k_c: int = 16,
    k_p: int = 16,
    seed: int = 0,
    scoring="mc",
    ibs_trials=128,
    ibs_cap=None,
    prune=True,
    singleton_pool=None,
    general_policy=None,
    stats=None,
) -> SelectionResult:
    """Select on a full catalog graph or JSON graph, returning indices and seconds."""
    representatives = _validate_options(
        budget, task, weight_mode, samples, representatives, k_s, k_c, k_p, seed
    )
    path = Path(dataset)
    if isinstance(dataset, Path) or path.suffix.casefold() == ".json":
        graph, lengths = load_query_graph(path, query)
        return general_select_on_graph(
            graph,
            budget,
            task=task,
            lengths=lengths,
            weight_mode=weight_mode,
            samples=samples,
            representatives=representatives,
            k_s=k_s,
            k_c=k_c,
            k_p=k_p,
            seed=seed,
            scoring=scoring,
            ibs_trials=ibs_trials,
            ibs_cap=ibs_cap,
            prune=prune,
            singleton_pool=singleton_pool,
            general_policy=general_policy,
            stats=stats,
        )

    source, target = parse_terminals(query)
    graph = load_catalog_graph(dataset, allow_zero_lengths=True)
    if not (0 <= source < graph.n and 0 <= target < graph.n):
        raise ValueError("Query endpoints are outside the graph's node ID range.")
    if task == "reachability":
        graph.length_scaled = np.ones(graph.m, dtype=np.uint8)
        graph.length_scale = 1
    return measure_selection(
        lambda: _select(
            graph,
            source,
            target,
            budget,
            task=task,
            max_hops=None,
            allowed=None,
            weight_mode=weight_mode,
            samples=samples,
            representatives=representatives,
            k_s=k_s,
            k_c=k_c,
            k_p=k_p,
            seed=seed,
            scoring=scoring,
            ibs_trials=ibs_trials,
            ibs_cap=ibs_cap,
            prune=prune,
            singleton_pool=singleton_pool,
            general_policy=general_policy,
            stats=stats,
        )
    )


@njit(cache=True)
def _violations(
    source, target, weights, p, offsets, reverse_offsets, reverse_ids, directed, s, seed, bound
):
    """Find edges violating the capped distance potentials, or the outgoing cut.

    A forward pass is needed even when a bidirectional shortest path is known.
    Inspect the adjacency lists of the settled vertices twice, avoiding a scan
    over the entire edge array for the cut. Undirected edges work both ways.
    """
    labels = np.full(len(offsets) - 1, bound, np.int64)
    labels[s] = 0
    queue = [(np.int64(0), np.int64(s))]
    settled = []
    while queue:
        du, u = heapq.heappop(queue)
        if labels[u] != du:
            continue
        settled.append(u)
        for rev in range(1 if directed else 2):
            ptr = reverse_offsets if rev else offsets
            for i in range(np.int64(ptr[u]), np.int64(ptr[u + 1])):
                e = np.int64(reverse_ids[i]) if rev else np.int64(i)
                v = np.int64(source[e]) if rev else np.int64(target[e])
                length = np.int64(weights[e])
                if length < labels[v] - du and _graph_state(seed, e, p[e], -1, -1):
                    labels[v] = du + length
                    heapq.heappush(queue, (du + length, v))
    violations = []
    for u in settled:
        for rev in range(1 if directed else 2):
            ptr = reverse_offsets if rev else offsets
            for i in range(np.int64(ptr[u]), np.int64(ptr[u + 1])):
                e = np.int64(reverse_ids[i]) if rev else np.int64(i)
                v = np.int64(source[e]) if rev else np.int64(target[e])
                if 0.0 < p[e] < 1.0 and np.int64(weights[e]) < labels[v] - labels[u]:
                    violations.append(e)
    return violations


def _complete_world_certificates(
    graph,
    source,
    target,
    seed,
    distance,
    *,
    task,
    max_hops=None,
    absent_limit=ABSENT_WITNESS_LIMIT,
    witness_cache=None,
):
    """Build complete signed supports. absent_limit is legacy, never clip a cut."""
    if source == target:
        return ()
    reachability = task == "reachability"
    positive = distance >= 0 and (not reachability or max_hops is None or distance <= max_hops)
    if positive:
        witness = _cached_witness(graph, source, target, seed, absent_limit=0, cache=witness_cache)
        if witness["distance"] != distance:
            raise RuntimeError("Certificate world differs from its sampled distance.")
        present = tuple(sorted({int(e) for e in witness["path"] if 0 < float(graph.p[e]) < 1}))
        if reachability:
            return (("reachable", present, ()),) if present else ()
    bound = distance if positive else np.iinfo(np.int64).max
    if reachability and max_hops is not None:
        bound = min(bound, int(max_hops) + 1)
    absent = tuple(
        sorted(
            _violations(
                graph.source,
                graph.target,
                graph.length_scaled,
                graph.p,
                graph.offsets,
                graph.reverse_offsets,
                graph.reverse_edge_ids,
                graph.directed,
                int(source),
                np.uint64(seed),
                int(bound),
            )
        )
    )
    if not positive:
        return (("unreachable", (), absent),) if absent else ()
    certificates = []
    if present:
        certificates.append(("upper", present, ()))
    if absent:
        certificates.append(("lower", (), absent))
    if present or absent:
        certificates.append(("union", present, absent))
    return tuple(certificates)


@njit(cache=True)
def _singleton_entropies(seeds, probabilities, edges, labels, totals):
    """Equal-weight H(answer | edge), without an N by m state matrix."""
    values = np.empty(len(edges), dtype=np.float64)
    ones = np.zeros(len(totals), np.int64)
    for i in range(len(edges)):
        e = edges[i]
        ones[:] = 0
        count = 0
        for r in range(len(seeds)):
            if _graph_state(seeds[r], e, probabilities[e], -1, -1):
                ones[labels[r]] += 1
                count += 1
        value = 0.0
        for k in range(len(totals)):
            one, zero = ones[k], totals[k] - ones[k]
            if one:
                value -= one * np.log2(one / count)
            if zero:
                value -= zero * np.log2(zero / (len(seeds) - count))
        values[i] = value / len(seeds)
    return values


def _entropy_ranking(graph, seeds, singleton_pool, allowed, edge_log_weights, label_ids):
    totals = np.bincount(label_ids)
    if singleton_pool == "certificate":
        edges = np.asarray(sorted(edge_log_weights), dtype=np.int64)
    elif allowed is not None:
        edges = np.asarray(
            sorted(e for e in allowed if 0 < graph.p[e] < 1 and graph.source[e] != graph.target[e]),
            dtype=np.int64,
        )
    else:
        edges = np.flatnonzero((graph.p > 0) & (graph.p < 1) & (graph.source != graph.target))
    scores = _singleton_entropies(seeds, graph.p, edges, label_ids, totals)
    return edges[np.argsort(np.round(scores, 13), kind="stable")]


def _best(candidates, values, stats=None):
    """Minimize total residual entropy. Ties prefer larger bundles then IDs."""
    low = min(values)
    tied = [c for c, v in zip(candidates, values) if math.isclose(low, v, rel_tol=0, abs_tol=1e-12)]
    if stats is not None:
        stats["ties"] += int(len(tied) > 1)
    return min(tied, key=lambda c: (-len(c), c))


def _best_per_edge(candidates, prior, posteriors, stats=None):
    """Break gain-per-edge ties by bundle size and then edge IDs."""
    scores = [
        (float(prior - posterior) / len(bundle), bundle)
        for bundle, posterior in zip(candidates, posteriors)
    ]
    best_gain, winner = min(scores, key=lambda item: (-item[0], len(item[1]), item[1]))
    if stats is not None:
        stats["ties"] += int(sum(gain == best_gain for gain, _ in scores) > 1)
    return winner


def _choose_ibs_bundle(graph, prepared, selected, retained, step, ibs_trials, ibs_cap, stats):
    if prepared.source is None or prepared.target is None:
        raise ValueError("IBS requires a preparation with query endpoints")

    proposals = [selected.union(c) for c in retained]
    if prepared.general_policy == "legacy":
        proposals.insert(0, selected.copy())
    result = score_sets(
        graph,
        prepared.source,
        prepared.target,
        proposals,
        task=prepared.task,
        max_hops=prepared.max_hops,
        trials=ibs_trials,
        cap=ibs_cap,
        seed=derive_seed(prepared.seed, "general", step),
    )
    if stats is not None:
        stats["outer_calls"] += ibs_trials
        stats["conditional_trials"] += ibs_trials * len(proposals)
        stats["inner_calls"] += int(result.inner_calls.sum())
        stats["capped"] += int(result.capped.sum())
    if prepared.general_policy == "legacy":
        return _best_per_edge(retained, result.entropies[0], result.entropies[1:], stats)
    return _best(retained, result.entropies, stats)


def main() -> None:
    parser = selection_parser(__doc__.splitlines()[0], dataset_help="Dataset ID or graph JSON path")
    parser.add_argument("--task", "--query-type", choices=TASKS, default="shortest-path")
    parser.add_argument(
        "--weight-mode",
        choices=WEIGHT_MODES,
        default="distance-stratified",
        help="Weight signed bundles and rank their edges by summed weight per edge",
    )
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument(
        "--representatives", type=int, help="Representative world limit (default: samples / 50)"
    )
    parser.add_argument(
        "--k-s",
        type=int,
        default=4,
        help="Singleton limit per round, ranked by certificate importance by default",
    )
    parser.add_argument("--k-c", type=int, default=4, help="Candidate limit per certificate type")
    parser.add_argument("--k-p", type=int, default=4, help="Partial subset limit per oversized certificate")
    parser.add_argument("--seed", type=int, default=0)
    add_policy_options(parser)
    parser.add_argument("--scoring", choices=SCORING, default="mc", help="Candidate scoring (default: mc)")
    parser.add_argument(
        "--ibs-trials", type=int, default=128, help="Outer draws per round with --scoring ibs"
    )
    parser.add_argument("--ibs-cap", type=int, default=None, help="Optional inner limit (biased if set)")
    parser.add_argument("--no-prune", action="store_false", dest="prune")
    run_selection_cli(parser, general_select)


if __name__ == "__main__":
    main()
