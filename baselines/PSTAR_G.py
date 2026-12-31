"""Greedily select edges by marginal information gain for distance or reachability."""

from __future__ import annotations

from collections import defaultdict
import heapq
import itertools
import math
from pathlib import Path
import sys

import numpy as np
from numba import njit

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from util.util import (
    QUERY_FILE,
    SampleEntropy,
    TASKS,
    SelectionResult,
    build_array_graph,
    find_query,
    load_catalog_graph,
    load_query_graph,
    measure_selection,
    parse_terminals,
    query_labels,
    run_selection_cli,
    selection_parser,
    validate_budget,
    validate_probabilities,
)

PSTAR_POOL = 128
POOL_HELP = "PSTAR_G candidate limit (default %(default)s), raised to the budget if needed"


def _scaled_entropy(log_remaining: float) -> float:
    """Compute h₂(q)/q up to a common factor of 1/log(2), with q = exp(log_remaining)."""
    if log_remaining == 0:
        return 0.0
    q = math.exp(log_remaining)
    if q == 0:
        # The complement term divided by q tends to one as q tends to zero.
        return 1.0 - log_remaining
    if q <= 0.5:
        return -log_remaining - (1 - q) * math.log1p(-q) / q
    failure = -math.expm1(log_remaining)
    return -log_remaining - failure * math.log(failure) / q


def _greedy_indices(probabilities: list[float], budget: int) -> list[int]:
    validate_budget(budget)
    validate_probabilities(probabilities)
    if budget == 0 or 0 in probabilities:
        return []

    remaining = {i: math.log(p) for i, p in enumerate(probabilities) if p < 1}
    selected = []
    for _ in range(min(budget, len(remaining))):

        def score(candidate):
            log_q = math.fsum(log_p for i, log_p in remaining.items() if i != candidate)
            # H(D | X_S) = P(all edges present) * h₂(q)/q.

            return _scaled_entropy(log_q), probabilities[candidate], candidate

        edge = min(remaining, key=score)
        selected.append(edge)
        del remaining[edge]
    return selected


def pstar_g_on_chain(probabilities, budget: int) -> SelectionResult:
    """Run marginal information-gain selection on an already loaded chain."""
    return measure_selection(lambda: _greedy_indices(probabilities, budget))


def _greedy_table(table, budget, edge_index=lambda edge: edge, *, exact=False):
    """Each round minimizes H(query answer | X_(S+e)) on the world table."""
    selected = []
    remaining = set(table.edge_ids)
    for _ in range(min(budget, len(remaining))):
        if exact and table.entropy(selected) == 0:
            break
        edge = min(remaining, key=lambda e: (table.entropy((*selected, e)), edge_index(e)))
        selected.append(edge)
        remaining.remove(edge)
        table.cache.clear()
    return [edge_index(edge) for edge in selected]


@njit(cache=True)
def _distance_many_kernel(offsets, neighbors, edge_ids, states, source, target):
    n = len(offsets) - 1
    answer = np.full(len(states), -1, dtype=np.int64)
    queue = np.empty(n, dtype=np.int64)
    seen = np.empty(n, dtype=np.int64)
    for row in range(len(states)):
        seen[:] = -1
        seen[source] = 0
        queue[0] = source
        head, tail = 0, 1
        while head < tail:
            u = queue[head]
            head += 1
            if u == target:
                answer[row] = seen[u]
                break
            for arc in range(offsets[u], offsets[u + 1]):
                v = neighbors[arc]
                if seen[v] < 0 and states[row, edge_ids[arc]]:
                    seen[v] = seen[u] + 1
                    queue[tail] = v
                    tail += 1
    return answer


def _exact_worlds(graph, max_uncertain=14):
    """Enumerate all independent edge worlds with full, untruncated hop labels."""
    if len(graph.uncertain) > max_uncertain:
        raise ValueError("Too many uncertain edges for exact enumeration.")
    states, weights = _parallel_worlds(graph, graph.probabilities, 0, 0, exact=True)
    degrees = np.fromiter((len(a) for a in graph.adjacency), dtype=np.int64, count=graph.n)
    offsets = np.r_[0, np.cumsum(degrees)]
    neighbors = np.fromiter(
        (v for a in graph.adjacency for v, _ in a), dtype=np.int64, count=int(offsets[-1])
    )
    edge_ids = np.fromiter(
        (e for a in graph.adjacency for _, e in a), dtype=np.int64, count=int(offsets[-1])
    )
    labels = _distance_many_kernel(offsets, neighbors, edge_ids, states, graph.s, graph.t)
    return states, labels, weights


def _terminal_edge_ids(graph, node, incoming=False):
    """Yield original canonical incident IDs in the baseline's CSR order."""
    if not incoming or not graph.directed:
        yield from range(int(graph.offsets[node]), int(graph.offsets[node + 1]))
    if incoming or not graph.directed:
        begin, end = int(graph.reverse_offsets[node]), int(graph.reverse_offsets[node + 1])
        for position in range(begin, end):
            yield int(graph.reverse_edge_ids[position])


def _prepare_candidate_ids(
    graph, source, target, seeds, labels, max_budget, witness_limit=32, pool_limit=256
):
    """Return the original weighted candidate prefix without graph-package imports.

    This is the corridor=None path used by PSTAR_G. Witness allocation,
    certificate weights, terminal streams and tie-breaking match the original
    candidate generator. Bundle annotations and unused reporting are omitted.
    """
    labels = np.asarray(labels)
    classes = np.unique(labels)
    positions = {int(c): list(np.flatnonzero(labels == c)) for c in classes}
    allocations = {int(c): [] for c in classes}
    for index in range(witness_limit):
        viable = [int(c) for c in classes if len(allocations[int(c)]) < len(positions[int(c)])]
        if not viable:
            break
        label = viable[index % len(viable)]
        allocations[label].append(positions[label][len(allocations[label])])

    certificate_limit = max(64, max_budget)
    bundles = []
    proposed = set()
    for label, indices in allocations.items():
        for row in indices:
            witness = graph.witness(source, target, seeds[row], absent_limit=certificate_limit)
            if witness["distance"] != label:
                raise AssertionError("world labels and structural witness disagree")
            weight = float(np.mean(labels == label)) / len(indices)
            positive = tuple(int(e) for e in witness["path"] if 0 < float(graph.p[e]) < 1)
            negative = tuple(int(e) for e in witness["absent"] if 0 < float(graph.p[e]) < 1)
            if positive:
                bundles.append((positive, weight))
            if witness["absent_complete"] and negative:
                bundles.append((negative, weight))
                if positive:
                    bundles.append((tuple(sorted(set(positive + negative))), weight))
            proposed.update(positive)
            proposed.update(negative)

    for terminal, incoming in ((source, False), (target, True)):
        boundary = list(
            itertools.islice(_terminal_edge_ids(graph, terminal, incoming), certificate_limit + 1)
        )
        if (
            len(boundary) <= certificate_limit
            and boundary
            and all(0 < float(graph.p[e]) < 1 for e in boundary)
        ):
            bundles.append((tuple(boundary), math.prod(1 - float(graph.p[e]) for e in boundary)))

    importance = defaultdict(float)
    for edges, weight in bundles:
        for edge in edges:
            importance[edge] += weight / max(1, len(edges))
    streams = [
        iter(proposed),
        _terminal_edge_ids(graph, source, False),
        _terminal_edge_ids(graph, target, True),
    ]
    if graph.m <= pool_limit:
        streams.append(iter(range(graph.m)))
    choices = (int(e) for e in itertools.chain.from_iterable(streams) if 0 < float(graph.p[e]) < 1)
    key = lambda e: (-importance.get(e, 0.0), abs(float(graph.p[e]) - 0.5), e)
    top = heapq.nsmallest(pool_limit * len(streams), choices, key=key)
    return tuple(sorted(sorted(set(top), key=key)[:pool_limit]))


def _sampled_graph(
    graph,
    source,
    target,
    budget,
    samples,
    seed,
    pool,
    allowed=None,
    *,
    task,
    max_hops=None,
    scoring="mc",
    ibs_trials=128,
    ibs_cap=None,
    diagnostics=None,
):
    """Use the benchmark's task-specific graph view and unmodified selection seed."""
    validate_budget(budget)
    _check_scoring(scoring, ibs_trials, ibs_cap, diagnostics)
    if samples < 2 or pool < 1:
        raise ValueError("Require samples >= 2 and pool >= 1")

    if not (0 <= source < graph.n and 0 <= target < graph.n):
        raise ValueError("Query endpoints are outside the graph's node ID range.")
    if budget == 0:
        return []
    lower, upper = graph.bounds(source, target)
    if query_labels(lower, task, max_hops) == query_labels(upper, task, max_hops):
        return []
    input_rows = getattr(graph, "input_rows", None)

    def edge_index(edge):
        return int(input_rows[edge]) if input_rows is not None else int(edge)

    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, np.iinfo(np.uint64).max, size=samples, dtype=np.uint64)
    limit = max(budget, pool)

    distances = None
    if scoring != "ibs" or (allowed is None and graph.m > limit):
        distances = graph.sample_distances(source, target, seeds)
        if diagnostics is not None:
            diagnostics.update(screening_calls=samples, mc_seed=int(seed))
    if allowed is not None:
        allowed = list(dict.fromkeys(map(int, allowed)))
        if any(edge < 0 or edge >= graph.m for edge in allowed):
            raise ValueError("Invalid candidate edge ID")
    if allowed is not None and input_rows is not None:
        allowed = np.flatnonzero(np.isin(input_rows, allowed))
    if allowed is not None or graph.m <= limit:
        ids = np.arange(graph.m) if allowed is None else np.asarray(allowed, dtype=np.int64)
        probabilities = graph.p[ids]
        candidates = ids[
            (probabilities > 0) & (probabilities < 1) & (graph.source[ids] != graph.target[ids])
        ]
        if len(candidates) > limit:
            candidates = candidates[np.argsort(np.abs(graph.p[candidates] - 0.5), kind="stable")[:limit]]
    else:
        candidates = _prepare_candidate_ids(
            graph, source, target, seeds, distances, budget, pool_limit=limit
        )
        support = graph.witness(source, target, 0, mode=1)["path"]
        candidates = tuple(
            dict.fromkeys(
                e
                for e in (*support, *candidates)
                if 0 < graph.p[e] < 1 and graph.source[e] != graph.target[e]
            )
        )[:limit]
    if diagnostics is not None:
        diagnostics["candidate_count"] = len(candidates)
    if scoring == "ibs":
        return _greedy_ibs(
            graph,
            source,
            target,
            budget,
            candidates,
            edge_index,
            task=task,
            max_hops=max_hops,
            seed=seed,
            ibs_trials=ibs_trials,
            ibs_cap=ibs_cap,
            diagnostics=diagnostics,
        )
    labels = query_labels(distances, task, max_hops)
    table = SampleEntropy(candidates, graph.states_for_edges(seeds, candidates), labels)
    return _greedy_table(table, budget, edge_index)


def _can_enumerate(graph, scoring):
    """Original small-table limits, applied only when exact scoring is enabled."""
    return (
        scoring == "plugin"
        and len(graph.uncertain) <= 14
        and (1 << len(graph.uncertain)) * graph.m <= 8_000_000
    )


def _json_graph(path, query, budget, samples, seed, pool, task, **options):
    graph, lengths = load_query_graph(path, query)
    return measure_selection(
        lambda: _select_json_graph(graph, budget, samples, seed, pool, task, lengths=lengths, **options)
    )


def _select_json_graph(
    graph,
    budget,
    samples,
    seed,
    pool,
    task,
    *,
    lengths=None,
    scoring="mc",
    ibs_trials=128,
    ibs_cap=None,
    diagnostics=None,
):
    _check_scoring(scoring, ibs_trials, ibs_cap, diagnostics)

    source, target = graph.s, graph.t
    if budget == 0 or source == target or not graph.eligible:
        return []
    if task == "reachability":
        lengths = None
    if _can_enumerate(graph, scoring) and (lengths is None or np.all(np.asarray(lengths) == 1)):
        if diagnostics is not None:
            diagnostics.update(scoring="exact", candidate_count=len(graph.eligible))
        states, distances, weights = _exact_worlds(graph, max_uncertain=14)
        labels = query_labels(distances, task, graph.max_hops)
        table = SampleEntropy(graph.eligible, states[:, graph.eligible], labels, weights)
        return _greedy_table(table, budget, exact=True)
    u = np.asarray([e.u for e in graph.edges], dtype=np.uint32)
    v = np.asarray([e.v for e in graph.edges], dtype=np.uint32)
    weights = np.ones(graph.m, np.uint8) if lengths is None else np.asarray(lengths)
    model = build_array_graph(
        graph.n, u, v, graph.probabilities, weights, graph.directed, allow_zero_lengths=True
    )
    return _sampled_graph(
        model,
        source,
        target,
        budget,
        samples,
        seed,
        pool,
        graph.candidate_edge_ids,
        task=task,
        max_hops=graph.max_hops,
        scoring=scoring,
        ibs_trials=ibs_trials,
        ibs_cap=ibs_cap,
        diagnostics=diagnostics,
    )


def _mix64(values):
    from numpy import uint64

    values = values + uint64(0x9E3779B97F4A7C15)
    values = (values ^ (values >> uint64(30))) * uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> uint64(27))) * uint64(0x94D049BB133111EB)
    return values ^ (values >> uint64(31))


def _parallel_worlds(graph, probabilities, samples, seed, exact):
    if exact:
        uncertain = graph.uncertain
        rows = 1 << len(uncertain)
        states = np.tile(probabilities == 1, (rows, 1))
        weights = np.ones(rows)
        values = np.arange(rows, dtype=np.uint64)
        for shift, edge in zip(range(len(uncertain) - 1, -1, -1), uncertain):
            states[:, edge] = (values >> np.uint64(shift)) & np.uint64(1)
            present = states[:, edge]
            weights *= np.where(present, probabilities[edge], 1 - probabilities[edge])
        return states, weights / weights.sum()

    source_ids = np.fromiter((edge.u for edge in graph.edges), dtype=np.int64, count=graph.m)
    order = np.argsort(source_ids, kind="stable")
    canonical_ids = np.empty(graph.m, dtype=np.uint64)
    canonical_ids[order] = np.arange(graph.m, dtype=np.uint64)
    seeds = np.random.default_rng(seed).integers(0, np.iinfo(np.uint64).max, size=samples, dtype=np.uint64)
    bits = _mix64(seeds[:, None] ^ _mix64(canonical_ids)) >> np.uint64(11)
    return bits * (1.0 / 9007199254740992.0) < probabilities, None


def _parallel_indices(
    graph, branches, budget, samples, seed, pool, task, *, scoring="mc", diagnostics=None
):
    eligible = graph.eligible
    if not budget or not eligible:
        return []
    exact = _can_enumerate(graph, scoring)
    paths = sorted(branches, key=len)
    if graph.max_hops is not None and task == "reachability":
        paths = [path for path in paths if len(path) <= graph.max_hops]
    if not paths:
        return []
    probabilities = graph.probabilities
    if not exact:
        certain_length = next((len(path) for path in paths if np.all(probabilities[list(path)] == 1)), None)
        if certain_length is not None and (task == "reachability" or certain_length == len(paths[0])):
            return []
        limit = max(pool, budget)
        if len(eligible) > limit:
            eligible = sorted(eligible, key=lambda e: (abs(probabilities[e] - 0.5), graph.edges[e].u, e))[
                :limit
            ]
    if diagnostics is not None:
        diagnostics.update(
            scoring="exact" if exact else scoring,
            candidate_count=len(eligible),
            screening_calls=0 if exact else samples,
            mc_seed=None if exact else int(seed),
        )
    states, weights = _parallel_worlds(graph, probabilities, samples, seed, exact)
    distances = np.full(len(states), -1, dtype=np.int64)
    for path in paths:
        present = np.all(states[:, path], axis=1)
        distances[present & (distances == -1)] = len(path)
    labels = query_labels(distances, task, graph.max_hops)
    return _greedy_table(SampleEntropy(eligible, states[:, eligible], labels, weights), budget, exact=exact)


def pstar_g_on_parallel_graph(
    graph,
    branches,
    budget,
    *,
    task="shortest-path",
    samples=512,
    seed=0,
    pool=PSTAR_POOL,
    scoring="mc",
    ibs_trials=128,
    ibs_cap=None,
    diagnostics=None,
) -> SelectionResult:
    """Time marginal information gain on validated pure parallel branches.

    For sampled worlds, a capped pool favors probabilities nearest 0.5.
    """
    validate_budget(budget)
    _check_scoring(scoring, ibs_trials, ibs_cap, diagnostics)
    if scoring == "ibs":
        return measure_selection(
            lambda: _select_json_graph(
                graph,
                budget,
                samples,
                seed,
                pool,
                task,
                scoring=scoring,
                ibs_trials=ibs_trials,
                ibs_cap=ibs_cap,
                diagnostics=diagnostics,
            )
        )
    return measure_selection(
        lambda: _parallel_indices(
            graph, branches, budget, samples, seed, pool, task, scoring=scoring, diagnostics=diagnostics
        )
    )


def pstar_g(
    dataset: str | Path,
    query: str | tuple[int, int] | None,
    budget: int,
    *,
    task: str = "shortest-path",
    full_graph: bool = False,
    samples: int = 2048,
    seed: int = 0,
    pool: int = PSTAR_POOL,
    scoring="mc",
    ibs_trials=128,
    ibs_cap=None,
    diagnostics=None,
) -> SelectionResult:
    """Return greedily selected edge indices and selection time in seconds."""
    validate_budget(budget)
    if task not in TASKS:
        raise ValueError("Task must be shortest-path, distance, or reachability.")
    if (
        type(samples) is not int
        or samples < 2
        or type(pool) is not int
        or pool < 1
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError("Require samples >= 2, pool >= 1 and a nonnegative seed.")
    _check_scoring(scoring, ibs_trials, ibs_cap, diagnostics)
    options = dict(scoring=scoring, ibs_trials=ibs_trials, ibs_cap=ibs_cap, diagnostics=diagnostics)
    path = Path(dataset)
    if isinstance(dataset, Path) or path.suffix.casefold() == ".json":
        return _json_graph(path, query, budget, samples, seed, pool, task, **options)
    name = dataset.strip().casefold()
    path_id = isinstance(query, str) and "," not in query
    if not full_graph and (path_id or QUERY_FILE.is_file()):
        row = find_query(name, query, missing_ok=not path_id)
        if row is not None:
            probabilities = [p for _, _, p in row["edges"]]
            if diagnostics is not None:
                diagnostics.update(
                    scoring="exact-chain", candidate_count=sum(0 < p < 1 for p in probabilities)
                )
            return pstar_g_on_chain(probabilities, budget)
    source, target = parse_terminals(query)
    graph = load_catalog_graph(name, allow_zero_lengths=True)
    if task == "reachability":
        graph.length_scaled = graph.weight = np.ones(graph.m, dtype=np.uint8)
        graph.length_scale = 1
    return measure_selection(
        lambda: _sampled_graph(graph, source, target, budget, samples, seed, pool, task=task, **options)
    )


def _check_scoring(scoring, ibs_trials, ibs_cap, diagnostics):
    if scoring not in ("mc", "plugin", "ibs"):
        raise ValueError("scoring must be mc, plugin or ibs")
    if scoring != "ibs" and ibs_cap is not None:
        raise ValueError("ibs_cap requires scoring='ibs'")
    if type(ibs_trials) is not int or ibs_trials < 1:
        raise ValueError("ibs_trials must be a positive integer")
    if ibs_cap is not None and (type(ibs_cap) is not int or ibs_cap < 1):
        raise ValueError("ibs_cap must be a positive integer or None")
    if diagnostics is not None:
        diagnostics.update(
            scoring=scoring,
            mc_seed=None,
            inner_calls=0,
            capped=0,
            rounds=[],
            candidate_count=0,
            screening_calls=0,
            outer_calls=0,
            conditional_trials=0,
        )


def _greedy_ibs(
    graph,
    source,
    target,
    budget,
    candidates,
    edge_index,
    *,
    task,
    max_hops,
    seed,
    ibs_trials,
    ibs_cap,
    diagnostics,
):
    """Greedy marginal gain with fresh paired scores on complete sets each round."""
    from scripts.conditional_ibs import score_sets, derive_seed

    selected = []
    remaining = sorted(set(map(int, candidates)), key=edge_index)
    for step in range(min(budget, len(remaining))):
        trial_seed = derive_seed(seed, "pstar", step)
        proposals = [(*selected, edge) for edge in remaining]
        scores = score_sets(
            graph,
            source,
            target,
            proposals,
            task=task,
            max_hops=max_hops,
            trials=ibs_trials,
            seed=trial_seed,
            cap=ibs_cap,
        )
        values = np.asarray(scores.entropies)
        if values.shape != (len(remaining),) or not np.isfinite(values).all():
            raise ArithmeticError("Invalid conditional entropy scores")
        winner = int(np.argmin(values))
        edge = remaining.pop(winner)
        selected.append(edge)
        if diagnostics is not None:
            calls, capped = int(np.sum(scores.inner_calls)), int(np.sum(scores.capped))
            diagnostics["outer_calls"] += ibs_trials
            diagnostics["conditional_trials"] += ibs_trials * len(proposals)
            diagnostics["inner_calls"] += calls
            diagnostics["capped"] += capped
            diagnostics["rounds"].append(
                dict(
                    step=step,
                    seed=trial_seed,
                    candidates=len(proposals),
                    chosen_input_id=edge_index(edge),
                    ties=int((values == values[winner]).sum()),
                    inner_calls=calls,
                    capped=capped,
                )
            )
    return [edge_index(e) for e in selected]


def main() -> None:
    parser = selection_parser(__doc__.splitlines()[0], dataset_help="Dataset ID or graph JSON path")
    parser.add_argument(
        "--task",
        "--query-type",
        choices=TASKS,
        default="shortest-path",
        help="Query answer used for information gain (default: shortest-path length)",
    )
    parser.add_argument(
        "--full-graph", action="store_true", help="Use the original graph for an endpoint pair"
    )
    parser.add_argument("--samples", type=int, default=1000, help="Prior worlds for Monte Carlo scoring")
    parser.add_argument("--seed", type=int, default=0, help="Monte Carlo seed")
    parser.add_argument(
        "--pool", type=int, default=PSTAR_POOL, help=POOL_HELP
    )
    parser.add_argument(
        "--scoring", choices=("mc", "plugin", "ibs"), default="mc", help="Candidate scoring (default: mc)"
    )
    parser.add_argument("--ibs-trials", type=int, default=128)
    parser.add_argument("--ibs-cap", type=int, default=None, help="Optional inner cap (biased)")
    run_selection_cli(parser, pstar_g)


if __name__ == "__main__":
    main()
