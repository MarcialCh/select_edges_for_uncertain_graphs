"""Select edges by path entropy with a fixed verification budget."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from heapq import heappop, heappush
from itertools import islice
import json
import math
from pathlib import Path
import sys
from typing import NamedTuple

import networkx as nx

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from util import util as _util

QUERY_FILE, TASKS, SelectionResult = _util.QUERY_FILE, _util.TASKS, _util.SelectionResult
find_query, measure_selection = _util.find_query, _util.measure_selection
parse_terminals, run_selection_cli = _util.parse_terminals, _util.run_selection_cli
selection_parser = _util.selection_parser
validate_budget, validate_probabilities = _util.validate_budget, _util.validate_probabilities


class Edge(NamedTuple):
    u: int
    v: int
    p: float


@dataclass(frozen=True)
class _UnitGraph:
    n: int
    edges: tuple[Edge, ...]
    s: int
    t: int
    directed: bool
    max_hops: int | None = None
    candidate_edge_ids: tuple[int, ...] | None = None
    adjacency: tuple = field(init=False, repr=False)
    reverse_adjacency: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if not (0 <= self.s < self.n and 0 <= self.t < self.n):
            raise ValueError("Invalid vertex count or terminals.")
        if self.max_hops is not None and self.max_hops < 0:
            raise ValueError("max_hops must be nonnegative.")
        validate_probabilities([edge.p for edge in self.edges])
        pairs = set()
        adjacency = [[] for _ in range(self.n)]
        reverse = [[] for _ in range(self.n)] if self.directed else adjacency
        for i, (u, v, _) in enumerate(self.edges):
            if not (0 <= u < self.n and 0 <= v < self.n):
                raise ValueError("Invalid edge endpoint.")
            pair = (u, v) if self.directed else (min(u, v), max(u, v))
            if u == v or pair in pairs:
                raise ValueError("Expected a simple graph without self-loops.")
            pairs.add(pair)
            adjacency[u].append((v, i))
            reverse[v].append((u, i))
        object.__setattr__(self, "adjacency", tuple(tuple(neighbors) for neighbors in adjacency))
        object.__setattr__(
            self,
            "reverse_adjacency",
            tuple(tuple(neighbors) for neighbors in reverse) if self.directed else self.adjacency,
        )
        if self.candidate_edge_ids is not None and any(
            not isinstance(i, int) or not 0 <= i < len(self.edges) for i in self.candidate_edge_ids
        ):
            raise ValueError("Invalid candidate edge ID.")

    @property
    def m(self):
        return len(self.edges)

    @property
    def uncertain(self):
        return tuple(i for i, edge in enumerate(self.edges) if 0 < edge.p < 1)

    @property
    def probabilities(self):
        import numpy as np

        return np.asarray([edge.p for edge in self.edges], dtype=float)

    @property
    def eligible(self):
        allowed = None if self.candidate_edge_ids is None else set(self.candidate_edge_ids)
        return tuple(i for i in self.uncertain if allowed is None or i in allowed)


def load_path_graph(path, *, require_unit_lengths=False):
    data = json.loads(_util.project_path(path).read_text(encoding="utf-8-sig"))
    if require_unit_lengths and data.get("lengths") is not None:
        raise ValueError(f"Extracted parallel benchmark expects unit edge lengths: {path}")
    edges = tuple(Edge(**row) if isinstance(row, dict) else Edge(*row) for row in data["edges"])
    return _UnitGraph(
        data["n"],
        edges,
        data["s"],
        data["t"],
        data.get("directed", False),
        data.get("max_hops"),
        data.get("candidate_edge_ids"),
    )


_load_unit_graph = load_path_graph


def _c1_select(
    network, source, target, budget, path_count, *, variant="shortest", eligible=None, max_hops=None
):
    """Fixed-set adaptation. Only distinct eligible uncertain edges cost budget.

    shortest retains the minimum-length-path restriction. top-r considers
    the r shortest simple paths including longer alternatives. Both rank by
    path-event entropy before verification; neither observes edge outcomes.
    """
    if variant not in ("shortest", "top-r"):
        raise ValueError("variant must be shortest or top-r")
    if type(path_count) is not int or path_count < 1:
        raise ValueError("r must be a positive integer")
    paths = nx.shortest_simple_paths if variant == "top-r" else nx.all_shortest_paths
    try:
        paths = [
            list(zip(path, path[1:]))
            for path in islice(paths(network, source, target, weight="weight"), path_count)
            if max_hops is None or len(path) - 1 <= max_hops
        ]
    except nx.NetworkXNoPath:
        return []

    def score(path):
        return _util.binary_entropy(math.prod(network.edges[e]["p"] for e in path))

    selected, used = [], set()
    for path in sorted(paths, key=score, reverse=True):
        remaining = budget - len(selected)
        if not remaining:
            break
        pending = []
        for e in path:
            data = network.edges[e]
            eid = data["edge_id"]
            if 0 < data["p"] < 1 and eid not in used and (eligible is None or eid in eligible):
                pending.append(e)
        if len(pending) > remaining:
            pending.sort(key=lambda e: -_util.binary_entropy(network.edges[e]["p"]))
        for e in pending[:remaining]:
            selected.append(e)
            used.add(network.edges[e]["edge_id"])
    return selected


def path_g_on_graph(
    graph,
    budget: int,
    *,
    task: str = "shortest-path",
    r: int | None = None,
    sort_output: bool = True,
    variant="shortest",
    lengths=None,
) -> list[int]:
    """Run PATH_G on a unit-length graph, honoring hop bounds for reachability."""
    validate_budget(budget)
    if task not in TASKS:
        raise ValueError("Task must be shortest-path, distance, or reachability.")
    if r is not None and (isinstance(r, bool) or not isinstance(r, int) or r < 1):
        raise ValueError("r must be a positive integer.")
    eligible = set(graph.eligible)
    if not budget or not eligible or graph.s == graph.t:
        return []
    network = nx.DiGraph() if graph.directed else nx.Graph()
    network.add_nodes_from(range(graph.n))
    weights = None
    if lengths is not None and task != "reachability":
        import numpy as np

        if np.asarray(lengths).shape != (graph.m,):
            raise ValueError("Provide one length per edge")
        weights, _ = _util._graph_integer_weights(lengths, graph.n, allow_zero=True)
    for index, edge in enumerate(graph.edges):
        if edge.p > 0:
            network.add_edge(
                edge.u,
                edge.v,
                p=edge.p,
                edge_id=index,
                weight=1 if weights is None else int(weights[index]),
            )
    try:
        distance = nx.shortest_path_length(network, graph.s, graph.t)
    except nx.NetworkXNoPath:
        return []
    max_hops = graph.max_hops if task == "reachability" else None
    if max_hops is not None and distance > max_hops:
        return []
    path_count = r if r is not None else 3 * math.ceil(budget / (max_hops or 2))
    occurrences = _c1_select(
        network, graph.s, graph.t, budget, path_count, variant=variant, eligible=eligible, max_hops=max_hops
    )
    selected = {network.edges[edge]["edge_id"] for edge in occurrences} & eligible
    return sorted(selected) if sort_output else list(selected)


def timed_path_g_on_graph(
    graph, budget: int, *, task: str = "shortest-path", r=None, variant="shortest", lengths=None
) -> SelectionResult:
    """Time PATH_G selection on a loaded unit-length graph."""
    return measure_selection(
        lambda: path_g_on_graph(
            graph, budget, task=task, sort_output=False, r=r, variant=variant, lengths=lengths
        )
    )


def _validate_catalog_endpoints(graph, source, target):
    if not (0 <= source < graph.n and 0 <= target < graph.n):
        raise ValueError("Query endpoints are outside the graph's node ID range.")


def _load_catalog_support(dataset):
    return _util.load_catalog_graph(dataset, allow_zero_lengths=True)


def _neighbors(graph, u, reverse, weights):
    if not reverse or not graph.directed:
        for edge in range(int(graph.offsets[u]), int(graph.offsets[u + 1])):
            if graph.p[edge] > 0:
                yield int(graph.target[edge]), edge, 1 if weights is None else int(weights[edge])
    if reverse or not graph.directed:
        for i in range(int(graph.reverse_offsets[u]), int(graph.reverse_offsets[u + 1])):
            edge = int(graph.reverse_edge_ids[i])
            if graph.p[edge] > 0:
                yield int(graph.source[edge]), edge, 1 if weights is None else int(weights[edge])


def _catalog_distances(graph, source, target, weights):
    """Get the shortest distance and both maps up to floor(distance/2)."""
    distances = ({source: 0}, {target: 0})
    queues = ([(0, source)], [(0, target)])
    descending = getattr(graph, "descending", False)
    if descending and source < target:
        return None, distances
    minimum_node, maximum_node = (target, source) if descending else (0, graph.n - 1)

    def expand(side, cutoff):
        distance, u = heappop(queues[side])
        if distance != distances[side][u] or distance >= cutoff:
            return math.inf
        best = math.inf
        for v, _, weight in _neighbors(graph, u, side, weights):
            if not minimum_node <= v <= maximum_node:
                continue
            proposed = distance + weight
            if proposed <= cutoff and proposed < distances[side].get(v, math.inf):
                distances[side][v] = proposed
                heappush(queues[side], (proposed, v))
                best = min(best, proposed + distances[1 - side].get(v, math.inf))
        return best

    best = math.inf

    while queues[0] and queues[1] and queues[0][0][0] + queues[1][0][0] < best:
        side = int(len(queues[1]) < len(queues[0]))
        best = min(best, expand(side, best))
    if best == math.inf:
        return None, distances
    half = best // 2
    for side, queue in enumerate(queues):
        while queue and queue[0][0] <= half:
            expand(side, half)
    return best, tuple({u: d for u, d in side.items() if d <= half} for side in distances)


def _catalog_corridor(graph, distance, forward, reverse, weights):
    """Collect all tight prefixes and suffixes attached to midpoint arcs."""
    half = distance // 2
    # Each shortest path has one arc that first carries its cost above half.
    crossings = [
        (u, v, edge, length)
        for u, before in forward.items()
        for v, edge, length in _neighbors(graph, u, False, weights)
        if before + length > half and before + length + reverse.get(v, math.inf) == distance
    ]
    arcs = set(crossings)
    left = {u for u, _, _, _ in crossings}
    right = {v for _, v, _, _ in crossings}
    for reverse_search, reached, seeds in ((True, forward, left), (False, reverse, right)):
        pending = list(seeds)
        for u in pending:
            for v, edge, length in _neighbors(graph, u, reverse_search, weights):
                if reached.get(v, math.inf) + length != reached[u]:
                    continue
                arcs.add((v, u, edge, length) if reverse_search else (u, v, edge, length))
                if v not in seeds:
                    seeds.add(v)
                    pending.append(v)
    return sorted(
        arcs,
        key=lambda arc: (
            forward[arc[0]] if arc[0] in left else distance - reverse[arc[0]],
            arc[0],
            arc[1],
            arc[2],
        ),
    )


def _prepare_catalog_path(graph, source, target, task):
    """Find the full shortest corridor and its minimum branch hop count."""

    _validate_catalog_endpoints(graph, source, target)
    if source == target:
        return None
    weights = None if task == "reachability" else graph.length_scaled
    distance, (forward, reverse) = _catalog_distances(graph, source, target, weights)
    if distance is None:
        return None
    arcs = _catalog_corridor(graph, distance, forward, reverse, weights)
    hops = {source: 0}
    network = nx.DiGraph()
    network.add_nodes_from(sorted({u for u, _, _, _ in arcs} | {v for _, v, _, _ in arcs}))
    for u, v, edge, length in arcs:
        hops[v] = min(hops.get(v, math.inf), hops[u] + 1)
        network.add_edge(u, v, weight=length, p=float(graph.p[edge]), edge_id=edge)
    return network, source, target, hops[target], getattr(graph, "input_rows", None)


def _select_prepared_catalog_path(prepared, budget, *, r=None):
    """Run PATH_G at one budget and map the result to original graph edge IDs."""
    if not budget or prepared is None:
        return []
    if isinstance(budget, bool) or int(budget) != budget or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    budget = int(budget)
    network, source, target, support_hops, input_rows = prepared
    occurrences = _c1_select(
        network, source, target, budget, r if r is not None else 3 * math.ceil(budget / support_hops)
    )
    selected = {network.edges[edge]["edge_id"] for edge in occurrences if 0 < network.edges[edge]["p"] < 1}
    return [int(input_rows[i]) for i in selected] if input_rows is not None else list(selected)


def _path_g_on_catalog_graph(graph, source, target, budget, task, *, variant="shortest", r=None):
    if budget == 0:
        _validate_catalog_endpoints(graph, source, target)
        return []
    weights = None if task == "reachability" else graph.length_scaled
    if variant == "top-r" or (weights is not None and len(weights) and weights.min() == 0):
        _validate_catalog_endpoints(graph, source, target)
        network = nx.DiGraph() if graph.directed else nx.Graph()
        network.add_nodes_from((source, target))
        for idx, p in enumerate(graph.p):
            if p > 0:
                network.add_edge(
                    int(graph.source[idx]),
                    int(graph.target[idx]),
                    weight=1 if weights is None else int(weights[idx]),
                    edge_id=idx,
                    p=float(p),
                )
        paths = _c1_select(
            network,
            source,
            target,
            budget,
            r if r is not None else 3 * math.ceil(budget / 2),
            variant=variant,
        )
        ids = [network.edges[e]["edge_id"] for e in paths]
        return ids if graph.input_rows is None else [int(graph.input_rows[i]) for i in ids]
    if variant != "shortest":
        raise ValueError("variant must be shortest or top-r")
    prepared = _prepare_catalog_path(graph, source, target, task)
    return _select_prepared_catalog_path(prepared, budget, r=r)


def path_g(
    dataset: str | Path,
    query: str | tuple[int, int] | None,
    budget: int,
    *,
    task: str = "shortest-path",
    full_graph: bool = False,
    r=None,
    variant="shortest",
) -> SelectionResult:
    """Return PATH_G edge indices and selection time in seconds."""
    validate_budget(budget)
    if task not in TASKS:
        raise ValueError("Task must be shortest-path, distance, or reachability.")
    path = Path(dataset)
    if isinstance(dataset, Path) or path.suffix.casefold() == ".json":
        graph, lengths = _util.load_query_graph(path)
        if query is not None:
            source, target = parse_terminals(query)
            graph = replace(graph, s=source, t=target)
        return timed_path_g_on_graph(graph, budget, task=task, r=r, variant=variant, lengths=lengths)

    path_id = isinstance(query, str) and "," not in query
    if not full_graph and (path_id or QUERY_FILE.is_file()):
        row = find_query(dataset, query, missing_ok=not path_id)
        if row is not None:
            edges = tuple(Edge(i, i + 1, p) for i, (_, _, p) in enumerate(row["edges"]))
            graph = _UnitGraph(len(edges) + 1, edges, 0, len(edges), directed=True)
            return timed_path_g_on_graph(graph, budget, task=task, r=r, variant=variant)
    source, target = parse_terminals(query)
    graph = _load_catalog_support(dataset)
    return measure_selection(
        lambda: _path_g_on_catalog_graph(graph, source, target, budget, task, r=r, variant=variant)
    )


def main() -> None:
    parser = selection_parser(__doc__.splitlines()[0], dataset_help="Dataset ID or graph JSON path")
    parser.add_argument(
        "--task",
        "--query-type",
        choices=TASKS,
        default="shortest-path",
        help="Query task (default: shortest-path length)",
    )
    parser.add_argument(
        "--full-graph", action="store_true", help="Use the original graph for an endpoint pair"
    )
    parser.add_argument("--variant", choices=("shortest", "top-r"), default="shortest")
    parser.add_argument("--r", type=int, help="Number of paths considered")
    run_selection_cli(parser, path_g)


if __name__ == "__main__":
    main()
