"""Graph loading, possible-world sampling and shared selection interfaces."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from heapq import heapify, heappop
import json
import heapq
import math
from pathlib import Path
from time import perf_counter_ns
from typing import Callable, NamedTuple

import numpy as np
from numba import njit


from util import dataset_directory, project_path

DATASET_DIR = dataset_directory()
QUERY_FILE = DATASET_DIR / "queries" / "single_paths" / "paths.jsonl"
TASKS = ("shortest-path", "distance", "reachability")


class SelectionResult(NamedTuple):
    selected: list[int]
    selection_seconds: float


def binary_entropy(probability):
    """Binary entropy in bits, retaining the complement term for tiny p."""
    probability = float(probability)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Probability must be finite and in [0, 1].")
    if probability in (0.0, 1.0):
        return 0.0
    small = min(probability, 1.0 - probability)
    return (-small * math.log(small) - (1.0 - small) * math.log1p(-small)) / math.log(2.0)


def measure_selection(select: Callable[[], list[int]]) -> SelectionResult:
    """Measure selection in wall-clock seconds, then sort the edge indices."""
    started = perf_counter_ns()
    selected = select()
    elapsed = perf_counter_ns() - started
    return SelectionResult(sorted(selected), elapsed / 1e9)


def partition_ids(states, selected):
    """Group identical observations without sorting a structured multi-field dtype."""
    if not selected:
        return np.zeros(len(states), dtype=np.intp)
    packed = np.packbits(states[:, selected], axis=1)
    width = packed.shape[1]
    if width <= 8:
        storage_width = next(size for size in (1, 2, 4, 8) if size >= width)
        storage = np.zeros((len(states), storage_width), dtype=np.uint8)
        storage[:, :width] = packed
        keys = storage.view(np.dtype(f"u{storage_width}")).reshape(-1)
    else:
        keys = np.ascontiguousarray(packed).view(np.dtype((np.void, width))).reshape(-1)
    return np.unique(keys, return_inverse=True)[1]


class SampleEntropy:
    """Multiclass entropy on candidate columns with original edge IDs."""

    def __init__(self, edge_ids, states, labels, weights=None):
        self.edge_ids = tuple(map(int, edge_ids))
        self.index = {e: j for j, e in enumerate(self.edge_ids)}
        self.states = np.asarray(states, dtype=bool)
        self.labels = np.asarray(labels)
        if self.states.shape != (len(labels), len(edge_ids)) or len(self.index) != len(edge_ids):
            raise ValueError("Inconsistent sample table")
        self.weights = (
            np.full(len(labels), 1 / len(labels))
            if weights is None
            else np.asarray(weights, dtype=float) / np.sum(weights)
        )
        self.classes, self.class_ids = np.unique(labels, return_inverse=True)
        self.cache = {}

    def groups(self, selected):
        return partition_ids(self.states, [self.index[e] for e in sorted(set(selected))])

    def entropy(self, selected):
        key = tuple(sorted(set(selected)))
        if key not in self.cache:
            groups = self.groups(key)
            count = len(self.classes)
            mass = np.bincount(groups, weights=self.weights)
            joint = np.bincount(
                groups * count + self.class_ids, weights=self.weights, minlength=len(mass) * count
            ).reshape(-1, count)
            rows, cols = np.nonzero(joint)
            values = joint[rows, cols]
            self.cache[key] = float(-np.sum(values * np.log2(values / mass[rows])))
        return self.cache[key]

    def reliable(self, selected, max_dimensions=4, min_cell=8):
        if len(selected) > max_dimensions:
            return False
        sizes = np.bincount(self.groups(selected))
        return bool(np.all(sizes[sizes > 0] >= min_cell))


def grouped_categorical_entropy(groups, classes, weights):
    """H(label | group), with nonnegative compact integer IDs and unit mass."""
    groups = np.asarray(groups, dtype=np.int64)
    classes = np.asarray(classes, dtype=np.int64)
    weights = np.asarray(weights, dtype=float)
    count = int(classes.max()) + 1
    # Sparse cells prevent a groups-by-distance-alphabet allocation when most
    # sampled observation patterns or distances occur only once.
    occupied, inverse = np.unique(groups * count + classes, return_inverse=True)
    joint = np.bincount(inverse, weights=weights)
    positive = joint > 0
    occupied, cell = occupied[positive], joint[positive]
    mass = np.bincount(groups, weights=weights)
    return max(0.0, float(-np.sum(cell * np.log2(cell / mass[occupied // count]))))


def parse_terminals(query: str | tuple[int, int]) -> tuple[int, int]:
    """Read integer endpoint IDs from a source,target string or a pair."""
    if isinstance(query, str):
        try:
            source, target = map(int, query.split(","))
            return source, target
        except ValueError as error:
            raise ValueError("A full-graph query requires source,target with integer node IDs.") from error
    if isinstance(query, (tuple, list)) and len(query) == 2 and all(type(x) is int for x in query):
        return query[0], query[1]
    raise ValueError("A full-graph query requires source,target with integer node IDs.")


@dataclass(frozen=True)
class Edge:
    u: int
    v: int
    p: float


@dataclass(frozen=True)
class Graph:
    n: int
    edges: tuple[Edge, ...]
    s: int
    t: int
    directed: bool = False
    max_hops: int | None = None
    candidate_edge_ids: tuple[int, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, "edges", tuple(self.edges))
        if self.n <= 0 or not 0 <= self.s < self.n or not 0 <= self.t < self.n:
            raise ValueError("Invalid vertex count or terminals.")
        if self.max_hops is not None and self.max_hops < 0:
            raise ValueError("max_hops must be nonnegative.")
        pairs = set()
        adjacency = [[] for _ in range(self.n)]
        reverse_adjacency = [[] for _ in range(self.n)] if self.directed else None
        for i, edge in enumerate(self.edges):
            if not 0 <= edge.p <= 1 or not math.isfinite(edge.p):
                raise ValueError("Edge probabilities must be finite and in [0, 1].")
            if not 0 <= edge.u < self.n or not 0 <= edge.v < self.n:
                raise ValueError("Invalid edge endpoint.")
            pair = (edge.u, edge.v) if self.directed else tuple(sorted((edge.u, edge.v)))
            if edge.u == edge.v or pair in pairs:
                raise ValueError("This implementation accepts simple graphs without self-loops.")
            pairs.add(pair)
            adjacency[edge.u].append((edge.v, i))
            if self.directed:
                reverse_adjacency[edge.v].append((edge.u, i))
            else:
                adjacency[edge.v].append((edge.u, i))
        object.__setattr__(self, "adjacency", tuple(tuple(a) for a in adjacency))
        object.__setattr__(
            self,
            "reverse_adjacency",
            tuple(tuple(a) for a in reverse_adjacency) if self.directed else self.adjacency,
        )
        if self.candidate_edge_ids is not None:
            candidates = tuple(sorted(set(self.candidate_edge_ids)))
            if any(not isinstance(i, int) or not 0 <= i < len(self.edges) for i in candidates):
                raise ValueError("Invalid candidate edge ID.")
            object.__setattr__(self, "candidate_edge_ids", candidates)

    @property
    def m(self):
        return len(self.edges)

    @property
    def probabilities(self):
        return np.array([e.p for e in self.edges], dtype=float)

    @property
    def eligible(self):
        allowed = set(self.candidate_edge_ids) if self.candidate_edge_ids is not None else None
        return tuple(i for i in self.uncertain if allowed is None or i in allowed)

    @property
    def uncertain(self):
        """All random edges, including those that cannot be purchased for cleaning."""
        return tuple(i for i, e in enumerate(self.edges) if 0 < e.p < 1)


def load_query_graph(path: str | Path, query: str | tuple[int, int] | None = None):
    """Read a JSON graph and its optional edge lengths in input order."""
    data = json.loads(project_path(path).read_text(encoding="utf-8-sig"))
    edges = tuple(Edge(**edge) if isinstance(edge, dict) else Edge(*edge) for edge in data["edges"])
    graph = Graph(
        data["n"],
        edges,
        data["s"],
        data["t"],
        data.get("directed", False),
        data.get("max_hops"),
        data.get("candidate_edge_ids"),
    )
    if query is not None:
        source, target = parse_terminals(query)
        graph = replace(graph, s=source, t=target)
    return graph, data.get("lengths")


def independent_paths(graph):
    """Return all internally disjoint supported s-t paths, or None.

    Positive-probability dead-end chains are harmless. A branching internal
    vertex causes the conservative recognizer to reject the decomposition.
    Hop-invalid paths are omitted without changing any edge probability.
    """
    if graph.s == graph.t:
        return ((),)
    adjacency = [
        tuple((v, edge_id) for v, edge_id in neighbors if graph.edges[edge_id].p > 0)
        for neighbors in graph.adjacency
    ]
    incoming = (
        [
            tuple((v, edge_id) for v, edge_id in neighbors if graph.edges[edge_id].p > 0)
            for neighbors in graph.reverse_adjacency
        ]
        if graph.directed
        else adjacency
    )
    paths = []
    internal_vertices = set()
    for neighbor, first_edge in adjacency[graph.s]:
        vertex, previous = neighbor, graph.s
        edge_ids = [first_edge]
        visited = {graph.s}
        while vertex != graph.t:
            if vertex in visited:
                break
            if vertex in internal_vertices:
                return None
            visited.add(vertex)
            if graph.directed:
                if len(incoming[vertex]) > 1 or len(adjacency[vertex]) > 1:
                    return None
                outgoing = adjacency[vertex]
            else:
                if len(adjacency[vertex]) > 2:
                    return None
                outgoing = tuple(pair for pair in adjacency[vertex] if pair[0] != previous)
            if not outgoing:
                break
            next_vertex, edge_id = outgoing[0]
            previous, vertex = vertex, next_vertex
            edge_ids.append(edge_id)
        if vertex == graph.t:
            internal_vertices.update(visited - {graph.s})
            if graph.max_hops is None or len(edge_ids) <= graph.max_hops:
                paths.append(tuple(edge_ids))
    return tuple(paths)


def path_candidate_prefix(graph, path, eligible, max_count=None):
    """Extract the least probable candidates and retain the remaining heap."""
    heap = [(graph.edges[i].p, i) for i in path if i in eligible]
    heapify(heap)
    count = len(heap) if max_count is None else min(max_count, len(heap))
    ordered = tuple(heappop(heap)[1] for _ in range(count))
    return ordered, heap


def find_query(dataset: str, query: str | tuple[int, int], *, missing_ok: bool = False) -> dict | None:
    """Read a registered chain by path ID or endpoint pair."""
    dataset = dataset.strip().casefold()
    if isinstance(query, str):
        query = query.strip()
        if "," in query:
            query = parse_terminals(query)

    matches = []
    datasets = set()
    with QUERY_FILE.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            datasets.add(row["dataset"])
            if row["dataset"] != dataset:
                continue
            terminals = row["source"], row["target"]
            if query == row["path_id"] or query == terminals:
                matches.append(row)

    if missing_ok and not matches:
        return None
    if dataset not in datasets:
        raise ValueError(f"Unknown dataset {dataset!r}. Available datasets: {', '.join(sorted(datasets))}")
    if not matches:
        raise ValueError(
            f"Query {query!r} was not found for {dataset}. See {QUERY_FILE.with_name('chain_index.tsv')}."
        )
    if len(matches) > 1:
        path_ids = ", ".join(row["path_id"] for row in matches)
        raise ValueError(f"Multiple chains match {query!r}. Use one of these path IDs: {path_ids}")
    return matches[0]


def validate_budget(budget: int) -> None:
    """Require a nonnegative integer count of edges."""
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("Budget must be a nonnegative integer.")


def validate_probabilities(probabilities: list[float]) -> None:
    """Require a finite probability in [0, 1] for every edge."""
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
        raise ValueError("Each edge probability must be finite and in [0, 1].")


def selection_parser(description: str, *, dataset_help: str = "Dataset ID") -> argparse.ArgumentParser:
    """Build a parser for the shared dataset, query and budget arguments."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("dataset", help=dataset_help)
    parser.add_argument("query", help="Path ID or source,target")
    parser.add_argument("budget", type=int, help="Maximum number of uncertain edges to verify")
    return parser


def run_selection_cli(parser: argparse.ArgumentParser, selector) -> None:
    """Call a selector with named CLI arguments and print its result as JSON."""
    args = parser.parse_args()
    try:
        selected = selector(**vars(args))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(selected._asdict(), indent=2, allow_nan=False))


_GRAPH_MAX_DISTANCE = np.iinfo(np.int64).max


@njit(cache=True, inline="always")
def _graph_mix64(value):
    value = value + np.uint64(0x9E3779B97F4A7C15)
    value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return value ^ (value >> np.uint64(31))


@njit(cache=True, inline="always")
def _graph_state(seed, edge, probability, forced, mode):
    if forced >= 0:
        return forced == 1
    if mode == 0:
        return probability == 1.0
    if mode == 1:
        return probability > 0.0
    if probability == 1.0:
        return True
    uniform = float(_graph_mix64(seed ^ _graph_mix64(np.uint64(edge))) >> np.uint64(11)) * (
        1.0 / 9007199254740992.0
    )
    return uniform < probability


@njit(cache=True)
def _graph_columns(seeds, ids, probabilities):
    result = np.empty((len(seeds), len(ids)), dtype=np.bool_)
    for row in range(len(seeds)):
        for column in range(len(ids)):
            edge = ids[column]
            result[row, column] = _graph_state(seeds[row], edge, probabilities[edge], -1, -1)
    return result


@njit(cache=True, inline="always")
def _graph_bloom_add(bloom, edge):
    mask = np.uint64(len(bloom) * 64 - 1)
    hashed = _graph_mix64(np.uint64(edge))
    for _ in range(3):
        position = hashed & mask
        bloom[position >> np.uint64(6)] |= np.uint64(1) << (position & np.uint64(63))
        hashed = _graph_mix64(hashed)


@njit(cache=True, inline="always")
def _graph_derived_probability(u, v, n, seed):
    value = (np.uint64(u) * np.uint64(n) + np.uint64(v)) ^ seed
    value += np.uint64(0x9E3779B97F4A7C15)
    value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    value ^= value >> np.uint64(31)
    return (float(value >> np.uint64(11)) + 1.0) / 9007199254740992.0


@njit(cache=True, inline="always")
def _graph_forced_value(edge, ids, values):
    left, right = 0, len(ids)
    while left < right:
        middle = (left + right) // 2
        if ids[middle] < edge:
            left = middle + 1
        else:
            right = middle
    return values[left] if left < len(ids) and ids[left] == edge else -1


@njit(cache=True)
def _graph_dijkstra(
    source,
    target,
    weights,
    probabilities,
    offsets,
    reverse_offsets,
    reverse_ids,
    directed,
    descending,
    derive,
    attribute_seed,
    s,
    t,
    world_seed,
    forced_ids,
    forced_values,
    mode,
    stamp,
    seen_f,
    seen_b,
    distances_f,
    distances_b,
    parents_f,
    parents_b,
    parent_edges_f,
    parent_edges_b,
    trace,
    bloom,
):
    """Exact positive-weight Dijkstra, with optional two-sided search.

    A validated descending DAG uses forward search, pruning only vertices that
    cannot reach t by node order. All sums are checked before signed addition.
    """
    if s == t:
        return np.int64(0), np.int64(s), 0, 0
    if descending and s < t:
        return np.int64(-1), np.int64(-1), 0, 0
    n = len(offsets) - 1
    best = np.int64(9223372036854775807)
    meeting = np.int64(-1)
    seen_f[s] = stamp
    seen_b[t] = stamp
    distances_f[s] = 0
    distances_b[t] = 0
    forward_heap = [(np.int64(0), np.int64(s))]
    backward_heap = [(np.int64(0), np.int64(t))]
    probes, absent_count = 0, 0
    while len(forward_heap) and (descending or len(backward_heap)):
        while len(forward_heap) and forward_heap[0][0] != distances_f[forward_heap[0][1]]:
            heapq.heappop(forward_heap)
        if not descending:
            while len(backward_heap) and backward_heap[0][0] != distances_b[backward_heap[0][1]]:
                heapq.heappop(backward_heap)
        if not len(forward_heap) or (not descending and not len(backward_heap)):
            break
        if not descending and best < 9223372036854775807:
            if forward_heap[0][0] >= best - backward_heap[0][0]:
                break
        forward = descending or forward_heap[0][0] <= backward_heap[0][0]
        heap = forward_heap if forward else backward_heap
        seen = seen_f if forward else seen_b
        other_seen = seen_b if forward else seen_f
        distances = distances_f if forward else distances_b
        other_distances = distances_b if forward else distances_f
        parents = parents_f if forward else parents_b
        parent_edges = parent_edges_f if forward else parent_edges_b
        distance, u = heapq.heappop(heap)
        if descending and u == t:
            return distance, np.int64(t), probes, absent_count
        for direction in range(2):
            if directed and ((forward and direction == 1) or (not forward and direction == 0)):
                continue
            start = offsets[u] if direction == 0 else reverse_offsets[u]
            stop = offsets[u + 1] if direction == 0 else reverse_offsets[u + 1]
            for pos in range(start, stop):
                edge = np.int64(pos if direction == 0 else reverse_ids[pos])
                v = np.int64(target[edge] if direction == 0 else source[edge])
                if descending and v < t:
                    continue
                weight = np.int64(weights[edge])
                if distance > 9223372036854775807 - weight:
                    continue
                candidate = distance + weight
                if seen[v] == stamp and candidate >= distances[v]:
                    continue
                probability = (
                    _graph_derived_probability(source[edge], target[edge], n, attribute_seed)
                    if derive
                    else probabilities[edge]
                )
                forced = _graph_forced_value(edge, forced_ids, forced_values)
                probes += 1
                if len(bloom):
                    _graph_bloom_add(bloom, edge)
                if not _graph_state(world_seed, edge, probability, forced, mode):
                    if absent_count < len(trace):
                        trace[absent_count] = edge
                    absent_count += 1
                    continue
                seen[v] = stamp
                distances[v] = candidate
                parents[v] = u
                parent_edges[v] = edge
                heapq.heappush(heap, (candidate, v))
                if not descending and other_seen[v] == stamp:
                    opposite = other_distances[v]
                    if candidate <= 9223372036854775807 - opposite:
                        total = candidate + opposite
                        if total < best:
                            best, meeting = total, v
    if best == 9223372036854775807:
        return np.int64(-1), np.int64(-1), probes, absent_count
    return best, meeting, probes, absent_count


@njit(cache=True)
def _graph_sample(
    source,
    target,
    weights,
    probabilities,
    offsets,
    reverse_offsets,
    reverse_ids,
    directed,
    descending,
    derive,
    attribute_seed,
    s,
    t,
    seeds,
    forced_ids,
    forced_values,
    mode,
    first_stamp,
    seen_f,
    seen_b,
    distances_f,
    distances_b,
    parents_f,
    parents_b,
    parent_edges_f,
    parent_edges_b,
):
    result = np.empty(len(seeds), np.int64)
    counts = np.empty(len(seeds), np.int64)
    trace = np.empty(0, np.uint32)
    bloom = np.empty(0, np.uint64)
    for i in range(len(seeds)):
        distance, _, probes, _ = _graph_dijkstra(
            source,
            target,
            weights,
            probabilities,
            offsets,
            reverse_offsets,
            reverse_ids,
            directed,
            descending,
            derive,
            attribute_seed,
            s,
            t,
            seeds[i],
            forced_ids,
            forced_values,
            mode,
            first_stamp + i,
            seen_f,
            seen_b,
            distances_f,
            distances_b,
            parents_f,
            parents_b,
            parent_edges_f,
            parent_edges_b,
            trace,
            bloom,
        )
        result[i], counts[i] = distance, probes
    return result, counts


@njit(cache=True)
def _graph_sample_bloom(
    source,
    target,
    weights,
    probabilities,
    offsets,
    reverse_offsets,
    reverse_ids,
    directed,
    descending,
    derive,
    attribute_seed,
    s,
    t,
    seeds,
    first_stamp,
    seen_f,
    seen_b,
    distances_f,
    distances_b,
    parents_f,
    parents_b,
    parent_edges_f,
    parent_edges_b,
    blooms,
):
    result = np.empty(len(seeds), np.int64)
    ids, values = np.empty(0, np.int64), np.empty(0, np.int8)
    trace = np.empty(0, np.uint32)
    for i in range(len(seeds)):
        result[i], _, _, _ = _graph_dijkstra(
            source,
            target,
            weights,
            probabilities,
            offsets,
            reverse_offsets,
            reverse_ids,
            directed,
            descending,
            derive,
            attribute_seed,
            s,
            t,
            seeds[i],
            ids,
            values,
            -1,
            first_stamp + i,
            seen_f,
            seen_b,
            distances_f,
            distances_b,
            parents_f,
            parents_b,
            parent_edges_f,
            parent_edges_b,
            trace,
            blooms[i],
        )
    return result


def _graph_integer_weights(values, n, *, allow_zero=False):
    """Represent stored binary64 weights exactly, never by distance rounding."""
    values = np.asarray(values)
    minimum = 0 if allow_zero else 1
    requirement = "nonnegative" if allow_zero else "positive"
    if np.issubdtype(values.dtype, np.integer):
        if len(values) and int(values.min()) < minimum:
            raise ValueError(f"edge weights must be {requirement}")
        scale, result = 1, values
    else:
        invalid = values < 0 if allow_zero else values <= 0
        if np.any(~np.isfinite(values)) or np.any(invalid):
            raise ValueError(f"edge weights must be {requirement} and finite")
        if np.all(values == np.floor(values)):
            maximum = float(values.max()) if len(values) else 0
            if maximum >= _GRAPH_MAX_DISTANCE:
                raise ValueError("weight exceeds signed int64 range")
            dtype = np.uint16 if maximum <= 65535 else np.int64
            scale, result = 1, values.astype(dtype)
        else:
            ratios = [float(value).as_integer_ratio() for value in values]
            scale = max(denominator for _, denominator in ratios)
            integers = [numerator * (scale // denominator) for numerator, denominator in ratios]
            if max(integers) * max(1, n) >= _GRAPH_MAX_DISTANCE:
                raise ValueError("exact scaled path sums exceed int64; no rounding fallback")
            result = np.asarray(integers, dtype=np.int64)
    maximum = int(result.max()) if len(result) else 0
    if maximum * max(1, n) >= _GRAPH_MAX_DISTANCE:
        raise ValueError(f"{requirement} path-sum bound must fit signed int64")
    return result, scale


@njit(cache=True)
def _graph_count_indexes(source, target, offsets, reverse_offsets):
    for i in range(source.size):
        offsets[int(source[i]) + 1] += 1
        reverse_offsets[int(target[i]) + 1] += 1
    for i in range(1, offsets.size):
        offsets[i] += offsets[i - 1]
        reverse_offsets[i] += reverse_offsets[i - 1]


@njit(cache=True)
def _graph_scatter_reverse(target, cursor, reverse_edge_ids):
    for i in range(target.size):
        v = int(target[i])
        reverse_edge_ids[cursor[v]] = i
        cursor[v] += 1


class _ArrayGraph:
    """Full weighted possible-world graph with per-instance sampling scratch.

    All edges and original probabilities are retained. Canonical CSR inputs
    remain memory mapped; other inputs are stably ordered by source and carry
    an input_rows mapping back to the caller's original edge IDs.
    """

    def __init__(
        self, n, u, v, probabilities, lengths, directed, *, allow_zero_lengths=False, indexes=None
    ):
        if (
            isinstance(n, (bool, np.bool_))
            or not isinstance(n, (int, np.integer))
            or not 0 < n <= np.iinfo(np.uint32).max
        ):
            raise ValueError("vertex count must be a positive uint32-range integer")
        self.n, self.directed = int(n), bool(directed)
        u, v, probabilities, lengths = map(np.asanyarray, (u, v, probabilities, lengths))
        self.m = len(u)
        if (
            any(a.ndim != 1 or len(a) != self.m for a in (u, v, probabilities, lengths))
            or u.dtype.kind not in "iu"
            or v.dtype.kind not in "iu"
            or probabilities.dtype.kind not in "fiu"
            or lengths.dtype.kind not in "fiu"
            or self.m > np.iinfo(np.uint32).max
        ):
            raise ValueError("invalid edge-column shapes or dtypes")
        sorted_sources = True
        for start in range(0, self.m, 1_000_000):
            stop = min(self.m, start + 1_000_000)
            p = probabilities[start:stop]
            if np.any(~np.isfinite(p)) or np.any(p < 0) or np.any(p > 1):
                raise ValueError("invalid edge probabilities")
            if any(
                np.any(column[start:stop] < 0) or np.any(column[start:stop] >= self.n) for column in (u, v)
            ):
                raise ValueError("edge endpoint outside graph")
            if np.any(u[max(0, start - 1) : stop - 1] > u[max(1, start) : stop]):
                sorted_sources = False
        self.input_rows = None
        if not sorted_sources:
            if indexes is not None:
                raise ValueError("prebuilt CSR requires source-sorted canonical edges")
            self.input_rows = np.argsort(u, kind="stable")
            u, v, probabilities, lengths = (a[self.input_rows] for a in (u, v, probabilities, lengths))
        self.source, self.target, self.p = u, v, probabilities
        self.length_scaled, self.length_scale = _graph_integer_weights(
            lengths, self.n, allow_zero=allow_zero_lengths
        )
        self.descending = self.directed and all(
            np.all(u[start : start + 1_000_000] > v[start : start + 1_000_000])
            for start in range(0, self.m, 1_000_000)
        )
        self.derive_probabilities = False
        self.attribute_seed = np.uint64(0)
        if indexes is None:
            self.offsets = np.zeros(self.n + 1, dtype=np.uint64)
            self.reverse_offsets = np.zeros_like(self.offsets)
            self.reverse_edge_ids = np.empty(self.m, dtype=np.uint32)
            _graph_count_indexes(u, v, self.offsets, self.reverse_offsets)
            _graph_scatter_reverse(v, self.reverse_offsets[:-1].copy(), self.reverse_edge_ids)
        else:
            self.offsets, self.reverse_offsets, self.reverse_edge_ids = map(np.asanyarray, indexes)
            for pointer in (self.offsets, self.reverse_offsets):
                if (
                    pointer.ndim != 1
                    or pointer.dtype.kind not in "iu"
                    or len(pointer) != self.n + 1
                    or pointer[0] != 0
                    or pointer[-1] != self.m
                    or np.any(pointer[1:] < pointer[:-1])
                ):
                    raise ValueError("invalid CSR offsets")
            if (
                self.reverse_edge_ids.ndim != 1
                or self.reverse_edge_ids.dtype.kind not in "iu"
                or len(self.reverse_edge_ids) != self.m
            ):
                raise ValueError("invalid reverse CSR edge IDs")
            for start in range(0, self.m, 1_000_000):
                ids = self.reverse_edge_ids[start : start + 1_000_000]
                if np.any(ids < 0) or np.any(ids >= self.m):
                    raise ValueError("reverse CSR edge ID outside graph")
        self.u, self.v, self.probability, self.weight = u, v, self.p, self.length_scaled
        self._seen_f = np.zeros(self.n, dtype=np.uint32)
        self._seen_b = np.zeros_like(self._seen_f)
        self._distances_f = np.empty(self.n, dtype=np.int64)
        self._distances_b = np.empty_like(self._distances_f)
        self._parents_f = np.empty(self.n, dtype=np.uint32)
        self._parents_b = np.empty_like(self._parents_f)
        self._parent_edges_f = np.empty_like(self._parents_f)
        self._parent_edges_b = np.empty_like(self._parents_f)
        self._stamp = 1
        self.engine_metadata = {
            "distance_engine": "full_weighted_lazy_world_dijkstra_v1",
            "implementation": "standalone-util-array-graph-v1",
            "length_scale": self.length_scale,
            "weight_semantics": "stored lengths interpreted as exact binary64 rationals; no rounding",
            "derived_probabilities": False,
            "derived_probabilities_rows_exactly_checked": 0,
            "all_edges_strictly_descending": bool(self.descending),
            "distance_cutoff": None,
            "world_rng": "SplitMix64(seed xor SplitMix64(canonical_edge_id)), top 53 bits",
            "workspace_bytes": 40 * self.n,
        }

    def _reserve_stamps(self, count):
        if count + 1 >= np.iinfo(np.uint32).max:
            raise ValueError("too many worlds in one call")
        if self._stamp + count + 1 >= np.iinfo(np.uint32).max:
            self._seen_f.fill(0)
            self._seen_b.fill(0)
            self._stamp = 1
        start = self._stamp
        self._stamp += count + 1
        return start

    def _validate(self, source, target, forced_ids, forced_values):
        if not 0 <= source < self.n or not 0 <= target < self.n:
            raise ValueError("invalid query endpoints")
        raw_ids, raw_values = np.asarray(forced_ids), np.asarray(forced_values)
        if (
            raw_ids.ndim != 1
            or raw_values.ndim != 1
            or len(raw_ids) != len(raw_values)
            or (len(raw_ids) and not np.issubdtype(raw_ids.dtype, np.integer))
            or np.any(raw_ids < 0)
            or np.any(raw_ids >= self.m)
            or len(np.unique(raw_ids)) != len(raw_ids)
            or np.any((raw_values != 0) & (raw_values != 1))
        ):
            raise ValueError("invalid forced edge IDs or states")
        ids = raw_ids.astype(np.int64)
        values = raw_values.astype(np.int8)
        order = np.argsort(ids)
        ids, values = ids[order], values[order]
        if np.any((self.p[ids] == 1) & (values == 0)) or np.any((self.p[ids] == 0) & (values == 1)):
            raise ValueError("forced state contradicts deterministic edge")
        return ids, values

    def _kernel_args(self):
        return (
            self.source,
            self.target,
            self.length_scaled,
            self.p,
            self.offsets,
            self.reverse_offsets,
            self.reverse_edge_ids,
            self.directed,
            self.descending,
            self.derive_probabilities,
            self.attribute_seed,
        )

    def _workspace(self):
        return (
            self._seen_f,
            self._seen_b,
            self._distances_f,
            self._distances_b,
            self._parents_f,
            self._parents_b,
            self._parent_edges_f,
            self._parent_edges_b,
        )

    def states_for_edges(self, seeds, ids):
        ids, seeds = np.asarray(ids, dtype=np.int64), np.asarray(seeds, dtype=np.uint64)
        if ids.ndim != 1 or seeds.ndim != 1 or np.any(ids < 0) or np.any(ids >= self.m):
            raise ValueError("need vectors of valid edge IDs and world seeds")
        return _graph_columns(seeds, ids, self.p)

    def sample_distances(
        self, source, target, seeds, forced_ids=(), forced_values=(), *, return_stats=False, mode=-1
    ):
        ids, values = self._validate(source, target, forced_ids, forced_values)
        seeds = np.asarray(seeds, dtype=np.uint64)
        if seeds.ndim != 1 or mode not in (-1, 0, 1):
            raise ValueError("need a seed vector and mode -1, 0 or 1")
        distance, probes = _graph_sample(
            *self._kernel_args(),
            int(source),
            int(target),
            seeds,
            ids,
            values,
            mode,
            self._reserve_stamps(len(seeds)),
            *self._workspace(),
        )
        if return_stats:
            return distance, {
                "edge_probes": int(probes.sum()),
                "worlds": len(seeds),
                "probes_per_world": probes,
            }
        return distance

    def bounds(self, source, target, forced_ids=(), forced_values=()):
        lower = int(self.sample_distances(source, target, [0], forced_ids, forced_values, mode=1)[0])
        upper = int(self.sample_distances(source, target, [0], forced_ids, forced_values, mode=0)[0])
        return lower, upper

    def sample_distances_with_bloom(self, source, target, seeds, *, bloom_bits=1 << 20):
        """Unconditioned worlds plus no-false-negative fingerprints of probes.

        Reusing a distance is sound only if every changed edge is absent from
        this fingerprint. A hit requires recomputing with all observations.
        """
        self._validate(source, target, (), ())
        seeds = np.asarray(seeds, dtype=np.uint64)
        if (
            seeds.ndim != 1
            or isinstance(bloom_bits, bool)
            or not isinstance(bloom_bits, int)
            or bloom_bits < 64
            or bloom_bits & (bloom_bits - 1)
        ):
            raise ValueError("need a seed vector and power-of-two bloom_bits >=64")
        blooms = np.zeros((len(seeds), bloom_bits // 64), np.uint64)
        labels = _graph_sample_bloom(
            *self._kernel_args(),
            int(source),
            int(target),
            seeds,
            self._reserve_stamps(len(seeds)),
            *self._workspace(),
            blooms,
        )
        return labels, blooms

    def witness(self, source, target, seed, *, absent_limit=None, forced_ids=(), forced_values=(), mode=-1):
        ids, values = self._validate(source, target, forced_ids, forced_values)
        if absent_limit is not None and (
            isinstance(absent_limit, bool) or not isinstance(absent_limit, int) or absent_limit < 0
        ):
            raise ValueError("absent_limit must be a nonnegative integer or None")
        if mode not in (-1, 0, 1):
            raise ValueError("mode must be -1, 0 or 1")
        capacity = 1024 if absent_limit is None else max(1, 4 * (absent_limit + 1))
        while True:
            trace = np.empty(capacity, np.uint32)
            distance, meeting, probes, count = _graph_dijkstra(
                *self._kernel_args(),
                int(source),
                int(target),
                np.uint64(seed),
                ids,
                values,
                mode,
                self._reserve_stamps(1),
                *self._workspace(),
                trace,
                np.empty(0, np.uint64),
            )
            if count <= capacity or absent_limit is not None:
                break
            capacity = int(count)
        absent = np.unique(trace[: min(count, capacity)])
        complete = count <= capacity and (absent_limit is None or len(absent) <= absent_limit)
        path = []
        if distance >= 0 and source != target:
            node = int(meeting)
            while node != source:
                path.append(int(self._parent_edges_f[node]))
                node = int(self._parents_f[node])
            path.reverse()
            if not self.descending:
                node = int(meeting)
                while node != target:
                    path.append(int(self._parent_edges_b[node]))
                    node = int(self._parents_b[node])
        return {
            "distance": int(distance),
            "path": tuple(path),
            "absent": tuple(map(int, absent)) if complete else (),
            "absent_complete": bool(complete),
            "edge_probes": int(probes),
            "absent_probes": int(count),
        }


def build_array_graph(n, u, v, probabilities, lengths, directed, *, allow_zero_lengths=False):
    """Build a complete sampling graph without importing another graph package."""
    return _ArrayGraph(n, u, v, probabilities, lengths, directed, allow_zero_lengths=allow_zero_lengths)


def _catalog_source(dataset: str):
    """Resolve a dataset ID in the local manifest."""
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("Dataset must be a nonempty catalog ID")
    dataset = dataset.strip().casefold()
    data_dir = Path(DATASET_DIR)
    root = data_dir.parent
    manifest = data_dir / "manifest.json"
    if manifest.is_file():
        document = json.loads(manifest.read_text(encoding="utf-8"))
        graphs = document.get("graphs", {})
        if not isinstance(graphs, dict):
            raise ValueError(f"Invalid graphs mapping in {manifest}")
        entry = next((value for key, value in graphs.items() if key.casefold() == dataset), None)
        if entry is not None:
            base = root if document.get("path_base") == "repository_root" else data_dir
            probability = entry.get("probability_path")
            return (
                base / entry["path"],
                entry["kind"],
                base / probability if probability is not None else None,
            )

    raise ValueError(f"Unknown dataset {dataset!r} in {manifest}")


def _catalog_columns(path, kind, probability_path):
    """Read arrays, NPZ, reciprocal text or edge TSV in original row order.

    Edge IDs are zero-based input row positions, as in the original loader.
    No edge deduplication, probability filtering or endpoint remapping occurs.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Graph data does not exist: {path}")
    metadata_path = (path if path.is_dir() else path.parent) / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    info = metadata.get("graph", metadata)
    declared_n = info.get("n", info.get("nodes"))
    declared_m = info.get("m", info.get("edges", info.get("directed_edges")))
    lengths = None

    def load_array(file):
        return np.load(file, mmap_mode="r", allow_pickle=False)

    def endpoint_values(values):
        values = np.asarray(values)
        if not np.issubdtype(values.dtype, np.integer):
            if (
                values.dtype.kind not in "f"
                or not np.all(np.isfinite(values))
                or np.any(values != np.floor(values))
            ):
                raise ValueError("Endpoint columns must contain finite integers")
            if np.any(values < 0) or np.any(values >= 2**63):
                raise ValueError("Endpoint column is outside the signed int64 range")
            values = values.astype(np.int64)
        return values

    if path.is_dir() and ((path / "source.npy").is_file() or (path / "u.npy").is_file()):
        source_name, target_name = ("source", "target") if (path / "source.npy").is_file() else ("u", "v")
        u, v = load_array(path / f"{source_name}.npy"), load_array(path / f"{target_name}.npy")
        if probability_path is not None:
            p = load_array(Path(probability_path))
        else:
            probability_file = path / "probability.npy"
            if not probability_file.is_file() and (path / "p.npy").is_file():
                probability_file = path / "p.npy"
            p = load_array(probability_file)
        for name in ("length", "lengths", "weight", "weights"):
            if (path / f"{name}.npy").is_file():
                lengths = load_array(path / f"{name}.npy")
                break
    elif path.suffix.lower() == ".npz" or kind.endswith("_npz"):
        with np.load(path, allow_pickle=False) as archive:
            source_name, target_name = ("source", "target") if "source" in archive else ("u", "v")
            u, v = archive[source_name], archive[target_name]
            p = (
                load_array(Path(probability_path))
                if probability_path is not None
                else archive["probability" if "probability" in archive else "p"]
            )
            if "n" in archive:
                declared_n = np.asarray(archive["n"]).item()
            elif "nodes" in archive:
                declared_n = np.asarray(archive["nodes"]).item()
            for name in ("length", "lengths", "weight", "weights"):
                if name in archive:
                    lengths = archive[name]
                    break
    elif kind == "reciprocal_text":
        rows = np.loadtxt(path, ndmin=2)
        if rows.ndim != 2 or rows.shape[1] < 3:
            raise ValueError("Reciprocal text needs source, target and probability columns")
        u, v, p = rows[:, 0], rows[:, 1], rows[:, 2]
        if probability_path is not None:
            p = load_array(Path(probability_path))
    elif kind.endswith("_tsv"):
        rows = np.loadtxt(
            path / "edges.tsv" if path.is_dir() else path, delimiter="\t", skiprows=1, ndmin=2
        )
        if rows.ndim != 2 or rows.shape[1] < 5:
            raise ValueError("Edge TSV needs edge_id, source, target, length and probability columns")
        u, v, lengths, p = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4]
        if probability_path is not None:
            p = load_array(Path(probability_path))
    else:
        raise ValueError(f"Unsupported catalog storage {kind!r} at {path}")

    u, v = endpoint_values(u), endpoint_values(v)
    p = np.asanyarray(p)
    if any(column.ndim != 1 for column in (u, v, p)) or len(u) != len(v) or len(u) != len(p):
        raise ValueError("Graph endpoint and probability columns must be equal-length vectors")
    if lengths is not None and (np.ndim(lengths) != 1 or len(lengths) != len(u)):
        raise ValueError("Length column differs from edge count")
    if declared_m is not None and (
        isinstance(declared_m, bool) or int(declared_m) != declared_m or int(declared_m) != len(u)
    ):
        raise ValueError("Metadata edge count differs from input rows")
    if declared_n is None:
        if not len(u):
            raise ValueError("An empty graph must declare its node count")
        n = int(max(u.max(), v.max())) + 1
    else:
        if isinstance(declared_n, (bool, np.bool_)) or int(declared_n) != declared_n or int(declared_n) < 1:
            raise ValueError("Metadata node count must be a positive integer")
        n = int(declared_n)
    return n, u, v, p, lengths


def load_catalog_graph(dataset: str, *, allow_zero_lengths=False):
    """Load a complete graph and build its sampling indexes."""
    path, kind, probability_path = _catalog_source(dataset)
    path = Path(path)
    n, u, v, p, lengths = _catalog_columns(path, kind, probability_path)
    if lengths is None:
        lengths = np.ones(len(u), dtype=np.uint8)
    directed = not kind.startswith("undirected")
    metadata_path = (path if path.is_dir() else path.parent) / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    info = metadata.get("graph", metadata)
    if "directed" in info:
        if not isinstance(info["directed"], bool):
            raise ValueError("Metadata directed flag must be Boolean")
        directed = info["directed"]
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "directed" in archive:
                value = np.asarray(archive["directed"]).item()
                if not isinstance(value, (bool, np.bool_)):
                    raise ValueError("NPZ directed flag must be Boolean")
                directed = bool(value)

    names = ("offsets", "reverse_offsets", "reverse_edge_ids")
    indexes = None
    if path.is_dir() and all((path / f"{name}.npy").is_file() for name in names):
        indexes = tuple(np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in names)
    graph = _ArrayGraph(
        n, u, v, p, lengths, directed, allow_zero_lengths=allow_zero_lengths, indexes=indexes
    )
    graph.metadata = metadata
    if path.is_dir():
        graph.folder = path
    return graph


def baseline_candidates(
    dataset: str | Path, query: str | tuple[int, int] | None, *, full_graph: bool = False
):
    """Return the probability column and eligible indices in input order."""
    path = Path(dataset)
    if isinstance(dataset, Path) or path.suffix.casefold() == ".json":
        graph, _ = load_query_graph(path)
        source, target = (graph.s, graph.t) if query is None else parse_terminals(query)
        if not (0 <= source < graph.n and 0 <= target < graph.n):
            raise ValueError("Query endpoints are outside the graph's node ID range.")
        return graph.probabilities, np.asarray(graph.eligible, dtype=np.int64)

    path_id = isinstance(query, str) and "," not in query
    if not full_graph and (path_id or QUERY_FILE.is_file()):
        row = find_query(dataset, query, missing_ok=not path_id)
        if row is not None:
            probabilities = [p for _, _, p in row["edges"]]
            validate_probabilities(probabilities)
            p = np.asarray(probabilities)
            return p, np.flatnonzero((p > 0) & (p < 1))

    source, target = parse_terminals(query)
    n, u, v, p, _ = _catalog_columns(*_catalog_source(dataset))
    if not (0 <= source < n and 0 <= target < n):
        raise ValueError("Query endpoints are outside the graph's node ID range.")
    return p, np.flatnonzero((p > 0) & (p < 1) & (u != v))


def baseline_parser(description: str) -> argparse.ArgumentParser:
    """Build the command-line arguments shared by the task-independent baselines."""
    parser = selection_parser(description, dataset_help="Dataset ID or graph JSON path")
    parser.add_argument(
        "--full-graph", action="store_true", help="Use the original graph for an endpoint pair"
    )
    parser.add_argument(
        "--task",
        "--query-type",
        choices=TASKS,
        default="shortest-path",
        help="Query task. This baseline's selection rule is the same for both tasks.",
    )
    return parser


def query_labels(distances, task: str, max_hops: int | None = None):
    """Convert distance labels (-1 for unreachable) to the selected query task."""
    if task not in TASKS:
        raise ValueError("Task must be shortest-path, distance, or reachability.")
    if task != "reachability":
        return distances
    reachable = distances >= 0
    return reachable if max_hops is None else reachable & (distances <= max_hops)
