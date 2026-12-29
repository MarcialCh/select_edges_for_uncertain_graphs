"""Select the least probable uncertain edges on a single chain."""

from __future__ import annotations

import heapq

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from util.util import (
    SelectionResult,
    find_query,
    measure_selection,
    run_selection_cli,
    selection_parser,
    validate_budget,
    validate_probabilities,
    load_query_graph,
)


def _optimal_indices(candidates: list[tuple[float, int]], budget: int) -> list[int]:
    chosen = candidates if budget >= len(candidates) else heapq.nsmallest(budget, candidates)
    return [i for _, i in chosen]


def serial_exact(dataset: str, query: str | tuple[int, int], budget: int) -> SelectionResult:
    """Return zero-based edge indices and selection time in seconds."""
    validate_budget(budget)
    if Path(dataset).suffix.casefold() == ".json":
        graph, _ = load_query_graph(dataset, query)
        if (
            graph.m != graph.n - 1
            or graph.s != 0
            or graph.t != graph.n - 1
            or any((e.u, e.v) != (i, i + 1) for i, e in enumerate(graph.edges))
        ):
            raise ValueError("Expected a chain ordered from vertex 0 to n-1.")
        allowed = set(graph.eligible)
        probabilities = [e.p if i in allowed or e.p == 0 else 1.0 for i, e in enumerate(graph.edges)]
        return serial_exact_on_chain(probabilities, budget)
    edges = find_query(dataset, query)["edges"]
    return serial_exact_on_chain([p for _, _, p in edges], budget)


def serial_exact_on_chain(probabilities, budget: int) -> SelectionResult:
    """Select from an already loaded chain, timing only the selection."""
    validate_budget(budget)

    def choose():
        validate_probabilities(probabilities)
        if budget == 0 or 0 in probabilities:
            return []
        candidates = [(p, i) for i, p in enumerate(probabilities) if 0 < p < 1]
        return _optimal_indices(candidates, budget)

    return measure_selection(choose)


def main() -> None:
    parser = selection_parser(__doc__.splitlines()[0], dataset_help="Dataset ID or graph JSON path")
    run_selection_cli(parser, serial_exact)


if __name__ == "__main__":
    main()
