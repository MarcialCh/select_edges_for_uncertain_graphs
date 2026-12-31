"""Verify eligible edges whose existence probabilities are closest to 0.5."""

from __future__ import annotations

from pathlib import Path

import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.standalone_baselines import prob_on_candidates
from util.util import (
    TASKS,
    SelectionResult,
    baseline_candidates,
    baseline_parser,
    run_selection_cli,
    validate_budget,
)


def prob(
    dataset: str | Path,
    query: str | tuple[int, int] | None,
    budget: int,
    *,
    full_graph: bool = False,
    task: str = "shortest-path",
) -> SelectionResult:
    """Return sorted edge indices and the time spent ranking and selecting."""
    validate_budget(budget)
    if task not in TASKS:
        raise ValueError("Task must be shortest-path, distance, or reachability.")
    probabilities, eligible = baseline_candidates(dataset, query, full_graph=full_graph)
    return prob_on_candidates(probabilities, eligible, budget)


def main() -> None:
    parser = baseline_parser(__doc__.splitlines()[0])
    run_selection_cli(parser, prob)


if __name__ == "__main__":
    main()
