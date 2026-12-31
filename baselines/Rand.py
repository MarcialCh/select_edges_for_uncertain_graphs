"""Randomly verify eligible edges without replacement."""

from __future__ import annotations

from pathlib import Path

import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.standalone_baselines import rand_on_candidates
from util.util import (
    TASKS,
    SelectionResult,
    baseline_candidates,
    baseline_parser,
    run_selection_cli,
    validate_budget,
)


def rand(
    dataset: str | Path,
    query: str | tuple[int, int] | None,
    budget: int,
    *,
    full_graph: bool = False,
    task: str = "shortest-path",
    seed: int = 0,
) -> SelectionResult:
    """Include RNG setup and sampling without replacement in the selection time."""
    validate_budget(budget)
    if task not in TASKS:
        raise ValueError("Task must be shortest-path, distance, or reachability.")
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a nonnegative integer.")
    _, eligible = baseline_candidates(dataset, query, full_graph=full_graph)
    return rand_on_candidates(eligible, budget, seed=seed)


def main() -> None:
    parser = baseline_parser(__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="Seed for sampling eligible edges")
    run_selection_cli(parser, rand)


if __name__ == "__main__":
    main()
