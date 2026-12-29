"""Recompute the LastFM series and parallel comparisons in Figures 5–12."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
from statistics import fmean, median

from baselines.PATH_G import timed_path_g_on_graph
from baselines.PSTAR_G import pstar_g_on_chain, pstar_g_on_parallel_graph
from baselines.standalone_baselines import prob_on_candidates
from method import parallel_exact
from method.serial_exact import _optimal_indices
from scripts.structured_entropy import posterior_entropy
from util.util import DATASET_DIR, SelectionResult, independent_paths, load_query_graph, measure_selection


BUDGETS = (0, 1, 2, 3, 4, 8, 16)
QUERIES = DATASET_DIR / "queries"


def seed_for(label):
    return int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little")


def read_cases(quick):
    for structure, filename in (
        ("chain", "single_paths/paths.jsonl"),
        ("parallel", "parallel_distinct_lengths/queries.jsonl"),
    ):
        path = QUERIES / filename
        with path.open(encoding="utf-8") as file:
            for row in map(json.loads, file):
                if row["dataset"] != "lastfm":
                    continue
                if structure == "chain":
                    name = row["chain_graphs"]["probability"]
                    query_id = row["path_id"]
                    seed = seed_for(name)
                    branches = (tuple(range(len(row["edges"]))),)
                else:
                    name = row["graph_file"]
                    query_id = row["query_id"]
                    seed = seed_for(f"parallel:lastfm:{query_id}")
                    branches = tuple(map(tuple, row["branch_edge_indices"]))
                graph, lengths = load_query_graph(path.parent / name)
                if (
                    lengths is not None
                    or graph.max_hops is not None
                    or set(independent_paths(graph) or ()) != set(branches)
                    or sorted(i for path_ids in branches for i in path_ids) != list(range(graph.m))
                ):
                    raise ValueError(f"Incorrect unit-length path structure for {query_id}")
                yield structure, query_id, graph, branches, seed
                if quick:
                    break


def selectors(graph, branches, seed, task, diagnostics):
    probabilities = graph.probabilities
    eligible = graph.eligible
    order = list(eligible)
    random.Random(seed).shuffle(order)

    def rand(budget):
        if not budget or budget >= len(order):
            return SelectionResult(sorted(order[:budget]), 0.0)
        return measure_selection(lambda: order[:budget])

    if len(branches) == 1:
        # The original timing excludes screening and the random permutation.
        candidates = [(float(probabilities[i]), i) for i in eligible]
        methods = {
            "SerialExact": lambda b: measure_selection(lambda: _optimal_indices(candidates, b)),
            "PSTAR_G": lambda b: pstar_g_on_chain(probabilities, b),
        }
    else:

        def parallel(budget, mode):
            return parallel_exact.parallel_exact_on_graph(
                graph,
                budget,
                task=task,
                reachability_mode=mode,
                seed=seed,
                allocation_samples=256,
                observation_samples=256,
                diagnostics=diagnostics[mode],
            )

        methods = {
            "ParallelExact": lambda b: parallel(b, "exact"),
            "PSTAR_G": lambda b: pstar_g_on_parallel_graph(
                graph, branches, b, task=task, samples=512, pool=128, seed=seed, scoring="plugin"
            ),
        }
        if task == "reachability":
            methods["ParallelExact-"] = lambda b: parallel(b, "auto")
    methods.update(
        {
            "PATH_G": lambda b: timed_path_g_on_graph(graph, b, task=task, r=1),
            "Rand": rand,
            "Prob": lambda b: prob_on_candidates(probabilities, eligible, b),
        }
    )
    return methods


def measure(case, task, budgets, rng):
    structure, query_id, graph, branches, seed = case
    diagnostics = {"auto": {}, "exact": {}}
    methods = selectors(graph, branches, seed, task, diagnostics)
    repeats = 3 if structure == "chain" else 1
    probabilities = graph.probabilities
    prior = posterior_entropy(probabilities, branches, (), task)
    eligible = set(graph.eligible)
    for budget in budgets:
        order = list(methods)
        times = defaultdict(list)
        choices = {}
        for _ in range(repeats):
            rng.shuffle(order)
            for name in order:
                ids, seconds = methods[name](budget)
                if ids != choices.setdefault(name, ids):
                    raise RuntimeError(f"Unstable selection for {query_id}, {name}")
                times[name].append(seconds * 1000)
        for name, ids in choices.items():
            if ids != sorted(set(ids)) or len(ids) > budget or not set(ids) <= eligible:
                raise ValueError(f"Invalid selection for {query_id}, {name}, budget {budget}")
            stats = {"ParallelExact": diagnostics["exact"], "ParallelExact-": diagnostics["auto"]}.get(
                name, {}
            )
            value = posterior_entropy(probabilities, branches, ids, task)
            yield dict(
                structure=structure,
                task="both" if structure == "chain" else task,
                query_id=query_id,
                path_count=len(branches),
                budget=budget,
                method=name,
                cost=len(ids),
                selected_local_ids=",".join(map(str, ids)),
                seed=seed,
                prior_entropy_bits=prior,
                posterior_entropy_bits=value,
                information_gain_bits=prior - value,
                selection_ms=median(times[name]),
                allocations_scored=stats.get("allocations_scored", ""),
                allocation_search_limited=stats.get("allocation_search_limited", ""),
            )


def summarize(rows, by_count=False):
    keys = ("structure", "task", "budget", "method")
    if by_count:
        keys += ("path_count",)
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for key, group in sorted(groups.items()):
        summary = dict(zip(keys, key), queries=len(group))
        for field in (
            "cost",
            "prior_entropy_bits",
            "posterior_entropy_bits",
            "information_gain_bits",
            "selection_ms",
        ):
            summary["mean_" + field] = fmean(r[field] for r in group)
        yield summary


def write_tsv(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def run(quick, output):
    budgets = (3,) if quick else BUDGETS
    cases = list(read_cases(quick))
    if not quick and [sum(c[0] == s for c in cases) for s in ("chain", "parallel")] != [100, 54]:
        raise ValueError("Expected 100 LastFM chains and 54 distinct-length parallel queries.")
    chain_rng = random.Random(20261201)
    rows = []
    for case in cases:
        if case[0] == "chain":
            rows.extend(measure(case, "shortest-path", budgets, chain_rng))
    for task in ("shortest-path", "reachability"):
        print(f"Running parallel queries for {task}", flush=True)
        for case in cases:
            if case[0] == "parallel":
                rows.extend(measure(case, task, budgets, random.Random(case[-1])))
    if quick:
        for row in rows:
            if row["method"] in ("SerialExact", "ParallelExact"):
                print(row["query_id"], row["task"], row["method"], row["selected_local_ids"])
        return
    by_count = [r for r in rows if r["structure"] == "parallel" and r["budget"] == 16]
    output.mkdir(parents=True, exist_ok=True)
    write_tsv(output / "by_budget.tsv", summarize(rows))
    write_tsv(output / "by_path_count.tsv", summarize(by_count, by_count=True))
    print(f"Saved structured summaries in {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run one chain and one parallel query at B=3.")
    parser.add_argument("--output", type=Path, default=Path("results/structures"))
    args = parser.parse_args()
    if not args.quick and args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error(f"Choose an empty output directory. {args.output} already contains files.")
    default_limit = parallel_exact.DEFAULT_EXACT_WORK_LIMIT
    try:
        parallel_exact.DEFAULT_EXACT_WORK_LIMIT = 50_000
        run(args.quick, args.output)
    finally:
        parallel_exact.DEFAULT_EXACT_WORK_LIMIT = default_limit


if __name__ == "__main__":
    main()
