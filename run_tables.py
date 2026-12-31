"""Compare GeneralSelect and PSTAR_G on the supplied LastFM endpoint pairs."""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns

import numpy as np

from baselines.PSTAR_G import _sampled_graph
from method.general_select import _EntropyScorer, _prepare_selection, _select_from_prepared
from scripts.conditional_ibs import derive_seed, score_sets
from util.util import DATASET_DIR, load_catalog_graph

TASKS = ("shortest-path", "reachability")
CATEGORIES = ("hop2", "hop4", "hop6", "other")
BUDGETS = tuple(range(4, 17, 2))
PSTAR_POOL = 128


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_tsv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def seed_for(*parts):
    message = ":".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(message).digest()[:8], "little")


@lru_cache(maxsize=1)
def graph_and_ids():
    graph = load_catalog_graph("lastfm")
    inverse = np.arange(graph.m) if graph.input_rows is None else np.argsort(graph.input_rows)
    return graph, inverse


def select(row, task, budgets, pstar_pool=PSTAR_POOL):
    graph, inverse = graph_and_ids()
    s, t = int(row["source"]), int(row["target"])
    selection_seed = seed_for(20261204, "lastfm", s, t, task, "selection")
    identity = json.dumps(["lastfm", row["query_id"], s, t]).encode()
    key = hashlib.sha256(identity).hexdigest()
    evaluation_seed = derive_seed(20261213, "frozen-conditional-ibs-v1", key, task)
    options = dict(
        task=task,
        max_hops=None,
        allowed=None,
        weight_mode="distance-stratified",
        samples=1000,
        representatives=20,
        seed=selection_seed,
        k_s=4,
        singleton_pool="certificate",
        general_policy="legacy",
        mc_seed=selection_seed,
    )
    limits = dict(k_s=4, k_c=4, k_p=4, scoring="mc", prune=True)
    order_rng = random.Random(seed_for(selection_seed, row["query_id"], task, "runtime-v1"))

    def pstar(budget):
        return _sampled_graph(graph, s, t, budget, 1000, selection_seed, pstar_pool, task=task, scoring="mc")

    # Warm up both selection paths before recording any durations.
    warm = _prepare_selection(graph, s, t, **options)
    _select_from_prepared(graph, warm, max(budgets), **limits)
    pstar(max(budgets))
    start = perf_counter_ns()
    prepared = _prepare_selection(graph, s, t, **options)
    prepare_ns = perf_counter_ns() - start
    sets = {(): 0}
    records = []
    for b in budgets:
        rec = dict(
            query_id=row["query_id"],
            source=s,
            target=t,
            task=task,
            category=row["category"],
            budget=b,
            selection_seed=selection_seed,
            evaluation_seed=evaluation_seed,
        )
        order = ["general", "pstar"]
        order_rng.shuffle(order)
        for method in order:
            if method == "general":
                scorer = _EntropyScorer(graph, prepared.seeds, prepared.label_ids, prepared.world_weights)
                fresh = prepared._replace(entropy_scorer=scorer)
                start = perf_counter_ns()
                ids = _select_from_prepared(graph, fresh, b, **limits)
                elapsed = perf_counter_ns() - start + prepare_ns
            else:
                start = perf_counter_ns()
                ids = pstar(b)
                elapsed = perf_counter_ns() - start
            ids = sorted(map(int, ids))
            if len(ids) > b or len(set(ids)) != len(ids) or any(i < 0 or i >= graph.m for i in ids):
                raise ValueError(f"Invalid selection for {row['query_id']} and {method}")
            canonical = tuple(sorted(int(inverse[i]) for i in ids))
            if any(not 0 < graph.p[i] < 1 for i in canonical):
                raise ValueError("Selected a deterministic edge")
            rec[method + "_ids"] = ",".join(map(str, ids))
            rec[method + "_seconds"] = elapsed / 1e9
            rec[method + "_index"] = sets.setdefault(canonical, len(sets))
        records.append(rec)
    return records, list(sets)


def evaluate(job):
    row, sets = job
    graph, _ = graph_and_ids()
    scores = score_sets(
        graph,
        row["source"],
        row["target"],
        sets,
        task=row["task"],
        trials=10000,
        seed=row["evaluation_seed"],
        cap=None,
    )
    if scores.capped.any() or not np.isfinite(scores.values).all():
        raise ArithmeticError("Incomplete conditional inverse binomial sampling")
    return scores.values


def aggregate(records, values):
    for rec in records:
        rec["prior_bits"] = float(values[0].mean())
        for method in ("general", "pstar"):
            idx = rec.pop(method + "_index")
            rec[method + "_posterior_bits"] = float(values[idx].mean())
            rec[method + "_ig_bits"] = float((values[0] - values[idx]).mean())
        a, b = rec["general_ig_bits"], rec["pstar_ig_bits"]
        rec["ig_ratio"] = a / b if a > 0 and b > 0 else None
        rec["time_ratio"] = rec["general_seconds"] / rec["pstar_seconds"]
    return records


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["task"], row["budget"], row["category"]].append(row)
    summary = []
    for task, b, category in sorted(
        groups, key=lambda x: (TASKS.index(x[0]), x[1], CATEGORIES.index(x[2]))
    ):
        rows = groups[task, b, category]
        gains = [r["ig_ratio"] for r in rows if r["ig_ratio"] is not None]
        summary.append(
            dict(
                table=TASKS.index(task) + 1,
                task=task,
                budget=b,
                category=category,
                queries=len(rows),
                retained=len(gains),
                excluded=len(rows) - len(gains),
                ig_ratio=fmean(gains) if gains else None,
                time_ratio=fmean(r["time_ratio"] for r in rows),
            )
        )
    return summary


def write_summary(records, output, pstar_pool):
    rows = summarize(records)
    for row in rows:
        row["pstar_pool"] = pstar_pool
        ratio = row["ig_ratio"]
        row["displayed_ig"] = f"{ratio:.2f}" if ratio is not None else ""
    output.mkdir(parents=True, exist_ok=True)
    write_tsv(output / "comparison.tsv", rows)
    print(f"Saved the LastFM sample comparison in {output / 'comparison.tsv'}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/tables"))
    parser.add_argument("--workers", type=int, default=1, help="Parallel CIBS workers, after selection")
    parser.add_argument("--pstar-pool", type=int, default=PSTAR_POOL,
                        help="PSTAR_G candidate cap, raised to the budget if needed (default 128, paper 12)")
    parser.add_argument("--details", action="store_true", help="Also save per-query measurements")
    parser.add_argument("--quick", action="store_true", help="Print selected edges at budget 4 without CIBS")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.pstar_pool < 1:
        parser.error("--pstar-pool must be positive")
    if not args.quick and args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error(f"Choose an empty output directory. {args.output} already contains files.")
    queries = read_tsv(DATASET_DIR / "queries/general/queries.tsv")
    if (
        not queries
        or len({q["query_id"] for q in queries}) != len(queries)
        or any(q["dataset"] != "lastfm" or q["category"] not in CATEGORIES for q in queries)
    ):
        parser.error("Expected distinct LastFM queries with valid categories")
    budgets = (4,) if args.quick else BUDGETS
    jobs = []
    for i, query in enumerate(queries, 1):
        for task in TASKS:
            jobs.append(select(query, task, budgets, args.pstar_pool))
        if i % 8 == 0 or i == len(queries):
            print(f"Selected edges for {i}/{len(queries)} pairs", flush=True)
    if args.quick:
        for rows, _ in jobs:
            for row in rows:
                print(row["query_id"], row["task"], "GeneralSelect", row["general_ids"])
                print(row["query_id"], row["task"], "PSTAR_G", row["pstar_ids"])
        return
    records = []
    # Each batch regenerates the same outer worlds for a task. Splitting sets
    # lets workers share long CIBS waits without changing the paired draws.
    batches = []
    sizes = []
    for rows, sets in jobs:
        width = max(1, (len(sets) + args.workers - 1) // args.workers)
        parts = [sets[i : i + width] for i in range(0, len(sets), width)]
        sizes.append(len(parts))
        batches.extend((rows[0], part) for part in parts)
    with ProcessPoolExecutor(args.workers) as pool:
        scores = pool.map(evaluate, batches)
        for i, ((rows, _), n) in enumerate(zip(jobs, sizes, strict=True), 1):
            values = np.vstack([next(scores) for _ in range(n)])
            records.extend(aggregate(rows, values))
            if i % 8 == 0 or i == len(jobs):
                print(f"Evaluated {i}/{len(jobs)} query-task pairs", flush=True)
    write_summary(records, args.output, args.pstar_pool)
    if args.details:
        write_tsv(args.output / "measurements.tsv", records)


if __name__ == "__main__":
    main()
