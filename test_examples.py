"""Self-checks for the three LastFM query families."""

import csv
import json
import unittest
from itertools import combinations, product
from pathlib import Path

import numpy as np

from method.general_select import general_select
from method.parallel_exact import parallel_exact
from method.serial_exact import serial_exact


DATA = Path(__file__).resolve().parent / "datasets"
QUERIES = DATA / "queries"
TASKS = ("shortest-path", "reachability")


def posterior_entropy(states, weights, answers, pair):
    """Compute H(answer | the two observed edges) by summing world masses."""
    i, j = pair
    observations = 2 * states[:, i] + states[:, j]
    joint = np.zeros((4, 3))
    np.add.at(joint, (observations, answers), weights)
    rows, cols = np.nonzero(joint)
    mass = joint[rows, cols]
    return -np.sum(mass * np.log2(mass / joint.sum(axis=1)[rows]))


class LastFMExamples(unittest.TestCase):
    def test_chain(self):
        path_id = "nodes_010_path_01"
        with (QUERIES / "single_paths/paths.jsonl").open(encoding="utf-8") as file:
            row = next(r for r in map(json.loads, file) if r["path_id"] == path_id)
        eligible = sorted((p, i) for i, (_, _, p) in enumerate(row["edges"]) if 0 < p < 1)
        for budget in (0, 3, len(eligible) + 1):
            with self.subTest(budget=budget):
                result = serial_exact("lastfm", path_id, budget)
                self.assertEqual(result.selected, sorted(i for _, i in eligible[:budget]))

    def test_parallel_optimum(self):
        query_id = "pair_0039"
        with (QUERIES / "parallel_distinct_lengths/queries.jsonl").open(encoding="utf-8") as file:
            row = next(r for r in map(json.loads, file) if r["query_id"] == query_id)
        short, long = row["branch_edge_indices"]
        self.assertEqual((len(short), len(long)), (3, 8))
        p = np.array([edge[2] for edge in row["edges"]])
        states = np.array(list(product((0, 1), repeat=len(p))))
        weights = np.where(states, p, 1 - p).prod(axis=1)
        distance = np.select([states[:, short].all(1), states[:, long].all(1)], [1, 2], default=0)
        for task in TASKS:
            with self.subTest(task=task):
                answers = distance if task == "shortest-path" else (distance > 0).astype(int)
                costs = {
                    pair: posterior_entropy(states, weights, answers, pair)
                    for pair in combinations(range(len(p)), 2)
                }
                result = parallel_exact("lastfm", query_id, 2, task=task, reachability_mode="exact")
                self.assertAlmostEqual(costs[tuple(result.selected)], min(costs.values()), places=12)

    def test_full_graph(self):
        with (QUERIES / "general/queries.tsv").open(encoding="utf-8-sig", newline="") as file:
            queries = csv.DictReader(file, delimiter="\t")
            row = next(q for q in queries if (q["source"], q["target"]) == ("1382", "1379"))
        manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        edges = np.loadtxt(DATA / manifest["graphs"]["lastfm"]["path"])
        for task in TASKS:
            with self.subTest(task=task):
                options = dict(task=task, seed=42, samples=1000, representatives=20, k_s=4, k_c=4, k_p=4)
                ids = general_select(row["dataset"], "1382,1379", 2, **options).selected
                self.assertEqual(ids, general_select(row["dataset"], "1382,1379", 2, **options).selected)
                self.assertEqual(ids, sorted(set(ids)))
                self.assertLessEqual(len(ids), 2)
                self.assertTrue(all(0 <= i < len(edges) and 0 < edges[i, 2] < 1 for i in ids))
                endpoints = {tuple(edges[i, :2]) for i in ids}
                self.assertEqual(endpoints, {(1382, 357), (357, 1379)})


if __name__ == "__main__":
    unittest.main()
