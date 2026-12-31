"""Budget-feasible baseline implementations for extracted graph benchmarks."""
import random
from pathlib import Path

import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from util.util import measure_selection, validate_budget


def rand_on_candidates(eligible, budget, *, seed):
    """Uniform sampling without replacement, including RNG setup in timing."""
    validate_budget(budget)

    def select():
        ids = list(map(int, eligible))
        return random.Random(seed).sample(ids, min(len(ids), budget))

    return measure_selection(select)


def prob_on_candidates(probabilities, eligible, budget):
    """Select probabilities closest to 0.5 with stable edge-ID ties."""
    validate_budget(budget)

    def select():
        return sorted(map(int, eligible), key=lambda e: (abs(probabilities[e] - 0.5), e))[:budget]

    return measure_selection(select)
