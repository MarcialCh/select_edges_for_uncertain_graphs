"""Exact expected posterior entropy on the supplied path structures."""

import math

from util.util import binary_entropy


def posterior_entropy(probabilities, branches, selected, task):
    """Marginalize independent path observations, using one branch for a chain."""
    selected = set(selected)
    paths = []
    for path in sorted(branches, key=len):
        observed = math.prod(float(probabilities[i]) for i in path if i in selected)
        hidden = math.prod(float(probabilities[i]) for i in path if i not in selected)
        paths.append((observed, hidden))

    if task == "shortest-path":
        if len(set(map(len, branches))) != len(branches):
            raise ValueError("This distance evaluator requires distinct path lengths.")
        shorter_failed = 1.0
        terms = []
        for observed, hidden in paths:
            terms.append(shorter_failed * observed * binary_entropy(hidden))
            shorter_failed *= 1 - observed * hidden
        return math.fsum(terms)

    if task != "reachability":
        raise ValueError(f"Unknown task {task}")
    # Track the mass and conditional log failure of each observation pattern.
    outcomes = [(1.0, 0.0)]
    for observed, hidden in paths:
        new = []
        for mass, log_failure in outcomes:
            if observed < 1:
                new.append((mass * (1 - observed), log_failure))
            if observed and hidden < 1:
                new.append((mass * observed, log_failure + math.log1p(-hidden)))
        outcomes = new
    return math.fsum(mass * binary_entropy(-math.expm1(log_failure)) for mass, log_failure in outcomes)
