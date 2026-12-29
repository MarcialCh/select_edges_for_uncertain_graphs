"""Select edges on internally disjoint parallel paths for distance or reachability."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import groupby, product
import json
import math
from numbers import Integral, Real
from pathlib import Path
import random

import numpy as np

import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from util.util import (
    DATASET_DIR,
    TASKS,
    SelectionResult,
    binary_entropy,
    independent_paths,
    load_query_graph,
    measure_selection,
    parse_terminals,
    path_candidate_prefix,
    run_selection_cli,
    selection_parser,
    validate_budget,
)


PARALLEL_QUERY_FILE = DATASET_DIR / "queries/parallel_distinct_lengths/queries.jsonl"

REACHABILITY_MODES = ("auto", "exact", "sampled", "observations")
DEFAULT_EXACT_WORK_LIMIT = 512
DEFAULT_ALLOCATION_SAMPLES = 16
DEFAULT_OBSERVATION_SAMPLES = 256
DEFAULT_OBSERVATION_THRESHOLD = 1000


def _find_query(dataset, query):
    dataset = dataset.strip().casefold()
    if isinstance(query, str):
        query = query.strip()
    if not isinstance(query, str) or "," in query:
        query = parse_terminals(query)
    matches = []
    with PARALLEL_QUERY_FILE.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["dataset"].casefold() != dataset:
                continue
            terminals = row["source"], row["target"]
            if query == row["query_id"] or query == terminals:
                matches.append(row)
    if len(matches) != 1:
        raise ValueError(
            f"Expected one registered parallel query for {dataset!r}, {query!r}; "
            f"found {len(matches)}. See {PARALLEL_QUERY_FILE}."
        )
    return matches[0]


def _edge_lengths(lengths, size):
    """Retain exact sums and ties for integer and binary64 edge lengths."""
    if lengths is None:
        return (1,) * size
    if len(lengths) != size:
        raise ValueError("Provide one length for each edge.")
    result = []
    for value in lengths:
        if isinstance(value, bool) or not isinstance(value, Real) or value < 0:
            raise ValueError("Edge lengths must be finite nonnegative numbers.")
        if isinstance(value, Integral):
            result.append(int(value))
        elif isinstance(value, Fraction):
            result.append(value)
        elif math.isfinite(value):
            result.append(Fraction.from_float(float(value)))
        else:
            raise ValueError("Edge lengths must be finite nonnegative numbers.")
    return tuple(result)


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _exp(value):
    result = math.exp(value)
    if result == 0 and math.isfinite(value):
        raise ArithmeticError("Positive analytic mass underflowed binary64; higher precision is required.")
    return result


def _log_failure(log_success):
    """log(1-p) given log(p), retaining small failure/success probabilities."""
    if log_success == 0:
        return -math.inf
    if log_success == -math.inf:
        return 0.0
    if log_success < -math.log(2):
        return math.log1p(-_exp(log_success))
    return math.log(-math.expm1(log_success))


def _entropy_log(log_probability):
    if log_probability in (0.0, -math.inf):
        return 0.0
    small = _exp(log_probability) if log_probability < -math.log(2) else -math.expm1(log_probability)
    return binary_entropy(small)


def _weighted_entropy(log_mass, log_probability):
    return _scale_entropy(log_mass, _entropy_log(log_probability))


def _scale_entropy(log_mass, entropy):
    if log_mass == -math.inf:
        return 0.0
    if entropy == 0:
        return 0.0
    result = _exp(log_mass) * entropy
    if result == 0:
        raise ArithmeticError("Positive entropy underflowed binary64; higher precision is required.")
    return result


@dataclass(frozen=True)
class _Path:
    edges: tuple
    ordered: tuple
    # Each option stores (log a_i(b), log r_i(b)). Independent prefix/suffix
    # products avoid dividing by a potentially underflowed q_i.
    options: tuple
    log_q: float
    distance: int | Fraction


@dataclass
class _Work:
    max_allocations: int | None = None
    max_observations: int | None = None
    allocations: int = 0
    observations: int = 0
    transitions: int = 0
    sampled_allocations: int = 0
    sampled_draws: int = 0
    max_partial: int = 0
    bounded_search: bool = False

    def allocation(self):
        self.allocations += 1
        if self.max_allocations is not None and self.allocations > self.max_allocations:
            raise ValueError(
                "max_allocations exceeded during exact allocation enumeration; no heuristic result returned."
            )

    def observation_states(self, count):
        if self.max_observations is not None and count > self.max_observations:
            raise ValueError(
                "max_observations exceeded for one exact entropy evaluation; no heuristic result returned."
            )
        self.observations += count


def _work(max_allocations=None, max_observations=None):
    for value, name in ((max_allocations, "max_allocations"), (max_observations, "max_observations")):
        if value is not None:
            _integer(value, name, 1)
    return _Work(max_allocations, max_observations)


def _paths(graph, query, structure="auto"):
    if query not in ("distance", "reachability"):
        raise ValueError("query must be 'distance' or 'reachability'.")
    if structure not in ("auto", "serial", "parallel"):
        raise ValueError("structure must be 'auto', 'serial', or 'parallel'.")

    topology = (
        replace(graph, max_hops=None) if query == "distance" and graph.max_hops is not None else graph
    )
    paths = independent_paths(topology)
    if paths is None:
        raise ValueError(
            "Graph is not a supported serial/parallel chain structure: overlapping, branching, or cross edges."
        )
    paths = tuple(sorted(paths, key=lambda path: (len(path), path)))
    if structure == "serial" and len(paths) > 1:
        raise ValueError("A serial structure must have at most one relevant s-t path.")
    return paths


def _prepare(graph, paths, budget, *, path_lengths=None, eligible=None):
    eligible = set(graph.eligible) if eligible is None else eligible
    path_lengths = [len(path) for path in paths] if path_lengths is None else path_lengths
    result = []
    for path, distance in zip(paths, path_lengths):
        ordered, remaining_heap = path_candidate_prefix(graph, path, eligible, budget)
        prefix = [0.0]
        for edge in ordered:
            prefix.append(prefix[-1] + math.log(graph.edges[edge].p))
        suffix = [0.0] * (len(ordered) + 1)
        suffix[-1] = math.fsum(
            [math.log(p) for p, _ in remaining_heap]
            + [math.log(graph.edges[e].p) for e in path if e not in eligible]
        )
        for index in range(len(ordered) - 1, -1, -1):
            suffix[index] = math.log(graph.edges[ordered[index]].p) + suffix[index + 1]
        result.append(_Path(path, ordered, tuple(zip(prefix, suffix)), suffix[0], distance))
    return tuple(result)


def _or_components(options):
    """Factor fully observed and untouched paths out of the random observations."""
    log_beta = 0.0
    log_gamma = 0.0
    partial = []
    for index, (log_a, log_r) in enumerate(options):
        if log_r == 0:
            log_beta += _log_failure(log_a)
        elif log_a == 0:
            log_gamma += _log_failure(log_r)
        else:
            partial.append((index, log_a, _log_failure(log_a), _log_failure(log_r)))
    return log_beta, log_gamma, partial


def _or_entropy(options, work):
    """Equation (25), also for one equal-distance class."""
    log_beta, log_gamma, partial = _or_components(options)
    if log_beta == -math.inf:
        return 0.0
    work.max_partial = max(work.max_partial, len(partial))
    work.observation_states(1 << len(partial))

    def terms():
        for observed in product((0, 1), repeat=len(partial)):
            log_mass = log_beta
            log_failure = log_gamma
            for present, (_, log_a, log_absent, log_r_failure) in zip(observed, partial):
                log_mass += log_a if present else log_absent
                if present:
                    log_failure += log_r_failure

            yield _weighted_entropy(log_mass, log_failure)

    return math.fsum(terms())


def _allocations(capacities, total):
    """Generate only feasible exact-total allocations, using O(m) stack space."""
    size = len(capacities)
    suffix = [0] * (size + 1)
    for i in range(size - 1, -1, -1):
        suffix[i] = suffix[i + 1] + capacities[i]
    if total > suffix[0]:
        return
    allocation = [0] * size

    stack = (
        [(0, total, iter(range(max(0, total - suffix[1]), min(total, capacities[0]) + 1)))] if size else []
    )
    if not size:
        if total == 0:
            yield ()
        return
    while stack:
        index, remaining, choices = stack[-1]
        count = next(choices, None)
        if count is None:
            stack.pop()
            continue
        allocation[index] = count
        if index == size - 1:
            yield tuple(allocation)
        else:
            rest = remaining - count
            lower = max(0, rest - suffix[index + 2])
            upper = min(rest, capacities[index + 1])
            stack.append((index + 1, rest, iter(range(lower, upper + 1))))


def _best_or(paths, total, work, *, approximate=None):
    best_entropy, best = math.inf, None
    for allocation in _allocations([len(path.ordered) for path in paths], total):
        work.allocation()
        options = [path.options[count] for path, count in zip(paths, allocation)]
        if approximate is not None:
            threshold, score = approximate
            partial = sum(log_a < 0 and log_r < 0 for log_a, log_r in options)
            if (1 << partial) > threshold:
                entropy = score(allocation)
            else:
                entropy = _or_entropy(options, work)
        else:
            entropy = _or_entropy(options, work)
        if entropy < best_entropy:
            best_entropy, best = entropy, allocation
    return best_entropy, best


def _extend_counts(previous, capacity, *, weight=1, first=1, last=1, limit=None):
    """Convolve bounded counts, with constant interior weight and two endpoints."""
    if capacity == 0:
        return previous
    updated = []
    window = 0
    for used, count in enumerate(previous):
        window += count
        if used > capacity:
            window -= previous[used - capacity - 1]
        value = weight * window + (first - weight) * count
        if used >= capacity:
            value += (last - weight) * previous[used - capacity]
        updated.append(value if limit is None else min(limit, value))
    return updated


def _reachability_exact_fits(paths, capacities, target, inverted, limit):
    """Count compressed observation states over feasible allocations, up to the limit."""
    counts = [1] + [0] * target
    for path, capacity in zip(paths, capacities):
        first, last = 1, (1 if path.options[-1][1] == 0 else 2)
        if inverted:
            first, last = last, first
        counts = _extend_counts(counts, capacity, weight=2, first=first, last=last, limit=limit + 1)
    return counts[target] <= limit


def _allocation_suffix_counts(capacities, target):
    """Store the number of completions for each suffix and remaining budget."""
    rows = [[1] + [0] * target]
    for capacity in reversed(capacities):
        rows.append(_extend_counts(rows[-1], capacity))
    return rows[::-1]


def _allocation_at_rank(capacities, total, suffix, rank):
    allocation = []
    for index, capacity in enumerate(capacities):
        completions = suffix[index + 1]
        for count in range(min(total, capacity) + 1):
            ways = completions[total - count]
            if rank < ways:
                allocation.append(count)
                total -= count
                break
            rank -= ways
    return tuple(allocation)


def _sample_ranks(population, count, rng):
    """Draw distinct uniform ranks, including populations larger than sys.maxsize."""
    seen = set()
    for upper in range(population - count, population):
        rank = rng.randrange(upper + 1)
        if rank in seen:
            rank = upper
        seen.add(rank)
        yield rank


def _variance_allocation(paths, target, inverted):
    """Minimize expected posterior Bernoulli variance for a starting allocation.

    The prior failure probability is fixed. Minimizing posterior variance is
    equivalent to maximizing the second moment of posterior failure. This
    moment factors over paths, so its log is an additive budget objective.
    """
    scores = np.full(target + 1, -np.inf)
    scores[0] = 0.0
    choices = []
    for path in paths:
        next_scores = np.full_like(scores, -np.inf)
        chosen = np.zeros(target + 1, dtype=np.intp)
        log_prior_failure = _log_failure(path.log_q)
        options = reversed(path.options) if inverted else iter(path.options)
        for count, (log_a, log_r) in zip(range(target + 1), options):
            # E[F_i**2] = (1 - q_i)**2 + q_i*r_i*(1 - a_i).
            log_ratio = path.log_q + log_r + _log_failure(log_a) - 2 * log_prior_failure
            gain = np.logaddexp(0.0, log_ratio)
            candidates = scores[: target + 1 - count] + gain
            destinations = next_scores[count:]
            better = candidates > destinations
            destinations[better] = candidates[better]
            chosen[count:] = np.where(better, count, chosen[count:])
        scores = next_scores
        choices.append(chosen)
    allocation = []
    for chosen in reversed(choices):
        count = int(chosen[target])
        allocation.append(count)
        target -= count
    return tuple(reversed(allocation))


def _entropy_from_log_failure(log_failure):
    small = np.where(log_failure < -math.log(2), np.exp(log_failure), -np.expm1(log_failure))
    log_small = np.zeros_like(small)
    np.log(small, out=log_small, where=small > 0)
    return (-small * log_small - (1 - small) * np.log1p(-small)) / math.log(2)


def _sampled_or_scorer(paths, samples, seed, work, *, force_mc=False):
    """Marginalize fixed factors and share random draws across allocations."""
    log_uniforms = None

    def score(allocation):
        nonlocal log_uniforms
        options = [path.options[count] for path, count in zip(paths, allocation)]
        log_beta, log_gamma, partial = _or_components(options)
        if log_beta == -math.inf:
            return 0.0
        work.max_partial = max(work.max_partial, len(partial))
        if not force_mc:
            work.allocation()
        if not partial:
            work.observation_states(1)
            return _weighted_entropy(log_beta, log_gamma)
        if not force_mc and (1 << len(partial)) <= samples:
            work.observation_states(1 << len(partial))
            failure = np.array([log_gamma])
            log_mass = np.array([log_beta])
            for _, log_a, log_absent, log_r_failure in partial:
                failure = np.concatenate((failure, failure + log_r_failure))
                log_mass = np.concatenate((log_mass + log_absent, log_mass + log_a))
            return float(np.dot(np.exp(log_mass), _entropy_from_log_failure(failure)))
        work.sampled_allocations += 1
        work.sampled_draws += samples
        if log_uniforms is None:
            # 1-U is in (0, 1], including when the generator returns zero.
            log_uniforms = np.random.default_rng(seed).random((len(paths), samples))
            np.negative(log_uniforms, out=log_uniforms)
            np.log1p(log_uniforms, out=log_uniforms)
        failure = np.full(samples, log_gamma)
        for index, log_a, _, log_r_failure in partial:
            failure[log_uniforms[index] < log_a] += log_r_failure
        return _scale_entropy(log_beta, float(_entropy_from_log_failure(failure).mean()))

    return score


def _best_or_sampled(
    paths, capacities, total, target, inverted, allocation_samples, observation_samples, seed, work
):
    suffix = _allocation_suffix_counts(capacities, target)
    population = suffix[0][target]
    score = _sampled_or_scorer(paths, observation_samples, seed, work)
    if population <= allocation_samples:
        return min(_allocations(capacities, total), key=score)

    work.bounded_search = True
    rng = random.Random(seed)
    start = _variance_allocation(paths, target, inverted)
    best, best_key = None, (math.inf, ())
    seen = set()

    def consider(candidate):
        nonlocal best, best_key
        if candidate in seen:
            return
        seen.add(candidate)
        allocation = (
            tuple(cap - count for cap, count in zip(capacities, candidate)) if inverted else candidate
        )
        key = score(allocation), allocation
        if key < best_key:
            best, best_key = candidate, key

    consider(start)
    global_samples = allocation_samples // 2
    for rank in _sample_ranks(population, global_samples, rng):
        consider(_allocation_at_rank(capacities, target, suffix, rank))
    for _ in range(allocation_samples - global_samples - 1):
        donors = [i for i, count in enumerate(best) if count > 0]
        donor = rng.choice(donors)
        receivers = [
            i for i, (cap, count) in enumerate(zip(capacities, best)) if i != donor and count < cap
        ]
        if receivers:
            receiver = rng.choice(receivers)
            max_transfer = min(best[donor], capacities[receiver] - best[receiver])
            transfer = rng.randint(1, max_transfer)
            candidate = list(best)
            candidate[donor] -= transfer
            candidate[receiver] += transfer
            consider(tuple(candidate))
    return best_key[1]


def _reachability_allocation(
    paths, budget, mode, allocation_samples, observation_samples, seed, work, threshold
):
    capacities = tuple(len(path.ordered) for path in paths)
    remaining = sum(capacities) - budget
    if remaining == 0:
        return capacities
    if sum(capacity > 0 for capacity in capacities) == 1:
        return tuple(min(budget, capacity) for capacity in capacities)
    if mode == "observations":
        score = _sampled_or_scorer(paths, observation_samples, seed, work, force_mc=True)
        return _best_or(paths, budget, work, approximate=(threshold, score))[1]
    inverted = remaining < budget
    target = min(budget, remaining)
    if mode == "exact" or (
        mode == "auto"
        and _reachability_exact_fits(paths, capacities, target, inverted, DEFAULT_EXACT_WORK_LIMIT)
    ):
        return _best_or(paths, budget, work)[1]
    return _best_or_sampled(
        paths, capacities, budget, target, inverted, allocation_samples, observation_samples, seed, work
    )


def _distance_groups(paths):
    return tuple(tuple(group) for _, group in groupby(range(len(paths)), key=lambda i: paths[i].distance))


def _distance_selection(paths, budget, work):
    groups = _distance_groups(paths)
    curves = []
    log_weight = 0.0
    for group in groups:
        members = [paths[i] for i in group]
        capacity = min(budget, sum(len(path.ordered) for path in members))
        if log_weight == -math.inf:
            curves.append([(0.0, (0,) * len(group))])
            continue
        if any(path.log_q == 0 for path in members):
            # A certain path makes this entire OR class constant, including
            # when other paths of the same length still have uncertain edges.
            curves.append([(0.0, (0,) * len(group))])
            log_weight = -math.inf
            continue
        curve = []
        for count in range(capacity + 1):
            if len(group) == 1:
                log_a, log_r = members[0].options[count]
                entropy, allocation = _weighted_entropy(log_weight + log_a, log_r), (count,)
            else:
                entropy, allocation = _best_or(members, count, work)
                entropy = _scale_entropy(log_weight, entropy)
            curve.append((entropy, allocation))
        curves.append(curve)
        log_weight += math.fsum(_log_failure(path.log_q) for path in members)

    previous = [0.0] + [math.inf] * budget
    backtrack = []
    for curve in curves:
        current = [math.inf] * (budget + 1)
        choices = [-1] * (budget + 1)
        for used in range(budget + 1):
            for count in range(min(used, len(curve) - 1) + 1):
                if not math.isfinite(previous[used - count]):
                    continue
                work.transitions += 1
                value = previous[used - count] + curve[count][0]
                if value < current[used]:
                    current[used], choices[used] = value, count
        previous = current
        backtrack.append(choices)
    used = min(range(budget + 1), key=lambda b: (previous[b], b))
    entropy = previous[used]
    allocation = [0] * len(paths)
    for index in range(len(groups) - 1, -1, -1):
        count = backtrack[index][used]
        for path_index, quantity in zip(groups[index], curves[index][count][1]):
            allocation[path_index] = quantity
        used -= count
    return entropy, tuple(allocation)


def _select(
    graph,
    paths,
    lengths,
    eligible,
    budget,
    task,
    reachability_mode,
    allocation_samples,
    observation_samples,
    seed,
    work,
    threshold,
):
    if budget == 0 or not paths or graph.s == graph.t:
        return []

    ordered = sorted((sum(lengths[i] for i in path), path) for path in paths)
    prepared = _prepare(
        graph,
        [path for _, path in ordered],
        budget,
        path_lengths=[distance for distance, _ in ordered],
        eligible=eligible,
    )
    if task == "reachability":
        if any(path.log_q == 0 for path in prepared):
            return []
        allocation = _reachability_allocation(
            prepared,
            budget,
            reachability_mode,
            allocation_samples,
            observation_samples,
            seed,
            work,
            threshold,
        )
    else:
        _, allocation = _distance_selection(prepared, budget, work)
    return [edge for path, count in zip(prepared, allocation) for edge in path.ordered[:count]]


def parallel_exact_on_graph(
    graph,
    budget: int,
    *,
    task: str = "shortest-path",
    lengths=None,
    reachability_mode: str = "auto",
    allocation_samples: int = DEFAULT_ALLOCATION_SAMPLES,
    observation_samples: int = DEFAULT_OBSERVATION_SAMPLES,
    observation_threshold: int = DEFAULT_OBSERVATION_THRESHOLD,
    diagnostics=None,
    seed: int = 0,
) -> SelectionResult:
    """Return local edge IDs. Use reachability_mode="exact" for exhaustive enumeration."""
    validate_budget(budget)
    if task not in TASKS:
        raise ValueError("Task must be shortest-path, distance, or reachability.")
    if reachability_mode not in REACHABILITY_MODES:
        raise ValueError(f"reachability_mode must be one of {REACHABILITY_MODES}.")
    allocation_samples = _integer(allocation_samples, "allocation_samples", 1)
    observation_samples = _integer(observation_samples, "observation_samples", 1)
    threshold = _integer(observation_threshold, "observation_threshold", 1)
    seed = _integer(seed, "seed")
    lengths = _edge_lengths(lengths, graph.m)
    query_type = "reachability" if task == "reachability" else "distance"
    paths = _paths(graph, query_type, "parallel")
    eligible = set(graph.eligible)
    effective_budget = min(budget, sum(edge in eligible for path in paths for edge in path))
    work = _work()
    result = measure_selection(
        lambda: _select(
            graph,
            paths,
            lengths,
            eligible,
            effective_budget,
            task,
            reachability_mode,
            allocation_samples,
            observation_samples,
            seed,
            work,
            threshold,
        )
    )
    if diagnostics is not None:
        diagnostics.update(
            effective_budget=effective_budget,
            allocations_scored=work.allocations,
            exact_states=work.observations,
            max_partial=work.max_partial,
            sampled_allocations=work.sampled_allocations,
            observation_draws=work.sampled_draws,
            observation_triggered=bool(work.sampled_allocations),
            allocation_search_limited=work.bounded_search,
            observation_trigger_rate=(
                work.sampled_allocations / work.allocations if work.allocations else None
            ),
            selected_exactly=not (work.sampled_allocations or work.bounded_search),
            dp_transitions=work.transitions,
        )
    return result


def parallel_exact(
    dataset: str | Path,
    query: str | tuple[int, int] | None,
    budget: int,
    *,
    task: str = "shortest-path",
    reachability_mode: str = "auto",
    allocation_samples: int = DEFAULT_ALLOCATION_SAMPLES,
    observation_samples: int = DEFAULT_OBSERVATION_SAMPLES,
    observation_threshold: int = DEFAULT_OBSERVATION_THRESHOLD,
    seed: int = 0,
) -> SelectionResult:
    """Select by dataset/query ID, original endpoint pair, or a graph JSON path."""
    validate_budget(budget)
    path = Path(dataset)
    if isinstance(dataset, Path) or path.suffix.casefold() == ".json":
        graph, lengths = load_query_graph(path, query)
    else:
        row = _find_query(dataset, query)
        graph, _ = load_query_graph(PARALLEL_QUERY_FILE.parent / row["graph_file"])
        lengths = None
    return parallel_exact_on_graph(
        graph,
        budget,
        task=task,
        lengths=lengths,
        reachability_mode=reachability_mode,
        allocation_samples=allocation_samples,
        observation_samples=observation_samples,
        observation_threshold=observation_threshold,
        seed=seed,
    )


def main() -> None:
    parser = selection_parser(__doc__.splitlines()[0], dataset_help="Dataset ID or graph JSON path")
    parser.add_argument(
        "--task",
        "--query-type",
        choices=TASKS,
        default="shortest-path",
        help="Query answer whose posterior entropy is minimized",
    )
    parser.add_argument(
        "--reachability-mode",
        choices=REACHABILITY_MODES,
        default="auto",
        help="Use automatic, exhaustive, or bounded sampled reachability selection",
    )
    parser.add_argument(
        "--observation-threshold",
        type=int,
        default=DEFAULT_OBSERVATION_THRESHOLD,
        help="In observations mode, sample iff 2**u exceeds this per-allocation threshold",
    )
    parser.add_argument(
        "--allocation-samples",
        type=int,
        default=DEFAULT_ALLOCATION_SAMPLES,
        help="Maximum reachability allocations to score in sampled mode",
    )
    parser.add_argument(
        "--observation-samples",
        type=int,
        default=DEFAULT_OBSERVATION_SAMPLES,
        help="Maximum reachability observation draws per sampled allocation",
    )
    parser.add_argument("--seed", type=int, default=0, help="Reachability sampling seed")
    run_selection_cli(parser, parallel_exact)


if __name__ == "__main__":
    main()
