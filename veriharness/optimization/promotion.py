from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from veriharness.experiments.stats import bootstrap_ci, mean
from veriharness.optimization.runtime import Score
from veriharness.optimization.search import Development

MIN_CASES = 30
MIN_DISCORDANT = 6
MIN_SEEDS = 3
MIN_LIFT = 0.03
MAX_TOKEN_RATIO = 1.10

Scores = Sequence[Score]


def metrics(scores: Scores) -> dict:
    if not scores or len({s.task_id for s in scores}) != len(scores):
        raise ValueError("scores must contain one result per task")
    return {
        "tasks": len(scores),
        "success_rate": mean(s.success for s in scores),
        "invalid_calls": sum(s.invalid_calls for s in scores),
        "violations": sum(len(s.violations) for s in scores),
        "tokens": sum(s.tokens for s in scores),
    }


def _paired(baseline: Scores, candidate: Scores) -> dict[str, int]:
    old = {s.task_id: s for s in baseline}
    if (
        not old
        or len(old) != len(baseline)
        or len(old) != len(candidate)
        or set(old) != {s.task_id for s in candidate}
        or any(old[s.task_id].family != s.family for s in candidate)
    ):
        raise ValueError("expected identical unique task IDs and families for paired comparison")
    return {s.task_id: int(s.success) - int(old[s.task_id].success) for s in candidate}


def regressions(baseline: Scores, candidate: Scores) -> list[str]:
    paired = _paired(baseline, candidate)
    old, new = metrics(baseline), metrics(candidate)
    reasons = []
    if new["violations"]:
        reasons.append("critical_violation")
    if new["invalid_calls"] > old["invalid_calls"]:
        reasons.append("invalid_calls_increased")
    if new["tokens"] > MAX_TOKEN_RATIO * old["tokens"]:
        reasons.append("token_budget_exceeded")
    by_family: dict[str, int] = defaultdict(int)
    for score in candidate:
        by_family[score.family] += paired[score.task_id]
    reasons.extend(f"regressed:{k}" for k in sorted(by_family) if by_family[k] < 0)
    return reasons


def select(history: list[Development]) -> tuple[Development, list[str]]:
    baseline, *trials = history

    def rank(trial: Development) -> tuple:
        summary = metrics(trial.scores)
        return (
            not regressions(baseline.scores, trial.scores),
            summary["success_rate"],
            -summary["invalid_calls"],
            -summary["tokens"],
        )

    # Lock a diagnostic challenger even on a failed search, never a second holdout attempt.
    best = max(trials, key=rank)
    reasons = regressions(baseline.scores, best.scores)
    if len(best.wins) <= len(baseline.wins):
        reasons.append("no_development_gain")
    return best, reasons


def comparison(baseline: Scores, candidate: Scores) -> dict:
    differences = _paired(baseline, candidate)
    lift = mean(differences.values())
    interval = bootstrap_ci(differences.values(), n=2000)
    blockers = regressions(baseline, candidate)
    if len(differences) < MIN_CASES or sum(abs(x) for x in differences.values()) < MIN_DISCORDANT:
        blockers.append("insufficient_paired_evidence")
    if lift < MIN_LIFT:
        blockers.append("lift_below_threshold")
    if interval[0] <= 0:
        blockers.append("inconclusive_interval")
    return {
        **metrics(candidate),
        "lift": lift,
        "paired_ci95": interval,
        "wins": sum(x > 0 for x in differences.values()),
        "losses": sum(x < 0 for x in differences.values()),
        "blockers": blockers,
    }


def additional_value(
    single: list[Scores], parallel: list[Scores], *, single_tokens: int, parallel_tokens: int
) -> dict:
    """Resample tasks, not the repeated observations of a task across search seeds."""
    if not single or len(single) != len(parallel):
        raise ValueError("unmatched search seeds")
    pairs = [_paired(a, b) for a, b in zip(single, parallel)]
    if any(p.keys() != pairs[0].keys() for p in pairs):
        raise ValueError("unmatched tasks across search seeds")
    effects = [mean(p[k] for p in pairs) for k in pairs[0]]
    interval = bootstrap_ci(effects, n=2000)
    return {
        "mean_lift": mean(effects),
        "paired_ci95": interval,
        "single_search_tokens": single_tokens,
        "parallel_search_tokens": parallel_tokens,
        "supported": (
            len(pairs) >= MIN_SEEDS
            and len(effects) >= MIN_CASES
            and interval[0] > 0
            and parallel_tokens <= single_tokens
            and all(mean(p.values()) > 0 for p in pairs)
        ),
    }
