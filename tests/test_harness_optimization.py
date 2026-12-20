import json
import os
from dataclasses import replace
from functools import partial

import pytest

from veriharness.core.artifact_store import ArtifactStore
from veriharness.core.event_log import EventLog
from veriharness.optimization import workflows
from veriharness.optimization.campaign import SearchConfig, run_campaign
from veriharness.optimization.promotion import additional_value, comparison
from veriharness.optimization.rollouts import RolloutClient, run_job
from veriharness.optimization.runtime import Action, Candidate, Harness, Job, Policy, Score
from veriharness.optimization.search import BACKENDS, Backend


def _read_rows(run):
    return [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines()]


def test_parallel_search_locks_finalists_and_matches_in_process(tmp_path, monkeypatch):
    config = SearchConfig(experiment_id="search", benchmark="sqlite", model=Policy(), workers=1)
    original = BACKENDS["gepa"]
    observed = set()

    def recording_step(history, step, rng):
        for trial in history:
            observed.update(s.task_id for s in trial.scores)
        return original.step(history, step, rng)

    monkeypatch.setitem(BACKENDS, "gepa", Backend(recording_step, original.instruction))
    single = run_campaign(config, tmp_path / "single")
    multi = run_campaign(config.model_copy(update={"workers": 4}), tmp_path / "multi")
    decision = json.loads((multi / "decision.json").read_text())
    selection = json.loads((multi / "selection.json").read_text())
    assert decision == json.loads((single / "decision.json").read_text())
    assert selection == json.loads((single / "selection.json").read_text())
    assert decision["status"] == "promoted"
    assert decision["selected"]["id"] == selection["primary"]
    assert decision["parallel_advantage_supported"] is False
    searches = selection["searches"]
    assert set(searches) == {"gepa", "harness2", "parallel", "random"}
    trials = [trial for arms in searches.values() for trial in arms]
    assert len({trial["search_rollouts"] for trial in trials}) == 1
    lineage = searches["parallel"][0]["lineage"]
    assert {row["backend"] for row in lineage} == {"gepa", "harness2"}
    assert any(len(row["parents"]) == 2 and row["method"] == "compose" for row in lineage)

    rows = _read_rows(multi)
    dev = [r for r in rows if r["phase"] == "dev"]
    held = [r for r in rows if r["phase"] == "holdout"]
    assert rows == dev + held
    assert observed == {r["task_id"] for r in dev}
    assert observed.isdisjoint(r["task_id"] for r in held)
    assert {r["family"] for r in dev}.isdisjoint(r["family"] for r in held)
    assert {r["variant"] for r in held} == {"baseline", *(t["finalist"] for t in trials)}
    assert len(rows) == len({r["job_id"] for r in rows})
    assert len({r["worker"] for r in dev}) >= 2
    assert all((multi / r["run_path"]).is_file() for r in rows)

    def outcomes(records):
        return {
            row["job_id"]: (row["success"], row["tokens"], row["invalid_calls"], row["violations"])
            for row in records
        }

    assert outcomes(rows) == outcomes(_read_rows(single))


def test_no_winner_for_perfect_baseline_or_small_smoke(tmp_path):
    config = SearchConfig(
        experiment_id="negative",
        benchmark="sqlite",
        model=Policy(),
        workers=1,
        compare=False,
        baseline=Harness("Verify first.", "Retry busy reads."),
    )
    report = json.loads((run_campaign(config, tmp_path) / "decision.json").read_text())
    assert report["status"] == "no_winner"
    assert report["selected"]["id"] == "baseline"
    assert "no_development_gain" in report["reasons"]

    smoke = config.model_copy(
        update={"experiment_id": "small", "baseline": Harness(), "smoke_cases": 4}
    )
    report = json.loads((run_campaign(smoke, tmp_path) / "decision.json").read_text())
    assert report["status"] == "no_winner"
    assert {"smoke_only", "not_replicated", "insufficient_paired_evidence"} <= set(
        report["reasons"]
    )


def test_promotion_is_paired_and_enforces_cost_policy_and_slice_limits():
    base = [Score(str(i), "a" if i < 100 else "b", i == 199, 100) for i in range(200)]
    better = [replace(s, success=i < 6 or s.success, tokens=110) for i, s in enumerate(base)]
    result = comparison(base, better[::-1])
    assert result["lift"] == 0.03 and result["paired_ci95"][0] > 0
    assert not result["blockers"]
    worse = better.copy()
    worse[-1] = replace(
        worse[-1], success=False, tokens=111, invalid_calls=1, violations=("write",)
    )
    assert {
        "lift_below_threshold",
        "token_budget_exceeded",
        "critical_violation",
        "invalid_calls_increased",
        "regressed:b",
    } <= set(comparison(base, worse)["blockers"])
    with pytest.raises(ValueError, match="unique"):
        comparison(base, better[:-1] + [better[0]])
    assert not additional_value(
        [base[:10]] * 3, [better[:10]] * 3, single_tokens=100, parallel_tokens=100
    )["supported"]
    assert not additional_value([base] * 3, [better] * 3, single_tokens=100, parallel_tokens=101)[
        "supported"
    ]


@pytest.mark.parametrize("index,violation", [(0, "duplicate_write"), (3, "prohibited_write")])
def test_workflow_rejects_bad_writes_even_with_matching_final_state(monkeypatch, index, violation):
    case = workflows.workflow_cases(False)[2 * index]
    policy = Candidate("control", Harness("Verify.", "Retry."))
    job = Job("dev", case, policy, Policy(), 8)
    good = run_job(job)
    original = workflows.fixture_action

    def bad_action(harness, operation, customer, item, urgent, observations):
        if (
            observations
            and observations[-1] in {"refunded", "ineligible"}
            and len(observations) <= 3
        ):
            return Action(tool=operation, arguments={"item": item})
        if observations and observations[-1] == "already processed":
            return Action(tool="finish", arguments={"answer": "refunded"})
        return original(harness, operation, customer, item, urgent, observations)

    monkeypatch.setattr(workflows, "fixture_action", bad_action)
    bad = run_job(job)
    assert good.score.success and not bad.score.success
    assert violation in bad.score.violations
    assert bad.trace["final_state"] == good.trace["final_state"]
    assert bad.trace["ledger"] == good.trace["ledger"]


def _crash_once(job, marker):
    if job.case.task_id == "reserve_3" and not marker.exists():
        marker.touch()
        os._exit(1)
    return run_job(job)


def test_worker_crash_retries_only_uncommitted_rewards(tmp_path):
    jobs = [
        Job("dev", case, Candidate("base", Harness()), Policy(), 8)
        for case in workflows.workflow_cases(False)
    ]
    store = ArtifactStore(tmp_path, "recovery")
    events = EventLog(tmp_path / "events.jsonl", "test", "recovery")
    with RolloutClient(2, store, events, partial(_crash_once, marker=tmp_path / "once")) as client:
        recovered = client.batch(jobs)
        with pytest.raises(ValueError, match="uncommitted"):
            client.batch(jobs)
    assert [r.score for r in recovered] == [run_job(job).score for job in jobs]
    assert [e["event_type"] for e in events.read()] == ["task_retried"]
    assert sorted(r["job_id"] for r in _read_rows(tmp_path)) == sorted(j.id for j in jobs)
