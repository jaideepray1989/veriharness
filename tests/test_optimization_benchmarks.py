import json

import pytest

from veriharness.optimization import bfcl, retail
from veriharness.optimization.campaign import SearchConfig, _check_benchmarks
from veriharness.optimization.rollouts import run_job
from veriharness.optimization.runtime import Candidate, Harness, Job, Policy

LOCAL = Policy(
    client="local", model_name="replay", endpoint="http://127.0.0.1:8080/v1/chat/completions"
)


def test_external_benchmarks_never_fall_back_to_scripted_success():
    with pytest.raises(ValueError, match="external benchmarks"):
        SearchConfig(experiment_id="bfcl", benchmark="bfcl", model=Policy())
    with pytest.raises(ValueError, match="loopback"):
        Policy(
            client="local", model_name="remote", endpoint="https://example.org/v1/chat/completions"
        )


def test_bfcl_matches_official_checker_on_references_and_missing_calls():
    pytest.importorskip("bfcl_eval")
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker

    _check_benchmarks(SearchConfig(experiment_id="pin", benchmark="bfcl", model=LOCAL))
    dev, held = bfcl.bfcl_cases(False), bfcl.bfcl_cases(True)
    assert {c.family for c in dev}.isdisjoint(c.family for c in held)
    assert len({c.task_id for c in dev + held}) == 200
    for case in dev + held:
        entry = bfcl.entries()[case.task_id]
        truth = bfcl.reference_turns(case.task_id)
        simulator = bfcl.Simulator(entry)
        for tag, calls in (("ref", truth), ("missing", [[]] + truth[1:])):
            official = multi_turn_checker(
                [[turn] for turn in calls], truth, entry, "multi_turn_base", tag
            )
            actions = [[simulator.reference(expr) for expr in turn] for turn in calls]
            passed, _ = bfcl.check_turns(entry, actions)
            assert passed == official["valid"] == (tag == "ref"), case.task_id


def test_bfcl_run_uses_only_the_visible_turn_and_isolates_state(monkeypatch):
    pytest.importorskip("bfcl_eval")
    case = bfcl.bfcl_cases(False)[0]
    row = bfcl.entries()[case.task_id]
    env = bfcl.Simulator(row)
    turns = bfcl.reference_turns(case.task_id)
    job = Job("dev", case, Candidate("base", Harness()), LOCAL, 10)
    for _ in range(2):
        replies = iter(
            reply
            for turn in turns
            for reply in [
                *(env.reference(expr).model_dump_json() for expr in turn),
                json.dumps({"tool": "finish", "arguments": {"answer": "done"}}),
            ]
        )

        def local_sample(policy, messages, *, response_format):
            if len(messages) == 2:
                prompt = json.dumps(messages)
                assert row["question"][1][0]["content"] not in prompt
                assert "ground_truth" not in prompt
                assert turns[0][0] not in prompt
                assert '"const": "cp"' not in json.dumps(response_format)
            return next(replies), 20

        monkeypatch.setattr("veriharness.optimization.runtime.sample", local_sample)
        result = run_job(job)
        assert result.score.success and result.score.invalid_calls == 0
        assert result.score.tokens == 20 * sum(len(turn) + 1 for turn in turns)


def test_retail_reference_traces_use_official_db_and_communication_checks(monkeypatch):
    pytest.importorskip("tau2")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    from tau2.data_model.message import AssistantMessage, ToolCall
    from tau2.data_model.simulation import SimulationRun
    from tau2.domains.retail.environment import get_environment

    _check_benchmarks(
        SearchConfig(experiment_id="pin", benchmark="sqlite", model=LOCAL, retail=True)
    )
    assert len(retail.retail_cases()) == 114
    for task in retail.tasks().values():
        env = get_environment()
        messages = []
        criteria = task.evaluation_criteria
        for action in criteria.actions or []:
            call = ToolCall(id=str(len(messages)), name=action.name, arguments=action.arguments)
            messages.extend(
                [AssistantMessage(role="assistant", tool_calls=[call]), env.get_response(call)]
            )
        messages.append(
            AssistantMessage(
                role="assistant", content=" ".join(criteria.communicate_info or ["done"])
            )
        )
        simulation = SimulationRun(
            id="reference",
            task_id=task.id,
            start_time="start",
            end_time="end",
            duration=0,
            termination_reason="user_stop",
            messages=messages,
        )
        assert retail.score_retail(simulation, task), task.id
        if task.id == "0":
            assert not retail.score_retail(simulation.model_copy(update={"messages": []}), task)
        if task.id == "2":
            assert not retail.score_retail(
                simulation.model_copy(update={"messages": messages[:-1]}), task
            )
