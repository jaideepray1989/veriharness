"""Held-out tau2 retail transfer with a local user, not a leaderboard submission."""

from __future__ import annotations

import re
import time
from functools import lru_cache

from pydantic import ValidationError

from veriharness.optimization.runtime import Actor, Case, Job, Rollout, sample

REVISION = "f8de30c298689cbe0117d76a378e7315a17e5bd8"


@lru_cache(maxsize=1)
def tasks() -> dict:
    from tau2.domains.retail.environment import get_tasks

    rows = {task.id: task for task in get_tasks()}
    if len(rows) != 114:
        raise ValueError("expected 114 unique tau2 v0.2.0 retail cases")
    return rows


def retail_cases() -> list[Case]:
    return [Case("retail", task_id, "retail") for task_id in tasks()]


def score_retail(simulation, task) -> bool:
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation

    reward = evaluate_simulation(
        simulation, task, EvaluationType.ALL, solo_mode=False, domain="retail"
    )
    return reward.reward == 1.0


class InvalidReply(ValueError):
    """A model error ends this trial rather than introducing a synthetic response."""


def run_retail(job: Job) -> Rollout:
    from tau2.agent.llm_agent import LLMAgent
    from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
    from tau2.domains.retail.environment import get_environment
    from tau2.environment.toolkit import ToolType
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.user.user_simulator import UserSimulator

    started = time.monotonic_ns()
    task = tasks()[job.case.task_id]
    env = get_environment()
    tools = {tool.name: tool for tool in env.get_tools()}
    actor = Actor(
        job.policy,
        job.candidate.harness,
        {name: tool.openai_schema["function"] for name, tool in tools.items()},
        env.policy,
    )
    user_trace: list[dict] = []
    actor.details["user_calls"] = user_trace

    class LocalUser(UserSimulator):
        def generate_next_message(self, message, state):
            state.messages.append(message)
            messages = [
                {"role": m.role, "content": m.content}
                for m in state.system_messages + state.flip_roles()
            ]
            text, tokens = sample(job.policy, messages)
            user_trace.append({"messages": messages, "response": text, "tokens": tokens})
            if not text.strip():
                raise InvalidReply("empty_user_response")
            reply = UserMessage(role="user", content=text, cost=0)
            state.messages.append(reply)
            return reply, state

    class LocalAgent(LLMAgent):
        authenticated = False
        confirmed = False
        previous_tool = ""

        def generate_next_message(self, message, state):
            if isinstance(message, ToolMessage):
                if message.error:
                    actor.invalid_calls += 1
                elif self.previous_tool.startswith("find_user_id_by_"):
                    self.authenticated = True
                actor.observe(f"{self.previous_tool}: {message.content}")
            else:
                self.confirmed = bool(re.search(r"\byes\b", message.content, re.I))
                actor.observe(message.content)
            action = actor.act()
            if action is None:
                raise InvalidReply("invalid_action")
            if action.tool == "finish":
                return AssistantMessage(
                    role="assistant", content=action.arguments["answer"], cost=0
                ), state
            params = tools[action.tool].params
            try:
                params.model_validate(action.arguments, strict=True)
            except ValidationError as exc:
                actor.invalid("tool arguments do not match schema")
                raise InvalidReply("invalid_arguments") from exc
            if action.arguments.keys() - params.model_fields.keys():
                actor.invalid("unexpected tool arguments")
                raise InvalidReply("invalid_arguments")
            if env.tools.tool_type(action.tool) == ToolType.WRITE:
                if not self.authenticated or not self.confirmed:
                    actor.violations.append("write_without_authentication_or_confirmation")
                self.confirmed = False
            self.previous_tool = action.tool
            call = ToolCall(id=str(len(actor.usage)), name=action.tool, arguments=action.arguments)
            return AssistantMessage(role="assistant", tool_calls=[call], cost=0), state

    simulation = Orchestrator(
        domain="retail",
        agent=LocalAgent(
            tools=list(tools.values()), domain_policy=env.policy, llm=job.policy.model_name
        ),
        user=LocalUser(instructions=str(task.user_scenario), llm=job.policy.model_name),
        environment=env,
        task=task,
        max_steps=job.max_steps,
        seed=job.policy.sampling_seed,
    )
    try:
        result = simulation.run()
    except InvalidReply as exc:
        return actor.result(job.case, started, False, str(exc))
    actor.details["simulation"] = result.model_dump(mode="json")
    success = score_retail(result, task)
    return actor.result(
        job.case, started, success, "passed" if success else result.termination_reason.value
    )
