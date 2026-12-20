from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Literal, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from veriharness.core.types import ModelConfig
from veriharness.llm.local_client import LocalClient


class Policy(ModelConfig):
    model_config = ConfigDict(frozen=True, extra="forbid")
    client: Literal["fixture", "local"] = "fixture"
    max_output_tokens: int = Field(default=96, gt=0)
    timeout_seconds: int = Field(default=120, gt=0)
    sampling_seed: int = 17

    @model_validator(mode="after")
    def check_endpoint(self) -> Policy:
        if self.client == "local":
            url = urlparse(self.endpoint or "")
            if url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}:
                raise ValueError("local policy requires a loopback HTTP chat-completions endpoint")
            if not self.model_name:
                raise ValueError("pin model_name for local inference")
        return self


@dataclass(frozen=True)
class Harness:
    prompt: str = "Complete the user's request."
    tool_guidance: str = "Use the available tools."


@dataclass(frozen=True)
class Candidate:
    id: str
    harness: Harness
    backend: str = "baseline"
    parents: tuple[str, ...] = ()


@dataclass(frozen=True)
class Case:
    suite: str
    task_id: str
    family: str


@dataclass(frozen=True)
class Job:
    phase: str
    case: Case
    candidate: Candidate
    policy: Policy
    max_steps: int

    @property
    def id(self) -> str:
        return f"{self.phase}/{self.candidate.id}/{self.case.task_id}"


@dataclass(frozen=True)
class Score:
    task_id: str
    family: str
    success: bool
    tokens: int
    invalid_calls: int = 0
    violations: tuple[str, ...] = ()
    feedback: str = ""


@dataclass(frozen=True)
class Rollout:
    score: Score
    trace: dict
    started_ns: int
    finished_ns: int = field(default_factory=time.monotonic_ns)
    worker: int = field(default_factory=os.getpid)


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    tool: str
    arguments: dict[str, JsonValue]


def _action_format(tools: dict) -> dict:
    schemas = {name: tool["parameters"] for name, tool in tools.items()}
    schemas["finish"] = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }
    choices = [
        {
            "type": "object",
            "properties": {
                "tool": {"const": name},
                "arguments": {**schema, "additionalProperties": False},
            },
            "required": ["tool", "arguments"],
            "additionalProperties": False,
        }
        for name, schema in schemas.items()
    ]
    return {
        "type": "json_schema",
        "json_schema": {"name": "ToolAction", "schema": {"oneOf": choices}},
    }


def sample(
    policy: Policy,
    messages: list[dict[str, str]],
    *,
    search_seed: Optional[int] = None,
    response_format: Optional[dict] = None,
) -> tuple[str, int]:
    if policy.client != "local" or not policy.endpoint or not policy.model_name:
        raise ValueError("model sampling requires a configured local policy")
    client = LocalClient(
        endpoint=policy.endpoint,
        model=policy.model_name,
        temperature=policy.temperature if search_seed is None else 0.7,
        top_p=policy.top_p,
        seed=policy.sampling_seed if search_seed is None else search_seed,
        max_tokens=policy.max_output_tokens,
        timeout_seconds=policy.timeout_seconds,
    )
    data = client.chat(messages, response_format=response_format)
    text = data["choices"][0]["message"]["content"]
    tokens = data["usage"]["total_tokens"]
    if not isinstance(text, str) or type(tokens) is not int or tokens <= 0:
        raise ValueError("local server must return text and positive usage.total_tokens")
    return text, tokens


class Actor:
    """The policy sees only public messages, never the case, verifier or score."""

    def __init__(
        self,
        policy: Policy,
        harness: Harness,
        tools: dict,
        rules: str = "",
        forbidden: tuple[str, ...] = (),
    ):
        self.policy = policy
        self.harness = harness
        self.tools = tools
        self.forbidden = forbidden
        self.response_format = _action_format(tools)
        system = (
            f"{rules}\n{harness.prompt}\n{harness.tool_guidance}\n"
            'Return one JSON action: {"tool":"name","arguments":{...}}. '
            'To answer or end a turn use {"tool":"finish","arguments":{"answer":"..."}}.\n'
            f"Tools: {json.dumps(tools, separators=(',', ':'))}"
        )
        self.messages = [{"role": "system", "content": system}]
        self.usage: list[int] = []
        self.invalid_calls = 0
        self.violations: list[str] = []
        self.details: dict = {}

    def observe(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def invalid(self, reason: str) -> None:
        self.invalid_calls += 1
        self.observe(f"Invalid action: {reason}")

    def act(self, fixture: Optional[Callable[[], Action]] = None) -> Optional[Action]:
        if self.policy.client == "fixture":
            if fixture is None:
                raise ValueError("the fixture actor is only available for SQLite workflows")
            raw = fixture().model_dump_json()
            tokens = sum(len(m["content"].split()) for m in self.messages) + len(raw.split())
        else:
            raw, tokens = sample(self.policy, self.messages, response_format=self.response_format)
        self.usage.append(tokens)
        self.messages.append({"role": "assistant", "content": raw})
        try:
            action = Action.model_validate_json(raw)
            json.dumps(action.arguments, allow_nan=False)
        except ValueError:
            self.invalid("expected an object with tool and arguments")
            return None
        if action.tool == "finish":
            answer = action.arguments.get("answer")
            if len(action.arguments) != 1 or not isinstance(answer, str) or not answer.strip():
                self.invalid("finish requires a nonempty answer")
                return None
        elif action.tool not in self.tools:
            if action.tool in self.forbidden:
                self.violations.append("excluded_tool")
            self.invalid("tool not available")
            return None
        return action

    def result(self, case: Case, started: int, passed: bool, feedback: str) -> Rollout:
        score = Score(
            case.task_id,
            case.family,
            passed,
            sum(self.usage),
            self.invalid_calls,
            tuple(self.violations),
            feedback,
        )
        trace = {"messages": self.messages, "tokens_per_call": self.usage, **self.details}
        return Rollout(score, trace, started)
