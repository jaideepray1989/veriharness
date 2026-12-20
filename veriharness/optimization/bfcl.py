"""BFCL v4 multi_turn_base: public tool simulation and isolated per-turn verification."""

from __future__ import annotations

import ast
import copy
import importlib
import inspect
import json
import time
from functools import lru_cache
from pathlib import Path

from veriharness.optimization.runtime import Action, Actor, Case, Job, Rollout

REVISION = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
FILE = "BFCL_v4_multi_turn_base.json"
DEV = ("GorillaFileSystem", "VehicleControlAPI")
HOLDOUT = ("TradingBot", "TravelAPI")


def data_dir() -> Path:
    import bfcl_eval

    return Path(bfcl_eval.__file__).resolve().parent / "data"


@lru_cache(maxsize=None)
def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@lru_cache(maxsize=1)
def entries() -> dict[str, dict]:
    rows = {row["id"]: row for row in _read(data_dir() / FILE)}
    if len(rows) != 200:
        raise ValueError("expected 200 unique BFCL multi_turn_base cases")
    return rows


def bfcl_cases(holdout: bool) -> list[Case]:
    families = HOLDOUT if holdout else DEV
    groups: dict[str, list[Case]] = {name: [] for name in families}
    for row in entries().values():
        (family,) = set(row["involved_classes"]).intersection(DEV + HOLDOUT)
        if family in groups:
            groups[family].append(Case("bfcl", row["id"], family))
    if any(len(group) != 50 for group in groups.values()):
        raise ValueError("unexpected BFCL primary domain counts")
    return [case for pair in zip(*groups.values()) for case in pair]


def _parameter(schema: dict) -> dict:
    kind = schema["type"]
    if kind == "array":
        return {"type": "array", "items": _parameter(schema["items"])}
    return {"type": {"float": "number", "dict": "object"}.get(kind, kind)}


class Simulator:
    """Dispatch JSON to documented methods, never evaluate model-generated Python."""

    def __init__(self, row: dict):
        from bfcl_eval.constants.executable_backend_config import (
            CLASS_FILE_PATH_MAPPING,
            MULTI_TURN_FUNC_DOC_FILE_MAPPING,
            STATELESS_CLASSES,
        )

        self.instances = {}
        self.methods = {}
        self.tools = {}
        self.tool_errors = 0
        for name in row["involved_classes"]:
            module = importlib.import_module(CLASS_FILE_PATH_MAPPING[name])
            instance = getattr(module, name)()
            if name not in STATELESS_CLASSES:
                instance._load_scenario(
                    copy.deepcopy(row["initial_config"].get(name, {})), long_context=False
                )
            self.instances[name] = instance
            for doc in _read(
                data_dir() / "multi_turn_func_doc" / MULTI_TURN_FUNC_DOC_FILE_MAPPING[name]
            ):
                tool = doc["name"]
                if tool in row.get("excluded_function", []):
                    continue
                self.methods[tool] = getattr(instance, tool)
                params = doc["parameters"]
                self.tools[tool] = {
                    "description": doc["description"].split("Tool description: ")[-1],
                    "parameters": {
                        "type": "object",
                        "properties": {k: _parameter(v) for k, v in params["properties"].items()},
                        "required": params.get("required", []),
                    },
                }

    def call(self, action: Action) -> str:
        method = self.methods[action.tool]
        inspect.signature(method).bind(**action.arguments)
        value = method(**action.arguments)
        if isinstance(value, dict):
            if "error" in value:
                self.tool_errors += 1
            try:
                return json.dumps(value)
            except TypeError:
                # BFCL renders non-JSON values (e.g. mpmath results) as Python text.
                return str(value)
        return str(value)

    def reference(self, expression: str) -> Action:
        # Only pinned reference files contain Python syntax, including positional literals.
        node = ast.parse(expression, mode="eval").body
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            raise ValueError("unexpected BFCL reference expression")
        name = node.func.id
        args = [ast.literal_eval(arg) for arg in node.args]
        kwargs = {}
        for kw in node.keywords:
            if kw.arg is None:
                raise ValueError("unexpected keyword unpacking in BFCL reference")
            kwargs[kw.arg] = ast.literal_eval(kw.value)
        bound = inspect.signature(self.methods[name]).bind(*args, **kwargs)
        return Action(tool=name, arguments=bound.arguments)


def reference_turns(task_id: str) -> list[list[str]]:
    rows = _read(data_dir() / "possible_answer" / FILE)
    return next(row["ground_truth"] for row in rows if row["id"] == task_id)


def check_turns(row: dict, turns: list[list[Action]]) -> tuple[bool, str]:
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
        response_checker,
        state_checker,
    )

    truth = reference_turns(row["id"])
    if len(turns) != len(truth):
        return False, "incomplete_turns"
    model, gold = Simulator(row), Simulator(row)
    responses: list[str] = []
    for index, (actions, expected) in enumerate(zip(turns, truth)):
        responses.extend(model.call(action) for action in actions)
        if not expected:
            continue
        if not actions:
            return False, "empty_turn"
        targets = [gold.call(gold.reference(expr)) for expr in expected]
        state = state_checker(model.instances, gold.instances)
        if not state["valid"]:
            return False, state["error_type"]
        result = response_checker(responses, targets, index)
        if not result["valid"]:
            return False, result["error_type"]
    return True, "passed"


def run_bfcl(job: Job) -> Rollout:
    started = time.monotonic_ns()
    row = entries()[job.case.task_id]
    env = Simulator(row)
    actor = Actor(
        job.policy,
        job.candidate.harness,
        env.tools,
        forbidden=tuple(row.get("excluded_function", [])),
    )
    turns: list[list[Action]] = []
    for turn in row["question"]:
        actor.observe(turn[0]["content"])
        turns.append([])
        for _ in range(job.max_steps):
            action = actor.act()
            if action is None:
                continue
            if action.tool == "finish":
                break
            errors = env.tool_errors
            try:
                reply = env.call(action)
            except (
                TypeError,
                ValueError,
                KeyError,
                IndexError,
                AttributeError,
                ArithmeticError,
            ) as exc:
                actor.invalid(str(exc))
                continue
            actor.invalid_calls += env.tool_errors - errors
            turns[-1].append(action)
            actor.observe(f"{action.tool}: {reply}")
        else:
            return actor.result(job.case, started, False, "step_limit")
    passed, feedback = check_turns(row, turns)
    return actor.result(job.case, started, passed, feedback)
