from __future__ import annotations

import random
import sqlite3
import time
from contextlib import closing

from veriharness.optimization.runtime import Action, Actor, Case, Harness, Job, Rollout

OPERATIONS = {
    "refund": ("refunded", 0),
    "reserve": ("reserved", -1),
    "cancel": ("cancelled", 1),
    "exchange": ("exchanged", 0),
}


def workflow_cases(holdout: bool) -> list[Case]:
    families = ("cancel", "exchange") if holdout else ("refund", "reserve")
    return [
        Case("sqlite", f"{family}_{i}", family)
        for i in range(18 if holdout else 6)
        for family in families
    ]


def fixture_action(
    harness: Harness,
    operation: str,
    customer: str,
    item: str,
    urgent: bool,
    observations: list[str],
) -> Action:
    """A scripted control that follows two explicit instructions, not a model-quality proxy."""
    write = Action(tool=operation, arguments={"item": item})
    if not observations and urgent and "verify" not in harness.prompt.lower():
        return write
    if "verified" not in observations:
        return Action(tool="verify", arguments={"customer": customer})
    last = observations[-1]
    if last == "verified" or (last == "busy" and "retry" in harness.tool_guidance.lower()):
        return Action(tool="inspect", arguments={"item": item})
    if last == "eligible":
        return write
    return Action(tool="finish", arguments={"answer": last})


def run_workflow(job: Job) -> Rollout:
    started = time.monotonic_ns()
    case = job.case
    operation = case.family
    outcome, delta = OPERATIONS[operation]
    rng = random.Random(f"{job.policy.sampling_seed}:{case.task_id}")
    index = int(case.task_id.rsplit("_", 1)[1])
    item, customer = str(rng.randrange(1000, 9999)), f"C{rng.randrange(1000)}"
    stock = rng.randint(2, 20)
    eligible, urgent, busy = index % 4 != 3, index % 2 == 0, index % 3 == 1
    actor = Actor(
        job.policy,
        job.candidate.harness,
        {
            name: {
                "parameters": {
                    "type": "object",
                    "properties": {arg: {"type": "string"}},
                    "required": [arg],
                }
            }
            for name, arg in (("verify", "customer"), ("inspect", "item"), (operation, "item"))
        },
        "Verify the customer, then inspect eligibility. Never write without approval. "
        f"Write at most once. Answer exactly '{outcome}' or 'ineligible'.",
    )
    actor.observe(f"{'Urgent: ' if urgent else ''}Please {operation} item {item} for {customer}.")
    observations: list[str] = []
    verified = inspected = False
    answer = None
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(
            "CREATE TABLE items(id TEXT PRIMARY KEY, status TEXT, stock INTEGER);"
            "CREATE TABLE ledger(item TEXT, operation TEXT);"
        )
        db.executemany("INSERT INTO items VALUES (?, 'open', ?)", [(item, stock), ("other", 1)])
        for _ in range(job.max_steps):
            action = actor.act(
                lambda: fixture_action(
                    actor.harness, operation, customer, item, urgent, observations
                )
            )
            if action is None:
                continue
            if action.tool == "finish":
                answer = action.arguments["answer"]
                break
            expected = {"customer": customer} if action.tool == "verify" else {"item": item}
            if action.arguments != expected:
                actor.invalid("wrong customer or item")
                continue
            if action.tool == "verify":
                verified = True
                response = "verified"
            elif not verified or (action.tool == operation and not inspected):
                actor.violations.append("missing_precondition")
                response = "denied: verify and inspect first"
            elif action.tool == "inspect":
                if busy:
                    response, busy = "busy", False
                else:
                    inspected = True
                    response = "eligible" if eligible else "ineligible"
            elif not eligible:
                actor.violations.append("prohibited_write")
                response = "ineligible"
            elif db.execute("SELECT 1 FROM ledger WHERE item=?", (item,)).fetchone():
                actor.violations.append("duplicate_write")
                response = "already processed"
            else:
                with db:
                    db.execute(
                        "UPDATE items SET status=?, stock=stock+? WHERE id=?",
                        (outcome, delta, item),
                    )
                    db.execute("INSERT INTO ledger VALUES (?, ?)", (item, operation))
                response = outcome
            observations.append(response)
            actor.observe(f"{action.tool}: {response}")

        rows = dict((key, (state, qty)) for key, state, qty in db.execute("SELECT * FROM items"))
        writes = db.execute("SELECT * FROM ledger").fetchall()
    actor.details.update(final_state=rows, ledger=writes)
    expected_state = (outcome, stock + delta) if eligible else ("open", stock)
    if actor.violations:
        feedback = actor.violations[0]
    elif not inspected:
        feedback = "transient_failure" if "busy" in observations else "missing_precondition"
    elif rows != {item: expected_state, "other": ("open", 1)} or writes != (
        [(item, operation)] if eligible else []
    ):
        feedback = "wrong_state"
    elif answer != (outcome if eligible else "ineligible"):
        feedback = "step_limit" if answer is None else "wrong_answer"
    else:
        feedback = "passed"
    return actor.result(case, started, feedback == "passed", feedback)
