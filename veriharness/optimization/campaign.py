from __future__ import annotations

import os
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from veriharness.core.artifact_store import ArtifactStore
from veriharness.core.run_manager import RunManager
from veriharness.core.types import ExperimentConfig
from veriharness.optimization import bfcl, retail
from veriharness.optimization.promotion import (
    MAX_TOKEN_RATIO,
    MIN_CASES,
    MIN_DISCORDANT,
    MIN_LIFT,
    MIN_SEEDS,
    Scores,
    additional_value,
    comparison,
    metrics,
    regressions,
    select,
)
from veriharness.optimization.rollouts import RolloutClient
from veriharness.optimization.runtime import Candidate, Case, Harness, Job, Policy
from veriharness.optimization.search import BACKENDS, Development, propose_round
from veriharness.optimization.workflows import workflow_cases


class SearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    experiment_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    benchmark: Literal["sqlite", "bfcl"]
    model: Policy
    baseline: Harness = Harness()
    backends: tuple[str, str] = ("gepa", "harness2")
    workers: int = Field(default=2, ge=1)
    rounds: int = Field(default=3, ge=3)
    max_steps: int = Field(default=8, ge=1)
    retail_max_steps: int = Field(default=200, ge=1)
    seeds: tuple[int, ...] = (1, 2, 3)
    compare: bool = True
    retail: bool = False
    smoke_cases: Optional[int] = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_campaign(self) -> SearchConfig:
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("provide distinct search seeds")
        if len(set(self.backends)) != 2 or any(
            name not in BACKENDS or name in {"random", "parallel"} or not name.isidentifier()
            for name in self.backends
        ):
            raise ValueError("select two distinct registered search backends")
        if self.model.client == "fixture" and (self.benchmark != "sqlite" or self.retail):
            raise ValueError("external benchmarks require a frozen local model")
        return self


def _verify_revision(path: Path, revision: str) -> None:
    command = ["git", "-C", str(path)]
    actual = subprocess.check_output([*command, "rev-parse", "HEAD"], text=True).strip()
    if (
        actual != revision
        or subprocess.run([*command, "diff", "--quiet", "HEAD", "--", "."]).returncode
    ):
        raise ValueError(f"expected a clean benchmark checkout at {revision}: {path}")


def _check_benchmarks(config: SearchConfig) -> dict[str, str]:
    versions = {}
    if config.benchmark == "bfcl":
        _verify_revision(bfcl.data_dir().parent, bfcl.REVISION)
        versions["bfcl"] = bfcl.REVISION
    if config.retail:
        import tau2

        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        root = Path(tau2.__file__).resolve().parents[2]
        _verify_revision(root, retail.REVISION)
        from tau2.utils import DATA_DIR

        if DATA_DIR.resolve() != root / "data":
            raise ValueError("TAU2_DATA_DIR must point to the pinned checkout's data directory")
        versions["retail"] = retail.REVISION
    return versions


def _develop(
    client: RolloutClient, config: SearchConfig, cases: list[Case], candidates: list[Candidate]
) -> list[Development]:
    # Interleave the two candidates even when the number of cases exceeds pool capacity.
    jobs = [
        Job("dev", case, candidate, config.model, config.max_steps)
        for case in cases
        for candidate in candidates
    ]
    results = client.batch(jobs)
    return [
        Development.from_rollouts(candidate, results[i :: len(candidates)])
        for i, candidate in enumerate(candidates)
    ]


def _evaluate(
    client: RolloutClient, config: SearchConfig, phase: str, cases: list[Case], candidate: Candidate
) -> Scores:
    steps = config.max_steps
    if phase == "retail":
        steps = config.retail_max_steps
        if config.smoke_cases:
            steps = min(steps, config.max_steps)
    jobs = [Job(phase, case, candidate, config.model, steps) for case in cases]
    return [r.score for r in client.batch(jobs)]


def _search(
    config: SearchConfig,
    client: RolloutClient,
    store: ArtifactStore,
    cases: list[Case],
    baseline: Development,
    strategy: str,
    seed: int,
) -> tuple[Candidate, dict]:
    history = [baseline]
    lineage = []
    for index in range(config.rounds):
        proposals = propose_round(
            tuple(history), strategy, seed, index, config.model, config.backends
        )
        for candidate, trace in proposals:
            store.write_json(f"artifacts/proposals/{candidate.id}.json", trace)
        trials = _develop(client, config, cases, [candidate for candidate, _ in proposals])
        for trial, (_, trace) in zip(trials, proposals):
            lineage.append(
                {
                    **asdict(trial.candidate),
                    "method": trace["method"],
                    "reflection_tokens": trace["tokens"],
                    "dev": metrics(trial.scores),
                }
            )
        history.extend(trials)
    finalist, blockers = select(history)
    return finalist.candidate, {
        "seed": seed,
        "strategy": strategy,
        "lineage": lineage,
        "dev_blockers": blockers,
        "finalist": finalist.candidate.id,
        "search_rollouts": sum(item["dev"]["tasks"] for item in lineage),
        "search_tokens": sum(item["dev"]["tokens"] + item["reflection_tokens"] for item in lineage),
    }


def _campaign(
    config: SearchConfig, client: RolloutClient, store: ArtifactStore, versions: dict
) -> dict:
    cases = bfcl.bfcl_cases if config.benchmark == "bfcl" else workflow_cases
    dev = cases(False)[: config.smoke_cases]
    base = Candidate("baseline", config.baseline)
    (baseline,) = _develop(client, config, dev, [base])
    seeds = config.seeds[:1] if config.smoke_cases else config.seeds
    strategies = ["parallel"]
    if config.compare and not config.smoke_cases:
        strategies.extend(["random", *config.backends])
    finalists: dict[str, list[Candidate]] = {}
    searches: dict[str, list[dict]] = {}
    for strategy in strategies:
        finalists[strategy], searches[strategy] = [], []
        for seed in seeds:
            finalist, summary = _search(config, client, store, dev, baseline, strategy, seed)
            finalists[strategy].append(finalist)
            searches[strategy].append(summary)

    primary = finalists["parallel"][0]
    selection = {
        "baseline": asdict(base),
        "baseline_dev": metrics(baseline.scores),
        "primary": primary.id,
        "searches": searches,
        "versions": versions,
        "gates": {
            "min_lift": MIN_LIFT,
            "max_token_ratio": MAX_TOKEN_RATIO,
            "min_tasks": MIN_CASES,
            "min_discordant": MIN_DISCORDANT,
            "min_seeds": MIN_SEEDS,
        },
    }
    store.write_json("selection.json", selection)

    held = cases(True)[: config.smoke_cases]
    if {c.task_id for c in dev}.intersection(c.task_id for c in held):
        raise ValueError("development and holdout tasks overlap")
    reference = _evaluate(client, config, "holdout", held, base)
    scores: dict[str, list[Scores]] = {}
    comparisons: dict[str, list[dict]] = {}
    for strategy, candidates in finalists.items():
        scores[strategy], comparisons[strategy] = [], []
        for candidate, search in zip(candidates, searches[strategy]):
            result = _evaluate(client, config, "holdout", held, candidate)
            scores[strategy].append(result)
            comparisons[strategy].append(
                {
                    "id": candidate.id,
                    "seed": search["seed"],
                    **comparison(reference, result),
                }
            )
    reasons = searches["parallel"][0]["dev_blockers"] + comparisons["parallel"][0]["blockers"]
    if config.smoke_cases:
        reasons.append("smoke_only")
    if len(seeds) < MIN_SEEDS or any(
        trial["lift"] <= 0 or search["dev_blockers"] or regressions(reference, result)
        for trial, search, result in zip(
            comparisons["parallel"], searches["parallel"], scores["parallel"]
        )
    ):
        reasons.append("not_replicated")
    advantage = {
        name: additional_value(
            scores[name],
            scores["parallel"],
            single_tokens=sum(s["search_tokens"] for s in searches[name]),
            parallel_tokens=sum(s["search_tokens"] for s in searches["parallel"]),
        )
        for name in config.backends
        if name in scores
    }
    report: dict = {
        "primary": primary.id,
        "benchmark": config.benchmark,
        "model": config.model.model_name,
        "token_unit": "fixture_words" if config.model.client == "fixture" else "model_tokens",
        "baseline_holdout": metrics(reference),
        "holdout": comparisons,
        "parallel_vs_single": advantage,
        "parallel_advantage_supported": all(v["supported"] for v in advantage.values())
        if advantage
        else None,
        "selection": "selection.json",
        "per_case_scores": "results.jsonl",
    }
    if config.retail:
        transfer = retail.retail_cases()[: config.smoke_cases]
        old = _evaluate(client, config, "retail", transfer, base)
        new = _evaluate(client, config, "retail", transfer, primary)
        reasons.extend(f"retail:{reason}" for reason in regressions(old, new))
        report["retail_transfer"] = {
            "baseline": metrics(old),
            "primary": comparison(old, new),
            "user": config.model.model_name,
        }
    return {
        **report,
        "status": "no_winner" if reasons else "promoted",
        "reasons": sorted(set(reasons)) if reasons else ["passed_all_gates"],
        "selected": asdict(base if reasons else primary),
    }


def run_campaign(config: SearchConfig, base_dir: Path = Path("runs")) -> Path:
    versions = _check_benchmarks(config)
    experiment = ExperimentConfig(experiment_id=config.experiment_id, model=config.model)
    _, path, store, events, _ = RunManager(base_dir).create(
        experiment, config.model_dump(mode="json")
    )
    events.append("experiment_started", payload={"mode": "optimize-harness", "versions": versions})
    try:
        with RolloutClient(config.workers, store, events) as client:
            report = _campaign(config, client, store, versions)
    except (OSError, RuntimeError, ValueError, LookupError) as exc:
        events.append("exception", payload={"type": type(exc).__name__, "message": str(exc)})
        raise
    store.write_json("decision.json", report)
    events.append("experiment_completed", payload={"status": report["status"]})
    return path
