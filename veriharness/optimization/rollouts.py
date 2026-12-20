from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict
from typing import Callable, Optional

from veriharness.core.artifact_store import ArtifactStore
from veriharness.core.event_log import EventLog
from veriharness.optimization.runtime import Job, Rollout


def run_job(job: Job) -> Rollout:
    if job.case.suite == "sqlite":
        from veriharness.optimization.workflows import run_workflow

        return run_workflow(job)
    if job.case.suite == "bfcl":
        from veriharness.optimization.bfcl import run_bfcl

        return run_bfcl(job)
    if job.case.suite == "retail":
        from veriharness.optimization.retail import run_retail

        return run_retail(job)
    raise ValueError(f"unknown suite: {job.case.suite}")


class RolloutClient:
    """Workers own isolated environments. Only the coordinator commits rewards."""

    def __init__(
        self,
        workers: int,
        store: ArtifactStore,
        events: EventLog,
        worker: Callable[[Job], Rollout] = run_job,
    ):
        self.workers = workers
        self.store = store
        self.events = events
        self.worker = worker
        self.pool: Optional[ProcessPoolExecutor] = None
        self.committed: set[str] = set()

    def __enter__(self) -> RolloutClient:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)
            self.pool = None

    def run(self, job: Job) -> Future[Rollout]:
        if self.workers == 1:
            result: Future[Rollout] = Future()
            result.set_result(self.worker(job))
            return result
        if self.pool is None:
            self.pool = ProcessPoolExecutor(
                max_workers=self.workers, mp_context=multiprocessing.get_context("spawn")
            )
        return self.pool.submit(self.worker, job)

    def batch(self, jobs: list[Job]) -> list[Rollout]:
        pending = {job.id: job for job in jobs}
        if not jobs or len(pending) != len(jobs) or self.committed.intersection(pending):
            raise ValueError("expected a nonempty batch of unique uncommitted jobs")
        results: dict[str, Rollout] = {}
        for attempt in range(2):
            try:
                futures = {self.run(job): job for job in pending.values()}
                for future in as_completed(futures):
                    job = futures[future]
                    rollout = future.result()
                    self._commit(job, rollout)
                    results[job.id] = rollout
                    del pending[job.id]
                break
            except BrokenProcessPool:
                self.close()
                if attempt:
                    raise
                self.events.append("task_retried", payload={"uncommitted_jobs": list(pending)})
        return [results[job.id] for job in jobs]

    def _commit(self, job: Job, result: Rollout) -> None:
        if job.id in self.committed or result.score.task_id != job.case.task_id:
            raise ValueError(f"duplicate or mismatched result for {job.id}")
        trace = f"artifacts/{job.id}.json"
        self.store.write_json(trace, result.trace)
        row = {
            **asdict(result.score),
            "experiment_id": self.events.experiment_id,
            "job_id": job.id,
            "benchmark": job.case.suite,
            "variant": job.candidate.id,
            "phase": job.phase,
            "model_name": job.policy.model_name,
            "model_client": job.policy.client,
            "seed": job.policy.sampling_seed,
            "worker": result.worker,
            "started_ns": result.started_ns,
            "finished_ns": result.finished_ns,
            "wall_time_sec": (result.finished_ns - result.started_ns) / 1e9,
            "num_leaf_calls": len(result.trace["tokens_per_call"]),
            "constraint_violation": bool(result.score.violations),
            "failure_reasons": [] if result.score.success else [result.score.feedback],
            "run_path": trace,
        }
        with self.store.path("results.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, sort_keys=True) + "\n")
        self.committed.add(job.id)
