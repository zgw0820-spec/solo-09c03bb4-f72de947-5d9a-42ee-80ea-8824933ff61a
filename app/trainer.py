"""In-process training state for two asynchronously working trainers.

Consistency rules implemented here (see README for the full rationale):

* A worker computes its gradient at the model version it observed when it
  claimed the batch.  That version is recorded per batch as
  ``computed_version``.
* On submit, if the model has advanced by at most ``MAX_STALENESS`` (= 1) step
  since that observation, the gradient is applied to the *current* weights and
  the resulting version is recorded as the batch's ``update_step``.
* If it lags by more than one step, the result is discarded and the batch is
  scheduled for recompute from the latest weights.
* While a recompute is outstanding, another worker may still apply at most one
  gradient step in total; after that submits are deferred until the recompute
  result has taken effect.  Only one recompute is active at a time; further
  stale batches queue behind it.
* A batch is updated at most once.  Re-submitting a job for a batch that has
  already been updated returns the original ``update_step``.

All mutation is guarded by an ``asyncio.Lock``.  The simulated compute delay
happens *outside* the lock so that other workers keep making progress.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

import numpy as np

from .data import Batch, Dataset, build_dataset
from .model import mse_gradient, mse_loss

MAX_STALENESS = 1
MAX_RECOMPUTE_ALLOWANCE = 1
MAX_EVENTS = 400


class BatchNotFound(KeyError):
    pass


class RecomputeError(RuntimeError):
    pass


@dataclass
class TrainerConfig:
    learning_rate: float = 0.1
    default_batch_delay_ms: int = 0
    n_samples: int = 360
    n_batches: int = 36
    seed: int = 20240607
    claim_lease_ms: int = 5000

    def validate(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.default_batch_delay_ms < 0:
            raise ValueError("default_batch_delay_ms must be >= 0")
        if self.claim_lease_ms <= 0:
            raise ValueError("claim_lease_ms must be positive")


@dataclass
class BatchState:
    computed_version: Optional[int] = None
    update_step: Optional[int] = None
    applied_job_id: Optional[str] = None
    applications: int = 0
    loss_at_update: Optional[float] = None

    @property
    def applied(self) -> bool:
        return self.applications > 0


@dataclass
class Job:
    job_id: str
    batch_id: str
    worker_id: str
    phase: str  # "normal" | "recompute"
    computed_version: int
    gradient: Optional[np.ndarray] = None
    grad_bias: Optional[float] = None
    loss: Optional[float] = None
    delay_ms: int = 0
    created_at: float = field(default_factory=time.time)
    status: str = "pending"  # pending | applied | superseded
    update_step: Optional[int] = None


@dataclass
class RecomputeState:
    batch_id: str
    base_version: int
    allowance: int = MAX_RECOMPUTE_ALLOWANCE
    reason: str = "stale_gradient"
    trigger_job_id: Optional[str] = None
    claims: int = 0
    attempts: int = 1
    scheduled_at: float = field(default_factory=time.time)

    def snapshot(self, current_version: int) -> dict:
        return {
            "batch_id": self.batch_id,
            "base_version": self.base_version,
            "current_version": current_version,
            "allowance_left": self.allowance,
            "reason": self.reason,
            "trigger_job_id": self.trigger_job_id,
            "claims": self.claims,
            "attempts": self.attempts,
            "scheduled_at": self.scheduled_at,
        }


class Trainer:
    """Async SGD trainer with bounded-staleness updates for 2 workers."""

    def __init__(self, config: Optional[TrainerConfig] = None) -> None:
        self.config = config or TrainerConfig()
        self.config.validate()
        self.dataset: Dataset = build_dataset(
            n_samples=self.config.n_samples,
            n_batches=self.config.n_batches,
            seed=self.config.seed,
        )
        self._batch_cache: Dict[str, Batch] = {
            b.batch_id: b for b in self.dataset.batches
        }
        self._lock = asyncio.Lock()
        self._reset_unlocked()

    # ------------------------------------------------------------------ state
    def _reset_unlocked(self) -> None:
        self.weights = np.zeros(self.dataset.n_features, dtype=np.float64)
        self.bias = 0.0
        self.version = 0
        self.batch_state: Dict[str, BatchState] = {
            b.batch_id: BatchState() for b in self.dataset.batches
        }
        self._jobs: Dict[str, Job] = {}
        self._batch_jobs: Dict[str, List[str]] = {
            b.batch_id: [] for b in self.dataset.batches
        }
        self._pending: Dict[str, str] = {}  # batch_id -> reserved job id
        self._pending_expiry: Dict[str, float] = {}  # batch_id -> lease deadline
        self._recompute: Optional[RecomputeState] = None
        self._recompute_queue: Deque[str] = deque()
        self._recompute_history: List[dict] = []
        self.batch_delays: Dict[str, int] = {}
        self._events: Deque[dict] = deque(maxlen=MAX_EVENTS)
        self.stats = {
            "claims": 0,
            "submits": 0,
            "applied_steps": 0,
            "rejected_stale": 0,
            "deferred": 0,
            "superseded": 0,
            "duplicate_requests": 0,
            "leases_expired": 0,
            "recomputes_scheduled": 0,
            "recomputes_completed": 0,
        }

    def _log(self, event: str, **fields) -> None:
        self._events.append({"t": time.time(), "event": event, **fields})

    async def reset(self) -> dict:
        async with self._lock:
            self._reset_unlocked()
            self._log("reset")
            return self.model_snapshot_unlocked()

    async def model_snapshot(self) -> dict:
        async with self._lock:
            return self.model_snapshot_unlocked()

    def model_snapshot_unlocked(self) -> dict:
        return {
            "version": self.version,
            "weights": [float(w) for w in self.weights],
            "bias": float(self.bias),
            "learning_rate": self.config.learning_rate,
            "feature_names": list(self.dataset.feature_names),
            "mean_amplitude": float(self.dataset.mean_amplitude),
            "applied_batches": sum(
                1 for s in self.batch_state.values() if s.applied
            ),
            "total_batches": len(self.dataset.batches),
            "training_mse": mse_loss(
                self.dataset.X, self.dataset.y, self.weights, self.bias
            ),
            "stats": dict(self.stats),
        }

    def batch_summary_unlocked(self, batch_id: str) -> dict:
        state = self.batch_state[batch_id]
        expires = self._pending_expiry.get(batch_id)
        return {
            "batch_id": batch_id,
            "size": self._batch_cache[batch_id].size,
            "applied": state.applied,
            "computed_version": state.computed_version,
            "update_step": state.update_step,
            "applied_job_id": state.applied_job_id,
            "applications": state.applications,
            "loss_at_update": state.loss_at_update,
            "pending_job_id": self._pending.get(batch_id),
            "pending_expires_in_ms": (
                None if expires is None
                else max(0, int((expires - time.monotonic()) * 1000))
            ),
            "recompute": self._recompute_status_for(batch_id),
        }

    async def batches(self) -> List[dict]:
        async with self._lock:
            return [
                self.batch_summary_unlocked(b.batch_id)
                for b in self.dataset.batches
            ]

    async def state(self) -> dict:
        async with self._lock:
            return {
                "model": self.model_snapshot_unlocked(),
                "batches": [
                    self.batch_summary_unlocked(b.batch_id)
                    for b in self.dataset.batches
                ],
                "recompute": self._recompute_snapshot_unlocked(),
            }

    async def events(self, limit: int = 100) -> List[dict]:
        async with self._lock:
            return list(self._events)[-limit:]

    async def batch_detail(self, batch_id: str) -> dict:
        async with self._lock:
            if batch_id not in self.batch_state:
                raise BatchNotFound(batch_id)
            summary = self.batch_summary_unlocked(batch_id)
            summary["index"] = [
                self._job_snapshot_unlocked(jid)
                for jid in self._batch_jobs[batch_id]
            ]
            return summary

    def _job_snapshot_unlocked(self, job_id: str) -> dict:
        job = self._jobs[job_id]
        return {
            "job_id": job.job_id,
            "worker_id": job.worker_id,
            "phase": job.phase,
            "computed_version": job.computed_version,
            "status": job.status,
            "update_step": job.update_step,
            "loss": job.loss,
            "delay_ms": job.delay_ms,
        }

    async def set_batch_delay(self, batch_id: str, delay_ms: int) -> dict:
        if delay_ms < 0:
            raise ValueError("delay_ms must be >= 0")
        async with self._lock:
            if batch_id not in self.batch_state:
                raise BatchNotFound(batch_id)
            self.batch_delays[batch_id] = delay_ms
            self._log("batch_delay_set", batch_id=batch_id, delay_ms=delay_ms)
            return {"batch_id": batch_id, "delay_ms": delay_ms}

    async def batch_delays_snapshot(self) -> Dict[str, int]:
        async with self._lock:
            return dict(self.batch_delays)

    # ------------------------------------------------------------ claim lease
    def _expire_pending_unlocked(self, batch_id: Optional[str] = None) -> None:
        """Drop reservations whose lease elapsed without a submit."""

        now = time.monotonic()
        ids = [batch_id] if batch_id is not None else list(self._pending)
        for bid in ids:
            deadline = self._pending_expiry.get(bid)
            if deadline is None or deadline > now:
                continue
            job_id = self._pending.pop(bid, None)
            self._pending_expiry.pop(bid, None)
            if job_id is not None and job_id in self._jobs:
                job = self._jobs[job_id]
                if job.status == "pending":
                    job.status = "superseded"
            self.stats["leases_expired"] += 1
            self._log("lease_expired", batch_id=bid, job_id=job_id)

    def _reserve_unlocked(self, batch_id: str, job_id: str) -> None:
        self._pending[batch_id] = job_id
        self._pending_expiry[batch_id] = (
            time.monotonic() + self.config.claim_lease_ms / 1000.0
        )

    def _release_unlocked(self, batch_id: str, job_id: Optional[str] = None) -> None:
        if job_id is not None and self._pending.get(batch_id) != job_id:
            return
        self._pending.pop(batch_id, None)
        self._pending_expiry.pop(batch_id, None)

    # ------------------------------------------------------------ recomputer
    def _recompute_status_for(self, batch_id: str) -> Optional[str]:
        if self._recompute is not None and self._recompute.batch_id == batch_id:
            return "active"
        if batch_id in self._recompute_queue:
            return "queued"
        return None

    def _recompute_snapshot_unlocked(self) -> dict:
        active = None
        if self._recompute is not None:
            active = self._recompute.snapshot(self.version)
        return {
            "active": active,
            "queued": list(self._recompute_queue),
            "completed": list(self._recompute_history),
            "max_allowance": MAX_RECOMPUTE_ALLOWANCE,
        }

    async def recompute_status(self) -> dict:
        async with self._lock:
            return self._recompute_snapshot_unlocked()

    def _schedule_recompute_unlocked(
        self, batch_id: str, reason: str, trigger_job_id: Optional[str]
    ) -> None:
        if self._recompute is not None and self._recompute.batch_id == batch_id:
            return
        if batch_id in self._recompute_queue:
            return
        self.stats["recomputes_scheduled"] += 1
        if self._recompute is None:
            self._recompute = RecomputeState(
                batch_id=batch_id,
                base_version=self.version,
                reason=reason,
                trigger_job_id=trigger_job_id,
            )
            self._log(
                "recompute_started", batch_id=batch_id, base_version=self.version,
                reason=reason,
            )
        else:
            self._recompute_queue.append(batch_id)
            self._log(
                "recompute_queued", batch_id=batch_id, reason=reason,
                behind=self._recompute.batch_id,
            )

    def _finish_recompute_unlocked(self, batch_id: str) -> None:
        self._recompute_history.append(
            {
                "batch_id": batch_id,
                "completed_at_version": self.version,
                "completed_at": time.time(),
            }
        )
        self.stats["recomputes_completed"] += 1
        self._log(
            "recompute_completed", batch_id=batch_id, version=self.version
        )
        self._recompute = None
        while self._recompute_queue:
            nxt = self._recompute_queue.popleft()
            if self.batch_state[nxt].applied:
                continue
            self._recompute = RecomputeState(
                batch_id=nxt,
                base_version=self.version,
                reason="queued_stale_gradient",
            )
            self._log(
                "recompute_started", batch_id=nxt, base_version=self.version,
                reason="queued_stale_gradient",
            )
            break

    def _retry_active_recompute_unlocked(
        self, rc: RecomputeState, trigger_job_id: str
    ) -> None:
        rc.base_version = self.version
        rc.allowance = MAX_RECOMPUTE_ALLOWANCE
        rc.reason = "recompute_became_stale"
        rc.trigger_job_id = trigger_job_id
        rc.attempts += 1
        self._log(
            "recompute_restarted",
            batch_id=rc.batch_id,
            base_version=self.version,
            attempt=rc.attempts,
        )

    # ---------------------------------------------------------------- claim
    async def claim(
        self,
        worker_id: str,
        batch_id: str,
        delay_ms: Optional[int] = None,
        phase: str = "auto",
    ) -> dict:
        """Claim a batch and compute its gradient at the current weights.

        The weight snapshot is taken before the simulated delay, mirroring a
        worker that starts computing immediately and returns later.
        """

        if phase not in ("auto", "normal", "recompute"):
            return {"status": "rejected", "reason": "invalid_phase"}
        if delay_ms is None:
            async with self._lock:
                delay_ms = self.batch_delays.get(
                    batch_id, self.config.default_batch_delay_ms
                )
        if delay_ms < 0:
            return {"status": "rejected", "reason": "negative_delay"}

        async with self._lock:
            if batch_id not in self._batch_cache:
                return {
                    "status": "rejected",
                    "reason": "unknown_batch",
                    "batch_id": batch_id,
                }
            self._expire_pending_unlocked(batch_id)
            state = self.batch_state[batch_id]
            if state.applied:
                self.stats["duplicate_requests"] += 1
                self._log(
                    "claim_already_applied", batch_id=batch_id, worker=worker_id
                )
                return {
                    "status": "already_applied",
                    "batch_id": batch_id,
                    "update_step": state.update_step,
                    "computed_version": state.computed_version,
                    "applied_job_id": state.applied_job_id,
                    "model_version": self.version,
                }

            recompute_state = self._recompute_status_for(batch_id)
            active = self._recompute
            if phase == "auto":
                if active is not None and active.batch_id == batch_id:
                    phase = "recompute"
                elif recompute_state == "queued":
                    return {
                        "status": "deferred",
                        "reason": "recompute_queued",
                        "batch_id": batch_id,
                        "recompute": recompute_state,
                        "model_version": self.version,
                    }
                else:
                    phase = "normal"
            elif phase == "normal" and recompute_state is not None:
                return {
                    "status": "deferred",
                    "reason": f"recompute_{recompute_state}",
                    "batch_id": batch_id,
                    "recompute": recompute_state,
                    "model_version": self.version,
                }
            elif phase == "recompute":
                if (
                    recompute_state != "active"
                    or active is None
                    or active.batch_id != batch_id
                ):
                    return {
                        "status": "rejected",
                        "reason": "recompute_not_active",
                        "batch_id": batch_id,
                        "recompute": recompute_state,
                    }

            if batch_id in self._pending:
                pending_id = self._pending[batch_id]
                pending_job = self._jobs.get(pending_id)
                # A recompute outranks a normal job still in flight on the same
                # batch: the normal result would be rejected as stale anyway.
                takeover = (
                    phase == "recompute"
                    and pending_job is not None
                    and pending_job.phase == "normal"
                )
                if not takeover:
                    self.stats["deferred"] += 1
                    return {
                        "status": "already_pending",
                        "reason": "batch_has_pending_job",
                        "batch_id": batch_id,
                        "pending_job_id": pending_id,
                        "pending_expires_in_ms": max(
                            0,
                            int(
                                (
                                    self._pending_expiry.get(batch_id, 0)
                                    - time.monotonic()
                                )
                                * 1000
                            ),
                        ),
                        "hint": (
                            "submit the pending job, or wait for its lease to "
                            "expire"
                        ),
                        "model_version": self.version,
                    }
                pending_job.status = "superseded"
                self.stats["superseded"] += 1
                self._release_unlocked(batch_id, pending_id)
                self._log(
                    "recompute_takes_over",
                    batch_id=batch_id,
                    superseded_job_id=pending_id,
                )

            job_id = uuid.uuid4().hex
            self._reserve_unlocked(batch_id, job_id)
            claimed_version = self.version
            claimed_weights = self.weights.copy()
            claimed_bias = float(self.bias)
            self.stats["claims"] += 1
            if phase == "recompute" and active is not None:
                active.claims += 1
            self._log(
                "claim",
                batch_id=batch_id,
                worker=worker_id,
                job_id=job_id,
                phase=phase,
                computed_version=claimed_version,
                delay_ms=delay_ms,
            )

        # Simulated computation happens outside the lock.
        if delay_ms:
            await asyncio.sleep(delay_ms / 1000.0)

        batch = self._batch_cache[batch_id]
        grad_w, grad_b = mse_gradient(
            batch.X, batch.y, claimed_weights, claimed_bias
        )
        loss = mse_loss(batch.X, batch.y, claimed_weights, claimed_bias)

        async with self._lock:
            job = Job(
                job_id=job_id,
                batch_id=batch_id,
                worker_id=worker_id,
                phase=phase,
                computed_version=claimed_version,
                gradient=grad_w,
                grad_bias=grad_b,
                loss=loss,
                delay_ms=int(delay_ms),
            )
            self._jobs[job_id] = job
            self._batch_jobs[batch_id].append(job_id)
            # The claim succeeded but the recompute may have been resolved or
            # the batch applied while this claim was computing: report it.
            lease_alive = self._pending.get(batch_id) == job_id
            return {
                "status": "claimed",
                "job_id": job.job_id,
                "batch_id": batch_id,
                "worker_id": worker_id,
                "phase": phase,
                "computed_version": job.computed_version,
                "weights": [float(w) for w in claimed_weights],
                "bias": claimed_bias,
                "loss": job.loss,
                "delay_ms": job.delay_ms,
                "batch_size": batch.size,
                "model_version": self.version,
                "lease_active": lease_alive,
                "pending_expires_in_ms": (
                    None if self._pending_expiry.get(batch_id) is None
                    else max(
                        0,
                        int(
                            (
                                self._pending_expiry[batch_id]
                                - time.monotonic()
                            )
                            * 1000
                        ),
                    )
                ),
                "batch_already_applied": self.batch_state[batch_id].applied,
                "recompute": self._recompute_status_for(batch_id),
            }

    # --------------------------------------------------------------- submit
    async def submit(self, worker_id: str, job_id: str) -> dict:
        async with self._lock:
            self.stats["submits"] += 1
            job = self._jobs.get(job_id)
            if job is None:
                return {
                    "status": "rejected",
                    "reason": "unknown_job",
                    "job_id": job_id,
                }
            if job.worker_id != worker_id:
                return {
                    "status": "rejected",
                    "reason": "worker_mismatch",
                    "job_id": job_id,
                }

            batch_id = job.batch_id
            self._expire_pending_unlocked(batch_id)
            state = self.batch_state[batch_id]
            base = {
                "job_id": job.job_id,
                "batch_id": batch_id,
                "worker_id": job.worker_id,
                "phase": job.phase,
                "computed_version": job.computed_version,
                "model_version": self.version,
            }

            if job.status == "applied":
                self.stats["duplicate_requests"] += 1
                self._log(
                    "resubmit_applied_job", batch_id=batch_id, job_id=job_id
                )
                return {
                    **base,
                    "status": "already_applied",
                    "repeated": True,
                    "update_step": job.update_step,
                    "computed_version": state.computed_version,
                    "applied_job_id": state.applied_job_id,
                }

            if state.applied:
                job.status = "superseded"
                self._release_unlocked(batch_id, job_id)
                self.stats["duplicate_requests"] += 1
                self._log(
                    "resubmit_batch_applied", batch_id=batch_id, job_id=job_id
                )
                return {
                    **base,
                    "status": "already_applied",
                    "repeated": False,
                    "update_step": state.update_step,
                    "applied_job_id": state.applied_job_id,
                    "applied_computed_version": state.computed_version,
                }

            if self._pending.get(batch_id) != job_id:
                self.stats["superseded"] += 1
                if job.status == "pending":
                    # The job was displaced (claim lease expired or a newer claim
                    # took the batch); its reservation is already gone.
                    job.status = "superseded"
                return {
                    **base,
                    "status": "superseded",
                    "reason": "newer_job_for_batch",
                    "pending_job_id": self._pending.get(batch_id),
                }

            if job.status != "pending":
                return {
                    **base,
                    "status": "superseded",
                    "reason": f"job_{job.status}",
                    "pending_job_id": self._pending.get(batch_id),
                }

            lag = self.version - job.computed_version
            batch_recompute = self._recompute_status_for(batch_id)
            active = self._recompute
            owns_active = (
                job.phase == "recompute"
                and active is not None
                and active.batch_id == batch_id
            )

            if batch_recompute is not None and not owns_active:
                self.stats["deferred"] += 1
                self._log(
                    "deferred",
                    batch_id=batch_id,
                    job_id=job_id,
                    reason=f"recompute_{batch_recompute}",
                )
                return {
                    **base,
                    "status": "deferred",
                    "reason": f"recompute_{batch_recompute}",
                    "stale_steps": lag,
                    "recompute": self._recompute_snapshot_unlocked(),
                }

            if lag <= MAX_STALENESS:
                if active is not None and not owns_active:
                    if active.allowance <= 0:
                        self.stats["deferred"] += 1
                        self._log(
                            "deferred",
                            batch_id=batch_id,
                            job_id=job_id,
                            reason="waiting_for_recompute",
                        )
                        return {
                            **base,
                            "status": "deferred",
                            "reason": "waiting_for_recompute",
                            "stale_steps": lag,
                            "recompute": self._recompute_snapshot_unlocked(),
                        }
                    active.allowance -= 1
                    self._log(
                        "recompute_allowance_used",
                        batch_id=batch_id,
                        job_id=job_id,
                        by_worker=worker_id,
                    )
                return self._apply_job_unlocked(job, lag, owns_active)

            # Too stale: discard the result and recompute from newest weights.
            self.stats["rejected_stale"] += 1
            job.status = "superseded"
            self._release_unlocked(batch_id, job_id)
            if owns_active:
                assert active is not None
                self._retry_active_recompute_unlocked(active, job.job_id)
            elif batch_recompute is None:
                self._schedule_recompute_unlocked(
                    batch_id, "stale_gradient", job.job_id
                )
            self._log(
                "stale_rejected",
                batch_id=batch_id,
                job_id=job_id,
                stale_steps=lag,
            )
            return {
                **base,
                "status": "recompute_required",
                "reason": "stale_gradient",
                "stale_steps": lag,
                "max_staleness": MAX_STALENESS,
                "recompute": self._recompute_snapshot_unlocked(),
            }

    def _apply_job_unlocked(
        self, job: Job, lag: int, resolves_recompute: bool
    ) -> dict:
        assert job.gradient is not None and job.grad_bias is not None
        lr = self.config.learning_rate
        self.weights = self.weights - lr * job.gradient
        self.bias = float(self.bias - lr * job.grad_bias)
        self.version += 1
        job.status = "applied"
        job.update_step = self.version

        batch_id = job.batch_id
        state = self.batch_state[batch_id]
        state.computed_version = job.computed_version
        state.update_step = self.version
        state.applied_job_id = job.job_id
        state.applications += 1
        state.loss_at_update = job.loss
        self._release_unlocked(batch_id, job.job_id)
        self.stats["applied_steps"] += 1
        self._log(
            "applied",
            batch_id=batch_id,
            job_id=job.job_id,
            worker=job.worker_id,
            update_step=self.version,
            computed_version=job.computed_version,
            stale_steps=lag,
            phase=job.phase,
        )

        if resolves_recompute:
            self._finish_recompute_unlocked(batch_id)

        return {
            "status": "applied",
            "job_id": job.job_id,
            "batch_id": batch_id,
            "worker_id": job.worker_id,
            "phase": job.phase,
            "computed_version": job.computed_version,
            "stale_steps": lag,
            "update_step": state.update_step,
            "model_version": self.version,
            "weights": [float(w) for w in self.weights],
            "bias": float(self.bias),
            "loss_at_compute": job.loss,
            "training_mse": mse_loss(
                self.dataset.X, self.dataset.y, self.weights, self.bias
            ),
            "recompute_resolved": resolves_recompute,
            "recompute": self._recompute_snapshot_unlocked(),
        }

    # -------------------------------------------------------------- predict
    def predict_from_window(self, window: List[float]) -> dict:
        if len(window) != len(self.dataset.feature_names):
            raise ValueError(
                f"window must contain {len(self.dataset.feature_names)} amplitudes"
            )
        x = np.asarray(window, dtype=np.float64) - self.dataset.mean_amplitude
        pred = float(x @ self.weights + self.bias + self.dataset.mean_amplitude)
        return {
            "window": [float(v) for v in window],
            "prediction": pred,
            "model_version": self.version,
        }

    async def predict(self, window: Optional[List[float]] = None) -> dict:
        async with self._lock:
            if window is None:
                window = [float(v) for v in self.dataset.last_window]
            result = self.predict_from_window(window)
            if window == [float(v) for v in self.dataset.last_window]:
                result["source"] = "latest_window"
            else:
                result["source"] = "request"
            return result
