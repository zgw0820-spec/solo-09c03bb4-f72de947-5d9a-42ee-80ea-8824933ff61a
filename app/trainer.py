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
import math
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from .data import Batch, Dataset, build_dataset
from .model import mse_gradient, mse_loss
from .stream import SealPlan, plan_seal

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
    max_seal_span: int = 100_000

    def validate(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.default_batch_delay_ms < 0:
            raise ValueError("default_batch_delay_ms must be >= 0")
        if self.claim_lease_ms <= 0:
            raise ValueError("claim_lease_ms must be positive")
        if self.max_seal_span <= 0:
            raise ValueError("max_seal_span must be positive")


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


@dataclass
class SealingState:
    """A cutoff segment that is currently being grouped (lock released)."""

    previous_cutoff: int
    cutoff: int
    started_at: float = field(default_factory=time.time)
    simulate_failure: bool = False
    grouping_delay_ms: int = 0

    def snapshot(self) -> dict:
        return {
            "previous_cutoff": self.previous_cutoff,
            "cutoff": self.cutoff,
            "started_at": self.started_at,
            "simulate_failure": self.simulate_failure,
            "grouping_delay_ms": self.grouping_delay_ms,
            "segment": {
                "start": self.previous_cutoff + 1,
                "end": self.cutoff,
            },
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
        # Built-in batches plus stream batches sealed later.  ``_batches`` is
        # the single source of truth for /batches, /claim, /submit and reset.
        self._batches: List[Batch] = list(self.dataset.batches)
        self._batch_cache: Dict[str, Batch] = {
            b.batch_id: b for b in self._batches
        }
        # ---------------------------------------------------- stream state
        # Readings are kept forever: sealed samples may still be used as lag
        # features by a later segment.
        self._readings: Dict[int, float] = {}
        self._cutoff: int = -1  # last successfully sealed sample number
        self._sealed_ranges: List[Tuple[int, int]] = []
        self._seal_results: Dict[int, dict] = {}
        self._stream_batches: List[str] = []
        self._seal_meta: Dict[str, dict] = {}
        self._sealing: Optional[SealingState] = None
        self._lock = asyncio.Lock()
        self._reset_unlocked()

    # ------------------------------------------------------------------ state
    def _reset_unlocked(self) -> None:
        """Reset training state while keeping sealed stream data.

        Sealed readings and their batches survive ``/admin/reset``: the model
        and every batch's applied/version state start over, so sealed batches
        can be claimed and trained again (the operator's "replay" workflow).
        """

        self.weights = np.zeros(self.dataset.n_features, dtype=np.float64)
        self.bias = 0.0
        self.version = 0
        self.batch_state: Dict[str, BatchState] = {
            b.batch_id: BatchState() for b in self._batches
        }
        self._jobs: Dict[str, Job] = {}
        self._batch_jobs: Dict[str, List[str]] = {
            b.batch_id: [] for b in self._batches
        }
        self._pending: Dict[str, str] = {}  # batch_id -> reserved job id
        self._pending_expiry: Dict[str, float] = {}  # batch_id -> lease deadline
        self._recompute: Optional[RecomputeState] = None
        self._recompute_queue: Deque[str] = deque()
        self._recompute_history: List[dict] = []
        self.batch_delays: Dict[str, int] = {}
        # A seal that was grouping before the reset can no longer commit.
        self._sealing = None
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
            "readings_accepted": 0,
            "readings_rejected": 0,
            "seals_succeeded": 0,
            "seals_failed": 0,
            "seals_advanced_only": 0,
        }
        self._rebuild_training_data_unlocked()

    def _rebuild_training_data_unlocked(self) -> None:
        """Combine built-in samples with every sealed stream batch."""

        xs = [self.dataset.X]
        ys = [self.dataset.y]
        for batch_id in self._stream_batches:
            batch = self._batch_cache[batch_id]
            xs.append(batch.X)
            ys.append(batch.y)
        self._train_X = np.ascontiguousarray(np.concatenate(xs, axis=0))
        self._train_y = np.ascontiguousarray(np.concatenate(ys, axis=0))

    def _log(self, event: str, **fields) -> None:
        self._events.append({"t": time.time(), "event": event, **fields})

    async def reset(self, drop_stream: bool = False) -> dict:
        """Reset model/training state.

        By default sealed readings and stream batches are kept, so their
        batches can be claimed and trained again.  ``drop_stream=True`` also
        wipes the recorder buffer, cutoff and stream batches (demo / tests).
        """

        async with self._lock:
            if drop_stream:
                for batch_id in self._stream_batches:
                    self._batch_cache.pop(batch_id, None)
                self._batches = list(self.dataset.batches)
                self._stream_batches = []
                self._seal_meta = {}
                self._readings = {}
                self._cutoff = -1
                self._sealed_ranges = []
                self._seal_results = {}
            self._reset_unlocked()
            self._log("reset", drop_stream=drop_stream)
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
            "total_batches": len(self._batches),
            "training_mse": mse_loss(
                self._train_X, self._train_y, self.weights, self.bias
            ),
            "stats": dict(self.stats),
        }

    def batch_summary_unlocked(self, batch_id: str) -> dict:
        state = self.batch_state[batch_id]
        expires = self._pending_expiry.get(batch_id)
        summary = {
            "batch_id": batch_id,
            "size": self._batch_cache[batch_id].size,
            "source": "stream" if batch_id in self._stream_batches else "builtin",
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
        seal = self._seal_meta.get(batch_id)
        if seal is not None:
            summary["seal"] = dict(seal)
        return summary

    async def batches(self) -> List[dict]:
        async with self._lock:
            return [
                self.batch_summary_unlocked(b.batch_id)
                for b in self._batches
            ]

    async def state(self) -> dict:
        async with self._lock:
            return {
                "model": self.model_snapshot_unlocked(),
                "batches": [
                    self.batch_summary_unlocked(b.batch_id)
                    for b in self._batches
                ],
                "stream": self._stream_snapshot_unlocked(),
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

    # -------------------------------------------------------------- streaming
    def _stream_snapshot_unlocked(self) -> dict:
        pending_indices = self._pending_indices_unlocked()
        return {
            "cutoff": self._cutoff,
            "sealed_ranges": [list(r) for r in self._sealed_ranges],
            "stored_readings": len(self._readings),
            "pending_segment_readings": len(pending_indices),
            "pending_segment": (
                None
                if not pending_indices
                else {
                    "start": self._cutoff + 1,
                    "end": max(pending_indices),
                    "indices": pending_indices,
                }
            ),
            "sealing": (
                None if self._sealing is None else self._sealing.snapshot()
            ),
            "stream_batches": list(self._stream_batches),
            "seal_results": {
                str(k): v for k, v in sorted(self._seal_results.items())
            },
        }

    def _pending_indices_unlocked(self) -> List[int]:
        return sorted(i for i in self._readings if i > self._cutoff)

    async def stream_status(self) -> dict:
        async with self._lock:
            return self._stream_snapshot_unlocked()

    async def ingest_readings(
        self,
        worker_id: str,
        readings: List[Tuple[int, float]],
        corrections: bool = False,
    ) -> dict:
        """Accept out-of-order readings for the current unsealed segment.

        Readings at or below the last successful cutoff are rejected (sealed).
        While a seal of the segment is being grouped, further readings *within
        that segment* are temporarily rejected, but readings *beyond* the
        cutoff being sealed keep being accepted.  A failed seal re-opens the
        segment, so those readings can be re-sent.
        """

        accepted: List[dict] = []
        rejected: List[dict] = []

        async with self._lock:
            for index, value in readings:
                if index < 0:
                    rejected.append(
                        {"index": index, "reason": "invalid_index"}
                    )
                    self.stats["readings_rejected"] += 1
                    continue
                if not math.isfinite(value):
                    rejected.append(
                        {"index": index, "reason": "invalid_value"}
                    )
                    self.stats["readings_rejected"] += 1
                    continue

                sealing = self._sealing
                if index <= self._cutoff:
                    rejected.append(
                        {
                            "index": index,
                            "reason": "already_sealed",
                            "cutoff": self._cutoff,
                        }
                    )
                    self.stats["readings_rejected"] += 1
                    continue
                if sealing is not None and index <= sealing.cutoff:
                    rejected.append(
                        {
                            "index": index,
                            "reason": "sealing_in_progress",
                            "seal_cutoff": sealing.cutoff,
                            "retry_after_seal": True,
                        }
                    )
                    self.stats["readings_rejected"] += 1
                    continue
                if corrections and index not in self._readings:
                    rejected.append(
                        {
                            "index": index,
                            "reason": "unknown_reading",
                            "hint": "submit a normal reading first",
                        }
                    )
                    self.stats["readings_rejected"] += 1
                    continue

                previous = self._readings.get(index)
                self._readings[index] = float(value)
                self.stats["readings_accepted"] += 1
                accepted.append(
                    {
                        "index": index,
                        "value": float(value),
                        "mode": "correction" if corrections else "reading",
                        "replaced": previous is not None,
                        "previous_value": (
                            None if previous is None else float(previous)
                        ),
                    }
                )

            self._log(
                "readings_ingested",
                worker=worker_id,
                corrections=corrections,
                accepted=len(accepted),
                rejected=len(rejected),
            )
            return {
                "status": "accepted" if accepted else "rejected",
                "accepted": accepted,
                "rejected": rejected,
                "accepted_count": len(accepted),
                "rejected_count": len(rejected),
                "cutoff": self._cutoff,
                "sealing": (
                    None if self._sealing is None else self._sealing.snapshot()
                ),
                "pending_segment_readings": len(
                    self._pending_indices_unlocked()
                ),
            }

    async def seal(
        self,
        cutoff: int,
        simulate_failure: bool = False,
        grouping_delay_ms: int = 0,
    ) -> dict:
        """Group ``(previous_cutoff, cutoff]`` and commit one stream batch.

        The grouping itself runs outside the lock so that readings beyond the
        cutoff, claims and submits keep flowing.  Only on success is the new
        batch appended to the batch list and the cutoff advanced.  Repeated
        requests for an already successful cutoff return the original result.
        """

        if cutoff < 0:
            return {"status": "rejected", "reason": "invalid_cutoff"}
        if grouping_delay_ms < 0:
            return {"status": "rejected", "reason": "negative_delay"}

        async with self._lock:
            previous = self._cutoff
            if cutoff in self._seal_results and cutoff <= previous:
                # Re-sending an already successful cutoff returns the original
                # result unchanged (plus an explicit replay marker).
                self._log("seal_replayed", cutoff=cutoff)
                return {**self._seal_results[cutoff], "replayed": True}
            if cutoff < previous:
                return {
                    "status": "rejected",
                    "reason": "cutoff_moved_backwards",
                    "requested_cutoff": cutoff,
                    "current_cutoff": previous,
                }
            if cutoff == previous:
                return {
                    "status": "rejected",
                    "reason": "cutoff_not_advanced",
                    "current_cutoff": previous,
                }
            if cutoff - previous > self.config.max_seal_span:
                return {
                    "status": "rejected",
                    "reason": "cutoff_span_too_large",
                    "current_cutoff": previous,
                    "requested_cutoff": cutoff,
                    "max_seal_span": self.config.max_seal_span,
                }
            if self._sealing is not None:
                active = self._sealing
                return {
                    "status": "seal_in_progress",
                    "reason": "another_seal_is_grouping",
                    "requested_cutoff": cutoff,
                    "sealing": active.snapshot(),
                }

            readings_snapshot = dict(self._readings)
            mean = float(self.dataset.mean_amplitude)
            state = SealingState(
                previous_cutoff=previous,
                cutoff=cutoff,
                simulate_failure=simulate_failure,
                grouping_delay_ms=int(grouping_delay_ms),
            )
            self._sealing = state
            self._log(
                "seal_started",
                previous_cutoff=previous,
                cutoff=cutoff,
                simulate_failure=simulate_failure,
            )

        # Grouping happens outside the lock; new readings > cutoff are still
        # accepted, and old batches keep being claimed / submitted.
        try:
            if grouping_delay_ms:
                await asyncio.sleep(grouping_delay_ms / 1000.0)
            plan = plan_seal(readings_snapshot, previous, cutoff, mean)
        except Exception as exc:  # never leave the segment stuck sealing
            async with self._lock:
                if self._sealing is state:
                    self._sealing = None
                self.stats["seals_failed"] += 1
                self._log(
                    "seal_failed",
                    previous_cutoff=previous,
                    cutoff=cutoff,
                    reason="grouping_error",
                    error=repr(exc),
                )
                return {
                    "status": "seal_failed",
                    "reason": "grouping_error",
                    "error": repr(exc),
                    "cutoff": self._cutoff,
                    "previous_cutoff": previous,
                    "segment": {"start": previous + 1, "end": cutoff},
                    "batch_created": None,
                    "batches": list(self._stream_batches),
                    "segment_reopened": True,
                }
        if simulate_failure:
            plan = None  # discard the group; cutoff and batches stay put

        async with self._lock:
            if self._sealing is not state:
                self._log(
                    "seal_aborted", cutoff=cutoff, reason="state_reset"
                )
                return {
                    "status": "seal_aborted",
                    "reason": "trainer_state_was_reset",
                    "previous_cutoff": previous,
                    "current_cutoff": self._cutoff,
                }

            if plan is None:
                self._sealing = None
                self.stats["seals_failed"] += 1
                self._log(
                    "seal_failed",
                    previous_cutoff=previous,
                    cutoff=cutoff,
                    reason="simulated_grouping_failure",
                )
                return {
                    "status": "seal_failed",
                    "reason": "simulated_grouping_failure",
                    "cutoff": self._cutoff,
                    "previous_cutoff": previous,
                    "segment": {"start": previous + 1, "end": cutoff},
                    "batch_created": None,
                    "batches": list(self._stream_batches),
                    "segment_reopened": True,
                    "hint": (
                        "the cutoff and batch list are unchanged; the readings "
                        "in this segment are accepted again"
                    ),
                }

            result = self._commit_seal_unlocked(plan)
            return result

    def _commit_seal_unlocked(self, plan: SealPlan) -> dict:
        previous = plan.previous_cutoff
        cutoff = plan.cutoff
        batch_id: Optional[str] = None
        if plan.n_samples:
            batch_id = f"seal-{cutoff:06d}"
            if batch_id in self._batch_cache:
                # Deterministic-id safety net; should not happen because the
                # cutoff is monotonic.
                batch_id = f"seal-{cutoff:06d}-{uuid.uuid4().hex[:6]}"
            batch = Batch(batch_id=batch_id, X=plan.X, y=plan.y)
            self._batches.append(batch)
            self._batch_cache[batch_id] = batch
            self.batch_state[batch_id] = BatchState()
            self._batch_jobs[batch_id] = []
            self._stream_batches.append(batch_id)
            self._seal_meta[batch_id] = {
                "previous_cutoff": previous,
                "cutoff": cutoff,
                "target_sample_numbers": list(plan.targets),
                "skipped": list(plan.skipped),
            }
            self.stats["seals_succeeded"] += 1
        else:
            self.stats["seals_advanced_only"] += 1

        self._cutoff = cutoff
        self._sealed_ranges.append((previous + 1, cutoff))
        self._sealing = None
        if plan.n_samples:
            self._rebuild_training_data_unlocked()

        result = {
            "status": "sealed" if batch_id else "advanced",
            "batch_id": batch_id,
            "batch_size": plan.n_samples,
            "previous_cutoff": previous,
            "cutoff": cutoff,
            "target_sample_numbers": list(plan.targets),
            "skipped": list(plan.skipped),
            "stream_batches": list(self._stream_batches),
            "model_version": self.version,
        }
        self._seal_results[cutoff] = dict(result)
        self._log(
            "seal_committed",
            previous_cutoff=previous,
            cutoff=cutoff,
            batch_id=batch_id,
            batch_size=plan.n_samples,
        )
        return result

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
                self._train_X, self._train_y, self.weights, self.bias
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
