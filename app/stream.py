"""Sealing streamed amplitude readings into one training batch.

The recorder uploads a single-channel amplitude signal whose sample numbers
start at 0.  Samples may be back-filled out of order and corrected until the
operator seals a *cutoff* sample number.  A seal turns every target sample in
``(previous_cutoff, cutoff]`` whose own reading and three lag readings exist
into one regression sample:

    features = (amp[t-1], amp[t-2], amp[t-3]) - mean
    label    = amp[t] - mean

The lag window may reach back across the previous cutoff (already sealed
readings stay usable as features).  All samples of one seal form exactly one
batch, in ascending target order, using the same feature order and centring
rule as the built-in dataset.

This module is deliberately free of locking / HTTP logic so the grouping rule
can be tested on its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Mapping, Tuple

import numpy as np

from .data import WINDOW


@dataclass(frozen=True)
class SealPlan:
    """Result of grouping one cutoff segment (not yet committed)."""

    targets: Tuple[int, ...]
    skipped: Tuple[dict, ...]
    X: np.ndarray
    y: np.ndarray
    previous_cutoff: int
    cutoff: int

    @property
    def n_samples(self) -> int:
        return len(self.targets)


def plan_seal(
    readings: Mapping[int, float],
    previous_cutoff: int,
    cutoff: int,
    mean_amplitude: float,
) -> SealPlan:
    """Group readings in ``(previous_cutoff, cutoff]`` into regression rows.

    A target ``t`` becomes a sample only when readings for ``t``, ``t-1``,
    ``t-2`` and ``t-3`` are all present.  Targets are emitted in ascending
    order; gaps are reported in ``skipped`` with the reason and missing
    sample numbers.  The returned arrays are empty when no target qualifies
    (the caller still advances the cutoff, but creates no batch).
    """

    if cutoff <= previous_cutoff:
        raise ValueError("cutoff must be greater than previous_cutoff")
    if not np.isfinite(mean_amplitude):
        raise ValueError("mean_amplitude must be finite")

    targets: List[int] = []
    skipped: List[dict] = []
    rows: List[List[float]] = []

    for target in range(previous_cutoff + 1, cutoff + 1):
        lag_indices = tuple(target - lag for lag in range(1, WINDOW + 1))
        if target < WINDOW:
            skipped.append(
                {
                    "index": target,
                    "reason": "insufficient_history",
                    "missing": [],
                }
            )
            continue
        if target not in readings:
            skipped.append(
                {
                    "index": target,
                    "reason": "target_reading_missing",
                    "missing": [target],
                }
            )
            continue
        missing = [i for i in lag_indices if i not in readings]
        if missing:
            skipped.append(
                {
                    "index": target,
                    "reason": "lag_reading_missing",
                    "missing": missing,
                }
            )
            continue
        targets.append(target)
        rows.append([float(readings[i]) for i in lag_indices])

    if rows:
        X = np.asarray(rows, dtype=np.float64) - float(mean_amplitude)
        y = (
            np.asarray([float(readings[t]) for t in targets], dtype=np.float64)
            - float(mean_amplitude)
        )
    else:
        X = np.empty((0, WINDOW), dtype=np.float64)
        y = np.empty((0,), dtype=np.float64)

    return SealPlan(
        targets=tuple(targets),
        skipped=tuple(skipped),
        X=np.ascontiguousarray(X),
        y=np.ascontiguousarray(y),
        previous_cutoff=previous_cutoff,
        cutoff=cutoff,
    )
