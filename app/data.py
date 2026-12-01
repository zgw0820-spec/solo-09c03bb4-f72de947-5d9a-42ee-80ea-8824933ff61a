"""Built-in synthetic dataset for pump-station vibration prediction.

The signal imitates a vibration-amplitude sensor on a pump unit: a slow load
cycle, a faster blade-pass component and a small amount of measurement noise.
The learning task is one-step-ahead regression

    amp[t] ~= mean + bias + w @ (amp[t-1], amp[t-2], amp[t-3] - mean)

so the model predicts the *next* vibration amplitude from the previous three
samples.  Everything is generated deterministically, no external files are
needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

FEATURE_NAMES: Tuple[str, ...] = ("amp_lag1", "amp_lag2", "amp_lag3")
WINDOW = len(FEATURE_NAMES)

N_SAMPLES = 360
N_BATCHES = 36
SEED = 20240607


@dataclass(frozen=True)
class Batch:
    """One mini-batch of the built-in dataset (features already centred)."""

    batch_id: str
    X: np.ndarray
    y: np.ndarray

    @property
    def size(self) -> int:
        return int(self.X.shape[0])


@dataclass(frozen=True)
class Dataset:
    batches: Tuple[Batch, ...]
    X: np.ndarray
    y: np.ndarray
    mean_amplitude: float
    last_window: np.ndarray
    amplitude: np.ndarray
    feature_names: Tuple[str, ...] = FEATURE_NAMES

    @property
    def n_features(self) -> int:
        return len(self.feature_names)


def generate_amplitude(n_samples: int = N_SAMPLES, seed: int = SEED) -> np.ndarray:
    """Return a deterministic synthetic vibration-amplitude series."""

    t = np.arange(n_samples, dtype=np.float64)
    rng = np.random.default_rng(seed)
    amplitude = (
        1.0
        + 0.22 * np.sin(2.0 * np.pi * t / 48.0)
        + 0.10 * np.sin(2.0 * np.pi * t / 11.0 + 0.4)
        + 0.06 * np.sin(2.0 * np.pi * t / 4.7 + 1.1)
        + 0.05 * rng.standard_normal(n_samples)
    )
    return amplitude


def build_dataset(
    n_samples: int = N_SAMPLES,
    n_batches: int = N_BATCHES,
    seed: int = SEED,
) -> Dataset:
    """Build the lagged regression samples and split them into batches."""

    if n_samples <= WINDOW + 1:
        raise ValueError("n_samples must be larger than the lag window")
    if n_batches < 1:
        raise ValueError("n_batches must be positive")

    amplitude = generate_amplitude(n_samples=n_samples, seed=seed)
    idx = np.arange(WINDOW, n_samples)
    X_raw = np.stack([amplitude[idx - lag] for lag in range(1, WINDOW + 1)], axis=1)
    y_raw = amplitude[idx]

    mean_amplitude = float(np.mean(amplitude))
    X = X_raw - mean_amplitude
    y = y_raw - mean_amplitude

    batches = []
    for i, chunk in enumerate(np.array_split(np.arange(X.shape[0]), n_batches)):
        batches.append(
            Batch(
                batch_id=f"batch-{i:03d}",
                X=np.ascontiguousarray(X[chunk]),
                y=np.ascontiguousarray(y[chunk]),
            )
        )

    return Dataset(
        batches=tuple(batches),
        X=X,
        y=y,
        mean_amplitude=mean_amplitude,
        last_window=np.ascontiguousarray(amplitude[-WINDOW:]),
        amplitude=amplitude,
    )
