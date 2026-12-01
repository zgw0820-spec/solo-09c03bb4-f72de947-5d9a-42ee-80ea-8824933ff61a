"""FastAPI entry point for the pump-station vibration training service."""

from __future__ import annotations

import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .data import N_BATCHES, N_SAMPLES, SEED
from .trainer import (
    MAX_RECOMPUTE_ALLOWANCE,
    MAX_STALENESS,
    BatchNotFound,
    Trainer,
    TrainerConfig,
)

CONFIG = TrainerConfig(
    learning_rate=float(os.getenv("TRAIN_LR", "0.1")),
    default_batch_delay_ms=int(os.getenv("TRAIN_DEFAULT_DELAY_MS", "0")),
    n_samples=int(os.getenv("TRAIN_N_SAMPLES", str(N_SAMPLES))),
    n_batches=int(os.getenv("TRAIN_N_BATCHES", str(N_BATCHES))),
    seed=int(os.getenv("TRAIN_SEED", str(SEED))),
    claim_lease_ms=int(os.getenv("TRAIN_CLAIM_LEASE_MS", "5000")),
    max_seal_span=int(os.getenv("TRAIN_MAX_SEAL_SPAN", "100000")),
)

trainer = Trainer(CONFIG)

app = FastAPI(
    title="Pump-Station Vibration Predictor",
    version="1.0.0",
    description=(
        "Two-worker asynchronous linear-regression training with bounded "
        "staleness and synchronous recompute of stale batches."
    ),
)


# --------------------------------------------------------------------- models
class ClaimRequest(BaseModel):
    worker_id: str = Field(..., min_length=1, description="Worker identifier")
    batch_id: str = Field(..., min_length=1, description="Batch to compute")
    delay_ms: Optional[int] = Field(
        None, ge=0, description="Override simulated compute delay for this claim"
    )
    phase: str = Field(
        "auto",
        description="auto | normal | recompute. 'auto' picks recompute if the "
        "batch currently owns the active recompute job.",
    )


class SubmitRequest(BaseModel):
    worker_id: str = Field(..., min_length=1)
    job_id: str = Field(..., min_length=1)


class DelayRequest(BaseModel):
    delay_ms: int = Field(..., ge=0, description="Simulated compute delay")


class PredictRequest(BaseModel):
    window: Optional[List[float]] = Field(
        None, description="Last 3 amplitudes; omit to use the dataset tail"
    )


class ReadingItem(BaseModel):
    index: int = Field(
        ..., description="Zero-based sample number of this amplitude reading"
    )
    value: float = Field(..., description="Amplitude reading")


class IngestRequest(BaseModel):
    worker_id: str = Field(..., min_length=1, description="Recorder/operator id")
    readings: List[ReadingItem] = Field(
        ..., min_length=1, description="Readings, any order within the segment"
    )
    corrections: bool = Field(
        False,
        description=(
            "Treat readings as corrections: the index must already exist in "
            "the current unsealed segment"
        ),
    )


class SealRequest(BaseModel):
    cutoff: int = Field(
        ..., ge=0, description="Sample number to advance the cutoff to"
    )
    simulate_failure: bool = Field(
        False,
        description=(
            "Testing hook: make grouping fail so the cutoff and batch list "
            "stay unchanged and the segment is re-opened"
        ),
    )
    grouping_delay_ms: int = Field(
        0,
        ge=0,
        description="Grouping delay; readings beyond the cutoff keep arriving",
    )


# --------------------------------------------------------------------- routes
@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/config")
async def config() -> dict:
    return {
        "learning_rate": CONFIG.learning_rate,
        "default_batch_delay_ms": CONFIG.default_batch_delay_ms,
        "n_samples": CONFIG.n_samples,
        "n_batches": CONFIG.n_batches,
        "seed": CONFIG.seed,
        "claim_lease_ms": CONFIG.claim_lease_ms,
        "max_seal_span": CONFIG.max_seal_span,
        "max_staleness": MAX_STALENESS,
        "max_recompute_allowance": MAX_RECOMPUTE_ALLOWANCE,
    }


@app.get("/dataset/info")
async def dataset_info() -> dict:
    ds = trainer.dataset
    stream = await trainer.stream_status()
    return {
        "n_samples": int(len(ds.amplitude)),
        "n_batches": len(ds.batches),
        "feature_names": list(ds.feature_names),
        "window": len(ds.feature_names),
        "mean_amplitude": float(ds.mean_amplitude),
        "batch_sizes": [b.size for b in ds.batches],
        "last_window": [float(v) for v in ds.last_window],
        "preview_amplitude": [float(v) for v in ds.amplitude[:12]],
        "stream_batches": len(stream["stream_batches"]),
        "stream_cutoff": stream["cutoff"],
    }


@app.post("/claim")
async def claim(req: ClaimRequest) -> dict:
    result = await trainer.claim(
        worker_id=req.worker_id,
        batch_id=req.batch_id,
        delay_ms=req.delay_ms,
        phase=req.phase,
    )
    if result["status"] == "rejected" and result.get("reason") == "unknown_batch":
        raise HTTPException(status_code=404, detail=result)
    return result


@app.post("/submit")
async def submit(req: SubmitRequest) -> dict:
    result = await trainer.submit(worker_id=req.worker_id, job_id=req.job_id)
    if result["status"] == "rejected" and result.get("reason") == "unknown_job":
        raise HTTPException(status_code=404, detail=result)
    return result


@app.get("/model")
async def model() -> dict:
    return await trainer.model_snapshot()


@app.get("/batches")
async def batches() -> dict:
    return {"batches": await trainer.batches()}


@app.get("/batches/{batch_id}")
async def batch_detail(batch_id: str) -> dict:
    try:
        return await trainer.batch_detail(batch_id)
    except BatchNotFound:
        raise HTTPException(status_code=404, detail=f"unknown batch {batch_id}")


@app.post("/batches/{batch_id}/delay")
async def set_delay(batch_id: str, req: DelayRequest) -> dict:
    try:
        return await trainer.set_batch_delay(batch_id, req.delay_ms)
    except BatchNotFound:
        raise HTTPException(status_code=404, detail=f"unknown batch {batch_id}")


@app.get("/delays")
async def delays() -> dict:
    return {"delays": await trainer.batch_delays_snapshot()}


@app.get("/state")
async def state() -> dict:
    return await trainer.state()


@app.get("/recompute")
async def recompute() -> dict:
    return await trainer.recompute_status()


@app.get("/events")
async def events(limit: int = Query(100, ge=1, le=400)) -> dict:
    return {"events": await trainer.events(limit)}


@app.post("/readings")
async def ingest_readings(req: IngestRequest) -> dict:
    pairs = [(item.index, item.value) for item in req.readings]
    return await trainer.ingest_readings(
        worker_id=req.worker_id, readings=pairs, corrections=req.corrections
    )


@app.get("/stream")
async def stream() -> dict:
    return await trainer.stream_status()


@app.post("/seal")
async def seal(req: SealRequest) -> dict:
    return await trainer.seal(
        cutoff=req.cutoff,
        simulate_failure=req.simulate_failure,
        grouping_delay_ms=req.grouping_delay_ms,
    )


@app.post("/predict")
async def predict(req: PredictRequest) -> dict:
    try:
        return await trainer.predict(req.window)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


class ResetRequest(BaseModel):
    drop_stream: bool = Field(
        False,
        description=(
            "Also drop stored readings, the cutoff and stream batches. "
            "Default keeps them so sealed batches can be trained again."
        ),
    )


@app.post("/admin/reset")
async def reset(req: Optional[ResetRequest] = None) -> dict:
    # Optional body keeps the old bare POST working.
    return await trainer.reset(drop_stream=bool(req and req.drop_stream))
