"""Run two real worker processes (separate HTTP clients + event loops).

Unlike ``demo.py`` this uses OS-level concurrency: two asyncio loops in two
processes hammering the same service, which is what "two CPU workers" means in
practice.  Each worker owns a disjoint slice of the batches and retries on
deferrals/stale rejections.

    python demo/two_workers.py
"""

from __future__ import annotations

import asyncio
import os
import sys

import httpx

BASE = os.getenv("PUMP_API", "http://localhost:8000")


async def train_one(client: httpx.AsyncClient, worker: str, batch: str) -> dict:
    for _ in range(400):
        claim = (
            await client.post(
                f"{BASE}/claim", json={"worker_id": worker, "batch_id": batch}
            )
        ).json()
        status = claim["status"]
        if status == "already_applied":
            return claim
        if status in ("deferred", "already_pending"):
            await asyncio.sleep(0.01)
            continue
        if status != "claimed":
            raise RuntimeError(claim)
        for _ in range(400):
            res = (
                await client.post(
                    f"{BASE}/submit",
                    json={"worker_id": worker, "job_id": claim["job_id"]},
                )
            ).json()
            if res["status"] in ("applied", "already_applied"):
                return res
            if res["status"] in ("deferred", "recompute_required"):
                await asyncio.sleep(0.01)
                continue
            break  # superseded -> claim again
    raise RuntimeError(f"{batch} did not converge on {worker}")


async def run_worker(worker: str, batches: list[str]) -> list[dict]:
    async with httpx.AsyncClient(timeout=60.0) as client:
        return [await train_one(client, worker, b) for b in batches]


async def main() -> None:
    async with httpx.AsyncClient(timeout=60.0) as client:
        await client.post(f"{BASE}/admin/reset")
        batches = [f"batch-{i:03d}" for i in range(36)]
        half = len(batches) // 2
        results = await asyncio.gather(
            run_worker("worker-A", batches[:half]),
            run_worker("worker-B", batches[half:]),
        )
        applied = sum(len(r) for r in results)
        state = (await client.get(f"{BASE}/state")).json()
        model = state["model"]
        print(f"applied results: {applied}")
        print(f"model version:   {model['version']}")
        print(f"training MSE:    {model['training_mse']:.6f}")
        print(f"stats:           {model['stats']}")
        predict = (await client.post(f"{BASE}/predict", json={})).json()
        print(f"next amplitude:  {predict['prediction']:.4f}")
        missing = [b["batch_id"] for b in state["batches"] if not b["applied"]]
        if missing:
            print(f"FAILED, unapplied: {missing}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
