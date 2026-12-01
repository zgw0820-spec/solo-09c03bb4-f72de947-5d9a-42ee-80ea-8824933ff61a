"""Demo: two workers training asynchronously, then inspect the model.

Run against a live service (default http://localhost:8000):

    python demo/demo.py

The scenario deliberately introduces latency on one batch so a stale gradient
is produced; the service then rejects it and drives a recompute.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

import httpx

BASE = os.getenv("PUMP_API", "http://localhost:8000")


def show(title: str, payload) -> None:
    print(f"\n=== {title} ===")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


async def call(client: httpx.AsyncClient, method: str, path: str, **kw):
    resp = await client.request(method, f"{BASE}{path}", **kw)
    resp.raise_for_status()
    return resp.json()


async def train_batch(client, worker: str, batch_id: str) -> dict:
    """Claim -> submit, retrying while a recompute blocks progress.

    A deferred job stays reserved for the batch, so it is retried by repeated
    ``/submit`` calls; the claim lease only expires if we abandon it.
    """
    for _ in range(200):
        claim = await call(
            client, "POST", "/claim",
            json={"worker_id": worker, "batch_id": batch_id},
        )
        if claim["status"] == "already_applied":
            return claim
        if claim["status"] in ("deferred", "already_pending"):
            await asyncio.sleep(0.02)
            continue
        if claim["status"] != "claimed":
            raise RuntimeError(claim)
        job_id = claim["job_id"]
        for _ in range(200):
            result = await call(
                client, "POST", "/submit",
                json={"worker_id": worker, "job_id": job_id},
            )
            if result["status"] == "applied":
                return result
            if result["status"] == "already_applied":
                return result
            if result["status"] in ("deferred", "recompute_required"):
                await asyncio.sleep(0.02)
                continue
            break  # superseded: fall back to a fresh claim
    raise RuntimeError(f"batch {batch_id} did not converge")


async def main() -> None:
    async with httpx.AsyncClient(timeout=30.0) as client:
        # drop_stream keeps this scenario independent of any earlier seals.
        await call(client, "POST", "/admin/reset", json={"drop_stream": True})
        show("dataset", await call(client, "GET", "/dataset/info"))
        show("initial model", await call(client, "GET", "/model"))

        # --- Part 1: a deliberately stale gradient -------------------------
        # Worker A starts a slow computation on batch-000 at the initial
        # weights.  Worker B races ahead and completes two quick batches.
        slow = await call(
            client, "POST", "/claim",
            json={"worker_id": "worker-A", "batch_id": "batch-000",
                  "delay_ms": 250},
        )
        for bid in ("batch-001", "batch-002"):
            c = await call(
                client, "POST", "/claim",
                json={"worker_id": "worker-B", "batch_id": bid},
            )
            r = await call(
                client, "POST", "/submit",
                json={"worker_id": "worker-B", "job_id": c["job_id"]},
            )
            print(f"worker-B applied {bid}: step {r['update_step']}, "
                  f"computed at v{r['computed_version']}")
        stale = await call(
            client, "POST", "/submit",
            json={"worker_id": "worker-A", "job_id": slow["job_id"]},
        )
        show("worker-A submit (stale by 2 -> recompute required)", {
            "status": stale["status"],
            "stale_steps": stale.get("stale_steps"),
            "recompute": stale.get("recompute", {}).get("active"),
        })

        # --- Part 2: recompute takes precedence ------------------------------
        # B may still land one step, then submits are deferred until A's
        # recompute is applied.
        c = await call(
            client, "POST", "/claim",
            json={"worker_id": "worker-B", "batch_id": "batch-003"},
        )
        r = await call(
            client, "POST", "/submit",
            json={"worker_id": "worker-B", "job_id": c["job_id"]},
        )
        print(f"worker-B during recompute: {r['status']}"
              + (f" (step {r['update_step']})" if r["status"] == "applied" else ""))

        c2 = await call(
            client, "POST", "/claim",
            json={"worker_id": "worker-B", "batch_id": "batch-004"},
        )
        r2 = await call(
            client, "POST", "/submit",
            json={"worker_id": "worker-B", "job_id": c2["job_id"]},
        )
        print(f"worker-B second attempt: {r2['status']} ({r2.get('reason')})")

        rec = await call(
            client, "POST", "/claim",
            json={"worker_id": "worker-A", "batch_id": "batch-000",
                  "phase": "recompute"},
        )
        rr = await call(
            client, "POST", "/submit",
            json={"worker_id": "worker-A", "job_id": rec["job_id"]},
        )
        show("recompute applied", {
            "computed_version": rr["computed_version"],
            "update_step": rr["update_step"],
            "batch_index": (await call(
                client, "GET", "/batches/batch-000"))["index"],
        })

        # The deferred job from B can now be applied.
        r2b = await call(
            client, "POST", "/submit",
            json={"worker_id": "worker-B", "job_id": c2["job_id"]},
        )
        print(f"worker-B deferred job after recompute: {r2b['status']} "
              f"(step {r2b.get('update_step')}, stale={r2b.get('stale_steps')})")

        # --- Part 3: idempotent resubmission --------------------------------
        again = await call(
            client, "POST", "/submit",
            json={"worker_id": "worker-B", "job_id": c2["job_id"]},
        )
        show("resubmit an already-applied job", {
            "status": again["status"],
            "repeated": again.get("repeated"),
            "update_step": again.get("update_step"),
        })

        # --- Part 4: finish remaining batches with two workers -------------
        remaining = [f"batch-{i:03d}" for i in range(5, 36)]
        split = len(remaining) // 2
        await asyncio.gather(
            *(train_batch(client, "worker-A", b) for b in remaining[:split]),
            *(train_batch(client, "worker-B", b) for b in remaining[split:]),
        )

        show("final model", await call(client, "GET", "/model"))
        show("prediction", await call(client, "POST", "/predict", json={}))
        batches = (await call(client, "GET", "/batches"))["batches"]
        show("per-batch computed vs update step", [
            {
                "batch": b["batch_id"],
                "computed_version": b["computed_version"],
                "update_step": b["update_step"],
                "applied": b["applied"],
            }
            for b in batches
        ])


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except httpx.ConnectError:
        print(f"Could not reach {BASE}. Start the service first "
              f"(docker compose up --build).", file=sys.stderr)
        sys.exit(1)
