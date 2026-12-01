"""Demo: recorder back-fills readings, the operator seals cutoff segments.

Run against a live service (default http://localhost:8000):

    python demo/streaming_demo.py

Scenario
--------
1. Segment 0..11 arrives out of order; sample 5 is late, then corrected.
   Sealing cutoff 11 uses every unsealed reading up to 11; targets 3..11
   become one batch (target 11's lags reach back over the previous cutoff).
2. A segment with no complete sample: cutoff advances without a batch.
3. A failed seal: cutoff and batch list are unchanged, the segment re-opens,
   the missing reading is back-filled and the retry succeeds.
4. Sealed batches are claimed / submitted like any other batch; after
   /admin/reset they can be claimed again.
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


async def readings(client, pairs, corrections=False):
    return await call(
        client,
        "POST",
        "/readings",
        json={
            "worker_id": "recorder-1",
            "corrections": corrections,
            "readings": [{"index": i, "value": v} for i, v in pairs],
        },
    )


async def seal(client, cutoff, **kw):
    return await call(client, "POST", "/seal", json={"cutoff": cutoff, **kw})


async def train(client, batch_id):
    for _ in range(100):
        claim = await call(
            client,
            "POST",
            "/claim",
            json={"worker_id": "worker-1", "batch_id": batch_id},
        )
        if claim["status"] != "claimed":
            return claim
        result = await call(
            client,
            "POST",
            "/submit",
            json={"worker_id": "worker-1", "job_id": claim["job_id"]},
        )
        if result["status"] in ("applied", "already_applied"):
            return result
        await asyncio.sleep(0.02)
    raise RuntimeError(f"{batch_id} did not converge")


async def main() -> None:
    async with httpx.AsyncClient(timeout=30.0) as client:
        # Full reset for a reproducible run; a plain reset keeps sealed data.
        await call(client, "POST", "/admin/reset", json={"drop_stream": True})
        show("initial stream state", await call(client, "GET", "/stream"))

        # --- 1. out-of-order back-fill in the first segment ---------------
        first = [(i, 1.0 + 0.02 * i) for i in range(0, 12) if i not in (5, 9)]
        show("segment 0..11 arrives out of order (5 and 9 late)",
             (await readings(client, first))["accepted_count"])
        show("late reading 5", await readings(client, [(5, 1.10)]))
        show("correction for 5", await readings(client, [(5, 1.11)],
                                                corrections=True))
        show("late reading 9", await readings(client, [(9, 1.18)]))
        show("seal cutoff 11", await seal(client, 11))

        # --- 2. a segment with no complete target -------------------------
        show("only sample 13 arrives (12 missing, so 13 has no lags)",
             await readings(client, [(13, 1.26)]))
        show("seal cutoff 13 (no complete sample -> cutoff only)",
             await seal(client, 13))

        # --- 3. failed seal keeps cutoff and batch list -------------------
        show("segment 14..18 without sample 16",
             await readings(client, [(14, 1.28), (15, 1.30),
                                     (17, 1.34), (18, 1.36)]))
        failed = await seal(client, 18, simulate_failure=True)
        show("seal cutoff 18 simulated grouping failure", failed)
        show("back-fill 16 while re-opened", await readings(client, [(16, 1.32)]))
        show("retry seal cutoff 18", await seal(client, 18))

        # --- 4. sealed batches train like built-in batches ----------------
        batches = (await call(client, "GET", "/batches"))["batches"]
        stream_batches = [b for b in batches if b["source"] == "stream"]
        show("sealed stream batches", stream_batches)
        for b in stream_batches:
            r = await train(client, b["batch_id"])
            print(f"trained {b['batch_id']}: {r['status']} "
                  f"step {r.get('update_step')}")

        show("replay a successful seal", await seal(client, 18))
        show("reading in a sealed segment is refused",
             await readings(client, [(5, 9.99)]))

        await call(client, "POST", "/admin/reset")
        show("after reset, sealed batches are claimable again",
             await call(client, "POST", "/claim",
                        json={"worker_id": "worker-1",
                              "batch_id": stream_batches[0]["batch_id"]}))
        show("final model", await call(client, "GET", "/model"))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except httpx.ConnectError:
        print(f"Could not reach {BASE}. Start the service first "
              f"(docker compose up --build).", file=sys.stderr)
        sys.exit(1)
