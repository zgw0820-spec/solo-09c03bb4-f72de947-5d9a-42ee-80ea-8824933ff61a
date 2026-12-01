import asyncio

import numpy as np
import pytest

from app.data import build_dataset
from app.model import mse_gradient, mse_loss
from app.trainer import MAX_STALENESS, Trainer, TrainerConfig


def run(coro):
    return asyncio.run(coro)


@pytest.fixture()
def trainer():
    return Trainer(TrainerConfig(n_batches=8, learning_rate=0.1))


def test_dataset_is_deterministic_and_complete():
    a = build_dataset()
    b = build_dataset()
    assert np.array_equal(a.X, b.X)
    assert np.array_equal(a.y, b.y)
    assert len(a.batches) == 36
    assert sum(bt.size for bt in a.batches) == a.X.shape[0]
    assert a.X.shape[1] == 3


def test_gradient_matches_finite_difference():
    ds = build_dataset()
    rng = np.random.default_rng(0)
    w = rng.standard_normal(ds.n_features)
    b = 0.3
    gw, gb = mse_gradient(ds.X, ds.y, w, b)
    eps = 1e-6
    for i in range(ds.n_features):
        wp = w.copy()
        wp[i] += eps
        num = (mse_loss(ds.X, ds.y, wp, b) - mse_loss(ds.X, ds.y, w, b)) / eps
        assert abs(num - gw[i]) < 1e-6
    num_b = (
        mse_loss(ds.X, ds.y, w, b + eps) - mse_loss(ds.X, ds.y, w, b)
    ) / eps
    assert abs(num_b - gb) < 1e-6


def test_fresh_claim_applies_at_current_version(trainer):
    async def go():
        c = await trainer.claim("A", "batch-000")
        r = await trainer.submit("A", c["job_id"])
        assert r["status"] == "applied"
        assert r["stale_steps"] == 0
        assert r["update_step"] == 1
        b = await trainer.batch_detail("batch-000")
        assert b["computed_version"] == 0
        assert b["update_step"] == 1
        assert b["applications"] == 1

    run(go())


def test_one_step_behind_is_accepted(trainer):
    async def go():
        a = await trainer.claim("A", "batch-000", delay_ms=20)
        b = await trainer.claim("B", "batch-001")
        assert (await trainer.submit("B", b["job_id"]))["update_step"] == 1
        r = await trainer.submit("A", a["job_id"])
        assert r["status"] == "applied"
        assert r["stale_steps"] == 1
        assert r["update_step"] == 2

    run(go())


def test_two_steps_behind_forces_recompute(trainer):
    async def go():
        a = await trainer.claim("A", "batch-000", delay_ms=30)
        for bid in ("batch-001", "batch-002"):
            c = await trainer.claim("B", bid)
            await trainer.submit("B", c["job_id"])
        r = await trainer.submit("A", a["job_id"])
        assert r["status"] == "recompute_required"
        assert r["stale_steps"] == 2 > MAX_STALENESS
        assert (await trainer.recompute_status())["active"]["batch_id"] == "batch-000"
        # batch was not updated
        assert (await trainer.batch_detail("batch-000"))["applied"] is False

    run(go())


def test_recompute_allows_one_other_update_then_blocks(trainer):
    async def go():
        a = await trainer.claim("A", "batch-000", delay_ms=30)
        for bid in ("batch-001", "batch-002"):
            c = await trainer.claim("B", bid)
            await trainer.submit("B", c["job_id"])
        await trainer.submit("A", a["job_id"])  # schedules recompute @ v2

        b1 = await trainer.claim("B", "batch-003")
        r1 = await trainer.submit("B", b1["job_id"])
        assert r1["status"] == "applied"

        b2 = await trainer.claim("B", "batch-004")
        r2 = await trainer.submit("B", b2["job_id"])
        assert r2["status"] == "deferred"
        assert r2["reason"] == "waiting_for_recompute"

        rec = await trainer.claim("A", "batch-000", phase="recompute")
        rr = await trainer.submit("A", rec["job_id"])
        assert rr["status"] == "applied"
        assert rr["recompute_resolved"] is True
        assert (await trainer.recompute_status())["active"] is None

        r2b = await trainer.submit("B", b2["job_id"])
        assert r2b["status"] == "applied"

    run(go())


def test_batch_updates_only_once(trainer):
    async def go():
        c = await trainer.claim("A", "batch-000")
        first = await trainer.submit("A", c["job_id"])
        again = await trainer.submit("A", c["job_id"])
        assert again["status"] == "already_applied"
        assert again["update_step"] == first["update_step"]
        assert again["repeated"] is True
        c2 = await trainer.claim("A", "batch-000")
        assert c2["status"] == "already_applied"
        assert c2["update_step"] == first["update_step"]
        detail = await trainer.batch_detail("batch-000")
        assert detail["applications"] == 1
        assert (await trainer.model_snapshot())["version"] == 1

    run(go())


def test_pending_batch_is_not_reclaimed(trainer):
    async def go():
        c = await trainer.claim("A", "batch-000")
        c2 = await trainer.claim("B", "batch-000")
        assert c2["status"] == "already_pending"
        assert c2["pending_job_id"] == c["job_id"]

    run(go())


def test_claim_lease_expires_and_allows_reclaim():
    trainer = Trainer(
        TrainerConfig(n_batches=4, learning_rate=0.1, claim_lease_ms=40)
    )

    async def go():
        a = await trainer.claim("A", "batch-000")
        assert a["lease_active"] is True
        blocked = await trainer.claim("B", "batch-000")
        assert blocked["status"] == "already_pending"
        await asyncio.sleep(0.06)
        b = await trainer.claim("B", "batch-000")
        assert b["status"] == "claimed"
        assert b["lease_active"] is True
        # The abandoned job can no longer be applied.
        stale = await trainer.submit("A", a["job_id"])
        assert stale["status"] == "superseded"
        applied = await trainer.submit("B", b["job_id"])
        assert applied["status"] == "applied"
        assert (await trainer.model_snapshot())["stats"]["leases_expired"] == 1

    run(go())


def test_recompute_claimed_before_allowance_still_applies(trainer):
    """With a one-step allowance, a recompute job is at most one step behind."""

    async def go():
        a = await trainer.claim("A", "batch-000", delay_ms=30)
        for bid in ("batch-001", "batch-002"):
            c = await trainer.claim("B", bid)
            await trainer.submit("B", c["job_id"])
        await trainer.submit("A", a["job_id"])  # schedules recompute @ v2

        # Claim the recompute at v2, then let B use the single allowance.
        rec = await trainer.claim("A", "batch-000", phase="recompute", delay_ms=30)
        b1 = await trainer.claim("B", "batch-003")
        await trainer.submit("B", b1["job_id"])
        r = await trainer.submit("A", rec["job_id"])
        assert r["status"] == "applied"
        assert r["computed_version"] == 2
        assert r["stale_steps"] == 1
        assert r["recompute_resolved"] is True
        assert (await trainer.recompute_status())["active"] is None

    run(go())


def test_normal_claim_on_active_recompute_is_deferred(trainer):
    async def go():
        a = await trainer.claim("A", "batch-000", delay_ms=20)
        for bid in ("batch-001", "batch-002"):
            c = await trainer.claim("B", bid)
            await trainer.submit("B", c["job_id"])
        await trainer.submit("A", a["job_id"])
        c = await trainer.claim("A", "batch-000", phase="normal")
        assert c["status"] == "deferred"

    run(go())


def test_recompute_claim_supersedes_inflight_normal_job(trainer):
    async def go():
        a = await trainer.claim("A", "batch-000", delay_ms=20)
        for bid in ("batch-001", "batch-002"):
            c = await trainer.claim("B", bid)
            await trainer.submit("B", c["job_id"])
        await trainer.submit("A", a["job_id"])  # recompute pending for batch-000

        inflight = await trainer.claim(
            "A", "batch-000", delay_ms=40, phase="recompute"
        )
        assert inflight["status"] == "claimed"
        # The stale normal job (scheduled for recompute) yielded its slot.
        stale = await trainer.submit("A", a["job_id"])
        assert stale["status"] == "superseded"

        rr = await trainer.submit("A", inflight["job_id"])
        assert rr["status"] == "applied"
        assert rr["recompute_resolved"] is True

    run(go())


def test_two_workers_full_protocol_converges(trainer):
    async def go():
        initial = (await trainer.model_snapshot())["training_mse"]
        worker_batches = {
            "A": [f"batch-{i:03d}" for i in range(0, 4)],
            "B": [f"batch-{i:03d}" for i in range(4, 8)],
        }

        async def worker(name):
            for bid in worker_batches[name]:
                while True:
                    c = await trainer.claim(name, bid, delay_ms=1)
                    if c["status"] == "already_applied":
                        break
                    assert c["status"] == "claimed", c
                    r = await trainer.submit(name, c["job_id"])
                    if r["status"] == "applied":
                        break
                    if r["status"] == "recompute_required":
                        await asyncio.sleep(0.002)
                        continue
                    if r["status"] == "deferred":
                        await asyncio.sleep(0.002)
                        continue
                    raise AssertionError(r)

        await asyncio.gather(worker("A"), worker("B"))
        snap = await trainer.model_snapshot()
        assert snap["applied_batches"] == 8
        assert snap["version"] == 8
        assert snap["training_mse"] < initial

    run(go())
