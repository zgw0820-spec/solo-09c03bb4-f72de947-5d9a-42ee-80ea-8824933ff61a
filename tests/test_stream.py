import asyncio

import numpy as np
import pytest

from app.stream import plan_seal
from app.trainer import Trainer, TrainerConfig


def run(coro):
    return asyncio.run(coro)


@pytest.fixture()
def trainer():
    # n_samples/n_batches only describe the built-in dataset here.
    return Trainer(TrainerConfig(n_batches=2, learning_rate=0.1))


def ingest(trainer, pairs, worker="rec", corrections=False):
    return run(trainer.ingest_readings(worker, pairs, corrections=corrections))


def seal(trainer, cutoff, **kw):
    return run(trainer.seal(cutoff, **kw))


def readings_for(indices, base=1.0):
    return [(i, base + 0.01 * i) for i in indices]


# --------------------------------------------------------------- grouping
def test_plan_requires_target_and_all_three_lags():
    readings = {i: 1.0 + 0.01 * i for i in range(0, 10)}
    del readings[5]  # target 5 missing
    del readings[8]  # lag for target 10 missing (10-2)
    plan = plan_seal(readings, previous_cutoff=-1, cutoff=10, mean_amplitude=1.0)
    assert plan.targets == (3, 4)
    reasons = {s["index"]: s["reason"] for s in plan.skipped}
    assert reasons[0] == "insufficient_history"
    assert reasons[5] == "target_reading_missing"
    # 6 and 7 lack lag 5, 9 lacks lag 8, 10 lacks lag 8 as well
    assert reasons[6] == "lag_reading_missing"
    assert reasons[9] == "lag_reading_missing"
    assert plan.X.shape == (2, 3)
    assert plan.y.shape == (2,)


def test_plan_lag_window_reaches_across_previous_cutoff():
    readings = {i: 2.0 for i in range(0, 8)}
    plan = plan_seal(readings, previous_cutoff=3, cutoff=6, mean_amplitude=2.0)
    # targets 4,5,6 all have lags reaching back to <= 3
    assert plan.targets == (4, 5, 6)


def test_plan_centres_features_and_labels():
    readings = {0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0}
    mean = 2.5
    plan = plan_seal(readings, -1, 3, mean)
    assert plan.targets == (3,)
    assert np.allclose(plan.X[0], [3.0 - mean, 2.0 - mean, 1.0 - mean])
    assert np.allclose(plan.y[0], 4.0 - mean)


# --------------------------------------------------------------- ingest
def test_ingest_accepts_out_of_order_and_corrects(trainer):
    r = ingest(trainer, [(4, 1.04), (2, 1.02), (3, 1.03)])
    assert r["status"] == "accepted"
    assert r["accepted_count"] == 3
    c = ingest(trainer, [(3, 9.99)], corrections=True)
    assert c["accepted"][0]["replaced"] is True
    assert c["accepted"][0]["previous_value"] == pytest.approx(1.03)
    st = run(trainer.stream_status())
    assert st["pending_segment"]["indices"] == [2, 3, 4]


def test_correction_requires_existing_reading(trainer):
    r = ingest(trainer, [(7, 1.07)], corrections=True)
    assert r["status"] == "rejected"
    assert r["rejected"][0]["reason"] == "unknown_reading"


# --------------------------------------------------------------- seal
def test_seal_creates_single_batch_and_advances_cutoff(trainer):
    ingest(trainer, readings_for(range(0, 13)))
    out = seal(trainer, 12)
    assert out["status"] == "sealed"
    assert out["batch_id"] == "seal-000012"
    assert out["target_sample_numbers"] == list(range(3, 13))
    assert out["batch_size"] == 10
    batches = run(trainer.batches())
    stream = [b for b in batches if b["source"] == "stream"]
    assert [b["batch_id"] for b in stream] == ["seal-000012"]
    assert stream[0]["size"] == 10
    assert run(trainer.stream_status())["cutoff"] == 12


def test_second_segment_lags_cross_previous_cutoff(trainer):
    ingest(trainer, readings_for(range(0, 13)))
    first = seal(trainer, 12)
    # New segment 13..20; lags 10..12 are already sealed.
    ingest(trainer, readings_for(range(13, 21)))
    second = seal(trainer, 20)
    assert second["status"] == "sealed"
    assert second["target_sample_numbers"] == list(range(13, 21))
    assert second["batch_id"] != first["batch_id"]


def test_no_samples_only_advances_cutoff(trainer):
    ingest(trainer, [(6, 1.06)])  # target 9 lacks readings 7,8
    out = seal(trainer, 9)
    assert out["status"] == "advanced"
    assert out["batch_id"] is None
    assert out["batch_size"] == 0
    assert out["skipped"]
    st = run(trainer.stream_status())
    assert st["cutoff"] == 9
    assert st["sealed_ranges"] == [[0, 9]]
    assert st["stream_batches"] == []


def test_resealing_successful_cutoff_returns_original_result(trainer):
    ingest(trainer, readings_for(range(0, 6)))
    first = seal(trainer, 5)
    again = seal(trainer, 5)
    # The original result is replayed verbatim, only marked as a replay.
    assert again["status"] == first["status"] == "sealed"
    assert again["replayed"] is True
    assert again["batch_id"] == first["batch_id"]
    assert again["target_sample_numbers"] == first["target_sample_numbers"]
    assert again["stream_batches"] == first["stream_batches"]
    assert len(run(trainer.batches())) == len(trainer.dataset.batches) + 1


def test_cutoff_must_advance(trainer):
    ingest(trainer, readings_for(range(0, 6)))
    seal(trainer, 5)
    back = seal(trainer, 3)
    assert back["status"] == "rejected"
    assert back["reason"] == "cutoff_moved_backwards"


def test_readings_below_cutoff_are_rejected_after_success(trainer):
    ingest(trainer, readings_for(range(0, 6)))
    seal(trainer, 5)
    out = ingest(trainer, [(4, 2.0)])
    assert out["status"] == "rejected"
    assert out["rejected"][0]["reason"] == "already_sealed"


# --------------------------------------------------------------- failure
def test_failed_seal_keeps_cutoff_and_batches_and_reopens_segment(trainer):
    ingest(trainer, readings_for(range(0, 6)))
    out = seal(trainer, 5, simulate_failure=True)
    assert out["status"] == "seal_failed"
    assert out["cutoff"] == -1
    assert out["batch_created"] is None
    assert out["batches"] == []
    st = run(trainer.stream_status())
    assert st["cutoff"] == -1
    assert st["stream_batches"] == []
    assert st["seal_results"] == {}
    assert st["sealing"] is None
    # re-opened: the same segment readings are accepted again, corrections too
    again = ingest(trainer, [(4, 5.0)])
    assert again["accepted_count"] == 1
    corrected = ingest(trainer, [(4, 1.04)], corrections=True)
    assert corrected["accepted_count"] == 1
    assert corrected["accepted"][0]["previous_value"] == 5.0
    ok = seal(trainer, 5)
    assert ok["status"] == "sealed"
    st = run(trainer.stream_status())
    assert st["stream_batches"] == [ok["batch_id"]]
    assert st["cutoff"] == 5


def test_failed_seal_after_success_keeps_previous_batches(trainer):
    ingest(trainer, readings_for(range(0, 6)))
    first = seal(trainer, 5)
    ingest(trainer, readings_for(range(6, 11)))
    out = seal(trainer, 10, simulate_failure=True)
    assert out["status"] == "seal_failed"
    assert out["cutoff"] == 5
    assert out["batches"] == [first["batch_id"]]
    st = run(trainer.stream_status())
    assert st["cutoff"] == 5
    assert st["sealed_ranges"] == [[0, 5]]
    assert list(st["seal_results"]) == ["5"]
    # a different cutoff can still be sealed afterwards
    retry = seal(trainer, 10)
    assert retry["status"] == "sealed"
    assert retry["previous_cutoff"] == 5
    assert run(trainer.stream_status())["stream_batches"] == [
        first["batch_id"],
        retry["batch_id"],
    ]


# --------------------------------------------------------------- concurrency
def test_readings_beyond_cutoff_accepted_during_seal_and_old_batches_train(
    trainer,
):
    ingest(trainer, readings_for(range(0, 11)))
    ingest(trainer, readings_for(range(11, 16)))

    async def go():
        sealing = asyncio.create_task(
            trainer.seal(10, grouping_delay_ms=60)
        )
        await asyncio.sleep(0.01)
        # Within the segment under seal -> temporarily rejected.
        within = await trainer.ingest_readings("rec", [(8, 3.0)])
        # Beyond the cutoff -> still accepted.
        beyond = await trainer.ingest_readings("rec", [(16, 1.16)])
        # Old built-in batch can still be claimed and submitted.
        claim = await trainer.claim("w", "batch-000")
        submit = await trainer.submit("w", claim["job_id"])
        result = await sealing
        return within, beyond, claim, submit, result

    within, beyond, claim, submit, result = run(go())
    assert within["rejected"][0]["reason"] == "sealing_in_progress"
    assert within["rejected"][0]["retry_after_seal"] is True
    assert beyond["accepted_count"] == 1
    assert claim["status"] == "claimed"
    assert submit["status"] == "applied"
    assert result["status"] == "sealed"
    assert result["batch_size"] == 8


def test_stream_batches_are_claimable_and_submittable(trainer):
    ingest(trainer, readings_for(range(0, 6)))
    out = seal(trainer, 5)
    c = run(trainer.claim("w", out["batch_id"]))
    assert c["status"] == "claimed"
    r = run(trainer.submit("w", c["job_id"]))
    assert r["status"] == "applied"
    assert r["update_step"] == 1
    assert run(trainer.model_snapshot())["applied_batches"] == 1


def test_stream_batch_joins_training_mse_dataset(trainer):
    ingest(trainer, readings_for(range(0, 6)))
    out = seal(trainer, 5)
    before = run(trainer.model_snapshot())["training_mse"]
    assert out["batch_size"] == 3  # targets 3,4,5
    # The stream rows now contribute to the model's reported training MSE.
    import numpy as np
    from app.model import mse_loss

    expected = mse_loss(
        trainer._train_X, trainer._train_y, trainer.weights, trainer.bias
    )
    assert before == pytest.approx(expected)
    assert trainer._train_X.shape[0] == trainer.dataset.X.shape[0] + 3
    assert np.array_equal(
        trainer._train_X[-3:], trainer._batch_cache[out["batch_id"]].X
    )


def test_reset_drop_stream_wipes_recorder_buffer(trainer):
    ingest(trainer, readings_for(range(0, 6)))
    out = seal(trainer, 5)
    run(trainer.reset(drop_stream=True))
    st = run(trainer.stream_status())
    assert st["cutoff"] == -1
    assert st["stream_batches"] == []
    assert run(trainer.model_snapshot())["total_batches"] == len(
        trainer.dataset.batches
    )
    c = run(trainer.claim("w", out["batch_id"]))
    assert c["status"] == "rejected"
    assert c["reason"] == "unknown_batch"


def test_reset_during_grouping_aborts_seal(trainer):
    ingest(trainer, readings_for(range(0, 6)))

    async def go():
        sealing = asyncio.create_task(trainer.seal(5, grouping_delay_ms=60))
        await asyncio.sleep(0.01)
        await trainer.reset()
        return await sealing

    out = run(go())
    assert out["status"] == "seal_aborted"
    st = run(trainer.stream_status())
    assert st["cutoff"] == -1
    assert st["stream_batches"] == []
    assert st["sealing"] is None


def test_concurrent_seal_is_refused_while_one_groups(trainer):
    ingest(trainer, readings_for(range(0, 11)))

    async def go():
        first = asyncio.create_task(trainer.seal(5, grouping_delay_ms=50))
        await asyncio.sleep(0.01)
        second = await trainer.seal(10)
        return await first, second

    first, second = run(go())
    assert second["status"] == "seal_in_progress"
    assert second["sealing"]["cutoff"] == 5
    assert first["status"] == "sealed"
    assert run(trainer.stream_status())["cutoff"] == 5


def test_seal_span_limit(trainer):
    ingest(trainer, readings_for(range(0, 6)))
    out = seal(trainer, 5)
    assert out["status"] == "sealed"
    big = seal(trainer, 5 + trainer.config.max_seal_span + 1)
    assert big["status"] == "rejected"
    assert big["reason"] == "cutoff_span_too_large"


def test_reset_keeps_sealed_batches_claimable(trainer):
    ingest(trainer, readings_for(range(0, 6)))
    out = seal(trainer, 5)
    c = run(trainer.claim("w", out["batch_id"]))
    run(trainer.submit("w", c["job_id"]))
    run(trainer.reset())
    detail = run(trainer.batch_detail(out["batch_id"]))
    assert detail["applied"] is False
    assert detail["applications"] == 0
    assert run(trainer.stream_status())["cutoff"] == 5
    c2 = run(trainer.claim("w", out["batch_id"]))
    assert c2["status"] == "claimed"
    assert run(trainer.submit("w", c2["job_id"]))["status"] == "applied"
