import pytest
from fastapi.testclient import TestClient

from app.main import trainer
from app.trainer import TrainerConfig


@pytest.fixture()
def client():
    # Reset state before each test so the module-level trainer is isolated.
    from app import main as main_module

    main_module.trainer = type(trainer)(
        TrainerConfig(n_batches=6, learning_rate=0.1)
    )
    from app.main import app

    return TestClient(app)


def test_health_and_config(client):
    assert client.get("/health").json() == {"status": "ok"}
    cfg = client.get("/config").json()
    assert cfg["max_staleness"] == 1
    assert cfg["max_recompute_allowance"] == 1


def test_dataset_info(client):
    info = client.get("/dataset/info").json()
    assert info["n_batches"] == 6
    assert len(info["last_window"]) == 3


def test_claim_submit_flow(client):
    c = client.post(
        "/claim", json={"worker_id": "w1", "batch_id": "batch-000"}
    ).json()
    assert c["status"] == "claimed"
    r = client.post(
        "/submit", json={"worker_id": "w1", "job_id": c["job_id"]}
    ).json()
    assert r["status"] == "applied"
    model = client.get("/model").json()
    assert model["version"] == 1
    detail = client.get("/batches/batch-000").json()
    assert detail["computed_version"] == 0
    assert detail["update_step"] == 1


def test_delay_causes_recompute_via_sleep(client):
    # A claims with a large delay; B applies several quick updates meanwhile.
    a = client.post(
        "/claim",
        json={"worker_id": "wA", "batch_id": "batch-000", "delay_ms": 150},
    ).json()
    assert a["status"] == "claimed"
    for bid in ("batch-001", "batch-002"):
        c = client.post(
            "/claim", json={"worker_id": "wB", "batch_id": bid}
        ).json()
        client.post("/submit", json={"worker_id": "wB", "job_id": c["job_id"]})
    r = client.post(
        "/submit", json={"worker_id": "wA", "job_id": a["job_id"]}
    ).json()
    assert r["status"] == "recompute_required"
    assert r["stale_steps"] == 2
    rec = client.get("/recompute").json()
    assert rec["active"]["batch_id"] == "batch-000"


def test_delay_config_endpoint_applies(client):
    client.post("/batches/batch-003/delay", json={"delay_ms": 0})
    delays = client.get("/delays").json()["delays"]
    assert delays["batch-003"] == 0


def test_predict_uses_model(client):
    c = client.post(
        "/claim", json={"worker_id": "w", "batch_id": "batch-000"}
    ).json()
    client.post("/submit", json={"worker_id": "w", "job_id": c["job_id"]})
    p = client.post("/predict", json={}).json()
    assert p["source"] == "latest_window"
    assert isinstance(p["prediction"], float)
    p2 = client.post("/predict", json={"window": [1.0, 1.0, 1.0]}).json()
    assert p2["source"] == "request"


def test_unknown_batch_returns_404(client):
    resp = client.post(
        "/claim", json={"worker_id": "w", "batch_id": "nope"}
    )
    assert resp.status_code == 404


def test_resubmit_returns_original_step(client):
    c = client.post(
        "/claim", json={"worker_id": "w", "batch_id": "batch-000"}
    ).json()
    first = client.post(
        "/submit", json={"worker_id": "w", "job_id": c["job_id"]}
    ).json()
    second = client.post(
        "/submit", json={"worker_id": "w", "job_id": c["job_id"]}
    ).json()
    assert second["status"] == "already_applied"
    assert second["update_step"] == first["update_step"]
    assert second["repeated"] is True


def _readings(start, end):
    return [{"index": i, "value": 1.0 + 0.01 * i} for i in range(start, end)]


def test_stream_ingest_seal_then_train(client):
    r = client.post(
        "/readings", json={"worker_id": "rec", "readings": _readings(0, 8)}
    ).json()
    assert r["status"] == "accepted"
    assert r["accepted_count"] == 8

    sealed = client.post("/seal", json={"cutoff": 7}).json()
    assert sealed["status"] == "sealed"
    assert sealed["batch_id"] == "seal-000007"
    assert sealed["target_sample_numbers"] == [3, 4, 5, 6, 7]

    batches = client.get("/batches").json()["batches"]
    assert sealed["batch_id"] in [b["batch_id"] for b in batches]

    c = client.post(
        "/claim", json={"worker_id": "w", "batch_id": sealed["batch_id"]}
    ).json()
    assert c["status"] == "claimed"
    r = client.post(
        "/submit", json={"worker_id": "w", "job_id": c["job_id"]}
    ).json()
    assert r["status"] == "applied"


def test_stream_invalid_reading_and_status(client):
    r = client.post(
        "/readings",
        json={
            "worker_id": "rec",
            "readings": [
                {"index": -1, "value": 1.0},
                {"index": 2, "value": 1.02},
            ],
        },
    ).json()
    assert r["rejected"][0]["reason"] == "invalid_index"
    assert r["accepted_count"] == 1
    st = client.get("/stream").json()
    assert st["cutoff"] == -1
    assert st["pending_segment"]["indices"] == [2]


def test_stream_seal_requires_readings_field(client):
    resp = client.post("/readings", json={"worker_id": "rec", "readings": []})
    assert resp.status_code == 422


def test_stream_seal_failure_returns_unchanged_state(client):
    client.post(
        "/readings", json={"worker_id": "rec", "readings": _readings(0, 6)}
    )
    out = client.post(
        "/seal", json={"cutoff": 5, "simulate_failure": True}
    ).json()
    assert out["status"] == "seal_failed"
    assert out["cutoff"] == -1
    assert out["batch_created"] is None
    st = client.get("/stream").json()
    assert st["stream_batches"] == []
    assert st["cutoff"] == -1


def test_stream_replay_successful_seal(client):
    client.post(
        "/readings", json={"worker_id": "rec", "readings": _readings(0, 6)}
    )
    first = client.post("/seal", json={"cutoff": 5}).json()
    again = client.post("/seal", json={"cutoff": 5}).json()
    assert again["status"] == first["status"] == "sealed"
    assert again["replayed"] is True
    assert again["batch_id"] == first["batch_id"]


def test_reset_keeps_stream_batches_claimable(client):
    client.post(
        "/readings", json={"worker_id": "rec", "readings": _readings(0, 6)}
    )
    sealed = client.post("/seal", json={"cutoff": 5}).json()
    c = client.post(
        "/claim", json={"worker_id": "w", "batch_id": sealed["batch_id"]}
    ).json()
    client.post("/submit", json={"worker_id": "w", "job_id": c["job_id"]})
    client.post("/admin/reset")
    detail = client.get(f"/batches/{sealed['batch_id']}").json()
    assert detail["applied"] is False
    c2 = client.post(
        "/claim", json={"worker_id": "w", "batch_id": sealed["batch_id"]}
    ).json()
    assert c2["status"] == "claimed"
