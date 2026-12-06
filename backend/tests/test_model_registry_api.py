import json

from tests.conftest import auth_header, create_user


def test_model_registry_is_read_only_and_omits_test_metrics(client, db_session):
    scientist = create_user(db_session, "registry-scientist@example.com", "data_scientist")
    response = client.get("/ml/registry", headers=auth_header(client, scientist.email))

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["mode"] == "artifact_inventory_with_metadata_registration"
    assert data["records"]
    assert all("checkpoint_path" not in row for row in data["records"])
    assert all("test_rows" not in row["performance_metadata"] for row in data["records"])
    assert all("test_accuracy" not in row["performance_metadata"] for row in data["records"])
    assert all(row["availability_state"] in {"checkpoint_present_unvalidated", "checkpoint_missing"} for row in data["records"])


def test_admin_can_register_only_an_existing_run_without_activation(client, db_session):
    admin = create_user(db_session, "registry-admin@example.com", "administrator")
    headers = auth_header(client, admin.email)
    inventory = client.get("/ml/registry", headers=headers)
    assert inventory.status_code == 200, inventory.text
    run_id = inventory.json()["records"][0]["run_id"]

    response = client.post(f"/ml/registry/register/{run_id}", headers=headers)

    assert response.status_code == 201, response.text
    assert response.json()["run_id"] == run_id
    refreshed = client.get("/ml/registry", headers=headers).json()
    record = next(item for item in refreshed["records"] if item["run_id"] == run_id)
    assert record["registration"]["id"] == response.json()["id"]
    assert record["management_actions"].startswith("disabled")


def test_admin_cannot_register_unknown_or_path_like_run(client, db_session):
    admin = create_user(db_session, "registry-admin2@example.com", "administrator")
    headers = auth_header(client, admin.email)
    response = client.post("/ml/registry/register/..%2F..%2Fsecret", headers=headers)
    assert response.status_code == 404


def test_model_registry_rejects_patient_access(client, db_session):
    patient = create_user(db_session, "registry-patient@example.com", "patient")
    response = client.get("/ml/registry", headers=auth_header(client, patient.email))
    assert response.status_code == 403


def test_model_registry_uses_the_shared_configured_classifier_path(
    client, db_session, monkeypatch, tmp_path
):
    from app.routers import ml

    model_root = tmp_path / "models"
    run_dir = model_root / "resnet18_phase_a_b_seed42_run1"
    run_dir.mkdir(parents=True)
    checkpoint = run_dir / "best_model.pt"
    checkpoint.write_bytes(b"metadata inventory fixture")
    (run_dir / "training_config.json").write_text(json.dumps({
        "architecture": "resnet18",
        "experiment_name": run_dir.name,
        "run_id": "test-run",
        "experiment_provenance": {},
    }), encoding="utf-8")
    monkeypatch.setattr(ml, "MODEL_ROOT", model_root)
    monkeypatch.setattr(ml, "configured_classifier_path", lambda: checkpoint)

    scientist = create_user(db_session, "registry-configured-path@example.com", "data_scientist")
    response = client.get("/ml/registry", headers=auth_header(client, scientist.email))

    assert response.status_code == 200, response.text
    record = response.json()["records"][0]
    assert record["configured_for_inference"] is True
    assert record["availability_state"] == "checkpoint_present_unvalidated"
    assert "checkpoint_path" not in record
    assert str(tmp_path) not in response.text
