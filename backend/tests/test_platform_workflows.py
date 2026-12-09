"""
DermAI Phase 10 Integration Tests
Covers Role-Based Auth Portals, Clinician Verification Lifecycle, Case Isolation,
Grad-CAM Visuals, Clinical Review & 1-to-1 Messaging, Persistent Notifications,
and Admin Governance/Analytics — strictly isolated to the configured test DB.
"""

import io
import os
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient

from backend.app.main import app


def _make_lesion_jpeg_bytes() -> bytes:
    """Create a realistic synthetic RGB image with a dark central lesion patch."""
    img = Image.new("RGB", (320, 320), (225, 195, 175))
    px = img.load()
    for y in range(110, 210):
        for x in range(110, 210):
            dx = x - 160
            dy = y - 160
            if dx * dx + dy * dy <= 42 * 42:
                px[x, y] = (88, 52, 42)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def test_end_to_end_clinical_workflows():
    client = TestClient(app)
    created_files: list[Path] = []

    try:
        # 1. Public admin registration is strictly blocked; researcher/ml_engineer register independently with immediate access
        res_admin = client.post(
            "/api/auth/register",
            json={
                "email": "blocked_admin@example.com",
                "password": "Password123!",
                "full_name": "Blocked User",
                "role": "admin",
            },
        )
        assert res_admin.status_code == 403

        for pro_role in ("researcher", "ml_engineer"):
            res = client.post(
                "/api/auth/register",
                json={
                    "email": f"pro_{pro_role}@example.com",
                    "password": "Password123!",
                    "full_name": f"Independent {pro_role}",
                    "role": pro_role,
                },
            )
            assert res.status_code == 201
            assert res.json()["user"]["verification_status"] == "approved"

        # 2. Tailored Patient registration
        p1_res = client.post(
            "/api/auth/register/patient",
            json={
                "full_name": "Aarav Sharma",
                "email": "aarav.phase10@example.com",
                "phone": "+91 9988776655",
                "age": 34,
                "gender": "Male",
                "password": "PatientPass123!",
                "confirm_password": "PatientPass123!",
            },
        )
        assert p1_res.status_code == 201, p1_res.text
        p1_data = p1_res.json()
        p1_token = p1_data["access_token"]
        assert p1_data["user"]["role"] == "patient"

        # 3. Portal validation on login: patient rejected on admin portal
        bad_portal = client.post(
            "/api/auth/login",
            json={
                "email": "aarav.phase10@example.com",
                "password": "PatientPass123!",
                "portal": "admin",
            },
        )
        assert bad_portal.status_code == 403

        good_portal = client.post(
            "/api/auth/login",
            json={
                "email": "aarav.phase10@example.com",
                "password": "PatientPass123!",
                "portal": "patient",
            },
        )
        assert good_portal.status_code == 200

        # Second patient for strict isolation checks
        p2_res = client.post(
            "/api/auth/register/patient",
            json={
                "full_name": "Meera Iyer",
                "email": "meera.phase10@example.com",
                "phone": "+91 9123456780",
                "age": 29,
                "gender": "Female",
                "password": "PatientPass456!",
                "confirm_password": "PatientPass456!",
            },
        )
        assert p2_res.status_code == 201
        p2_token = p2_res.json()["access_token"]

        # 4. Tailored Clinician registration -> immediate independent login & clinical access (NO admin approval gate)
        c_res = client.post(
            "/api/auth/register/clinician",
            json={
                "full_name": "Dr. Kavya Rao",
                "email": "kavya.clinician@example.com",
                "phone": "+91 9811122233",
                "medical_qualification": "MD Dermatology",
                "specialization": "Dermoscopy & Skin Oncology",
                "medical_registration_number": "KMC-77421",
                "years_of_experience": 9,
                "clinic_name": "ClearSkin Institute",
                "password": "DoctorPass123!",
                "confirm_password": "DoctorPass123!",
            },
        )
        assert c_res.status_code == 201, c_res.text
        c_data = c_res.json()
        c_token = c_data["access_token"]
        c_user_id = c_data["user"]["id"]
        assert c_data["user"]["role"] == "dermatologist"
        assert c_data["user"]["verification_status"] == "approved"

        # Independent Clinician MUST immediately access cases, patients, and consultations
        assert client.get("/api/cases", headers={"Authorization": f"Bearer {c_token}"}).status_code == 200
        assert client.get("/api/consultations", headers={"Authorization": f"Bearer {c_token}"}).status_code == 200
        assert client.get("/api/patients", headers={"Authorization": f"Bearer {c_token}"}).status_code == 200

        # 5. Admin signs in for monitoring & verifies clinician appears in monitoring directory (no approval workflow)
        adm_login = client.post(
            "/api/auth/login",
            json={
                "email": "admin@dermai.health",
                "password": os.environ.get("ADMIN_PASSWORD", "Admin@DermAI2026!"),
                "portal": "admin",
            },
        )
        assert adm_login.status_code == 200, adm_login.text
        adm_token = adm_login.json()["access_token"]
        adm_headers = {"Authorization": f"Bearer {adm_token}"}

        adm_notifs = client.get("/api/notifications", headers=adm_headers).json()
        assert any("Clinician" in n["title"] or "Registered" in n["title"] for n in adm_notifs["notifications"])
        assert client.get("/api/admin/clinicians", headers=adm_headers).status_code == 200

        # 6. Patient 1 uploads skin image -> real inference + Grad-CAM + persistent notifications
        img_bytes = _make_lesion_jpeg_bytes()
        upload_res = client.post(
            "/api/cases/upload",
            headers={"Authorization": f"Bearer {p1_token}"},
            files={"file": ("phase10_lesion.jpg", img_bytes, "image/jpeg")},
            data={"anatomical_site": "left forearm", "symptoms": "mild itching"},
        )
        assert upload_res.status_code in (200, 201), upload_res.text
        up = upload_res.json()
        case_id = up["case_id"]
        assert up["inference"]["status"] == "completed"
        assert up.get("gradcam_status") == "completed"
        assert up["gradcam_heatmap_url"]
        assert up["gradcam_overlay_url"]

        # Track generated files for cleanup
        upload_dir = Path("backend/uploads")
        for key in ("filename", "gradcam_heatmap_url", "gradcam_overlay_url", "original_url", "processed_url", "boundary_url", "mask_url", "roi_url"):
            val = up.get(key)
            if isinstance(val, str):
                fname = val.split("/")[-1]
                candidate = upload_dir / fname
                if candidate.exists():
                    created_files.append(candidate)

        # Patient 2 cannot read Patient 1's case or request review for it
        assert client.get(f"/api/cases/{case_id}", headers={"Authorization": f"Bearer {p2_token}"}).status_code == 403
        assert (
            client.post(
                "/api/consultations/request",
                headers={"Authorization": f"Bearer {p2_token}"},
                json={"case_id": case_id},
            ).status_code
            == 403
        )

        # 7. Patient 1 requests clinical review from Dr. Kavya Rao
        req_res = client.post(
            "/api/consultations/request",
            headers={"Authorization": f"Bearer {p1_token}"},
            json={
                "case_id": case_id,
                "clinician_user_id": c_user_id,
                "patient_notes": "Noticed slight darkening over 2 weeks.",
            },
        )
        assert req_res.status_code == 201, req_res.text
        consult_id = req_res.json()["consultation_id"]

        # Duplicate request for same active case must return existing consultation cleanly
        dup_req = client.post(
            "/api/consultations/request",
            headers={"Authorization": f"Bearer {p1_token}"},
            json={"case_id": case_id, "clinician_user_id": c_user_id},
        )
        assert dup_req.status_code == 201
        assert dup_req.json()["consultation_id"] == consult_id

        # Clinician accepts review request -> status transitions to in_review
        acc_res = client.post(
            f"/api/consultations/{consult_id}/respond",
            headers={"Authorization": f"Bearer {c_token}"},
            json={"decision": "accept"},
        )
        assert acc_res.status_code == 200, acc_res.text
        assert acc_res.json()["status"] == "in_review"

        # 8. Private 1-to-1 Messaging between Patient 1 and Clinician (Admin MUST get 403)
        msg_clin = client.post(
            f"/api/consultations/{consult_id}/messages",
            headers={"Authorization": f"Bearer {c_token}"},
            json={"body": "Hello Aarav, thanks for sharing. Has the border changed shape?"},
        )
        assert msg_clin.status_code == 201, msg_clin.text

        msg_pat = client.post(
            f"/api/consultations/{consult_id}/messages",
            headers={"Authorization": f"Bearer {p1_token}"},
            json={"body": "Slightly irregular on the top edge over the past month."},
        )
        assert msg_pat.status_code == 201, msg_pat.text

        con_detail = client.get(
            f"/api/consultations/{consult_id}",
            headers={"Authorization": f"Bearer {c_token}"},
        )
        assert con_detail.status_code == 200
        assert con_detail.json()["latest_message"]["body"] == "Slightly irregular on the top edge over the past month."

        # Admin CANNOT read private conversation bodies
        assert (
            client.get(
                f"/api/consultations/{consult_id}/messages",
                headers=adm_headers,
            ).status_code
            == 403
        )

        # Unrelated patient CANNOT read conversation
        assert (
            client.get(
                f"/api/consultations/{consult_id}/messages",
                headers={"Authorization": f"Bearer {p2_token}"},
            ).status_code
            == 403
        )

        # 9. Clinician submits medical observations & marks consultation completed
        rev_res = client.post(
            f"/api/consultations/{consult_id}/review",
            headers={"Authorization": f"Bearer {c_token}"},
            json={
                "observations": "Asymmetric pigment network noted on periphery; clinical dermoscopy advised.",
                "recommendations": "Schedule in-person dermoscopic exam within 2 weeks.",
                "request_additional_images": False,
                "in_person_recommended": True,
                "follow_up_date": "2026-12-20",
                "status": "completed",
            },
        )
        assert rev_res.status_code == 200, rev_res.text
        assert rev_res.json()["status"] == "completed"
        assert rev_res.json()["in_person_recommended"] is True

        # Patient notifications reflect analysis + clinical review and can be marked read
        p1_notifs = client.get("/api/notifications", headers={"Authorization": f"Bearer {p1_token}"}).json()
        assert p1_notifs["unread_count"] >= 1
        first_nid = p1_notifs["notifications"][0]["notification_id"]
        mark_res = client.post(f"/api/notifications/{first_nid}/read", headers={"Authorization": f"Bearer {p1_token}"})
        assert mark_res.status_code == 200
        assert mark_res.json()["is_read"] is True

        # 10. Admin Stats, Analytics, Platform Health, and Metadata-Only Consultation Monitoring
        stats = client.get("/api/admin/stats", headers=adm_headers).json()
        assert stats["total_registered_patients"] >= 2
        assert stats["verified_clinicians"] >= 1
        assert stats["total_consultations"] >= 1
        assert "suspended_accounts" in stats

        analytics = client.get("/api/admin/analytics", headers=adm_headers).json()
        assert len(analytics["role_distribution"]) >= 2
        assert len(analytics["clinician_activity"]) >= 1
        assert len(analytics["registration_trends"]) >= 1
        assert "patients" in analytics["registration_trends"][0]
        assert "clinicians" in analytics["registration_trends"][0]

        health = client.get("/api/admin/platform-health", headers=adm_headers).json()
        assert health["mongodb"]["connected"] is True
        assert health["mongodb"]["latency_ms"] is not None
        assert "inference_engine" in health
        assert len(health["storage"]) >= 1

        # 10b. Pre-upload Image Quality Check + Enforced Quality Gate (No Silent Predictions on Unsuitable Images)
        bad_img = Image.new("RGB", (60, 60), (15, 15, 15))
        bad_buf = io.BytesIO()
        bad_img.save(bad_buf, format="JPEG", quality=85)
        bad_bytes = bad_buf.getvalue()

        qc_res = client.post(
            "/api/cases/quality-check",
            headers={"Authorization": f"Bearer {p1_token}"},
            files={"file": ("too_dark.jpg", bad_bytes, "image/jpeg")},
        )
        assert qc_res.status_code == 200, qc_res.text
        assert qc_res.json()["image_quality"]["can_proceed_to_ai"] is False

        gated_res = client.post(
            "/api/cases/upload",
            headers={"Authorization": f"Bearer {p1_token}"},
            files={"file": ("too_dark.jpg", bad_bytes, "image/jpeg")},
            data={"enforce_quality_gate": "true"},
        )
        assert gated_res.status_code == 201, gated_res.text
        gated_json = gated_res.json()
        assert gated_json["quality_blocked"] is True
        assert gated_json["inference"]["status"] == "quality_rejected"
        if isinstance(gated_json.get("filename"), str):
            cand = Path("backend/uploads") / gated_json["filename"].split("/")[-1]
            if cand.exists():
                created_files.append(cand)

        an_summary = client.get("/api/admin/analyses/summary", headers=adm_headers).json()
        assert an_summary["quality_failures"] >= 1
        assert an_summary["total_analyses"] >= 2

        adm_consults = client.get("/api/admin/consultations", headers=adm_headers).json()
        matching = [c for c in adm_consults if c["consultation_id"] == consult_id]
        assert len(matching) == 1
        assert matching[0]["messages_count"] == 2
        assert "observations" not in matching[0]

        # 11. Admin suspends & reactivates patient account
        p1_id = p1_data["user"]["id"]
        susp = client.post(
            "/api/admin/users/status",
            headers=adm_headers,
            json={"user_id": p1_id, "is_active": False, "reason": "Test suspension"},
        )
        assert susp.status_code == 200
        assert (
            client.post(
                "/api/auth/login",
                json={"email": "aarav.phase10@example.com", "password": "PatientPass123!"},
            ).status_code
            == 403
        )

        react = client.post(
            "/api/admin/users/status",
            headers=adm_headers,
            json={"user_id": p1_id, "is_active": True},
        )
        assert react.status_code == 200
        assert (
            client.post(
                "/api/auth/login",
                json={"email": "aarav.phase10@example.com", "password": "PatientPass123!"},
            ).status_code
            == 200
        )
    finally:
        for fpath in created_files:
            try:
                fpath.unlink(missing_ok=True)
            except Exception:
                pass


def test_security_lockout_single_admin_and_multirole_governance():
    """
    End-to-end verification of:
    1. Public unauthenticated lockout (401 on analysis, upload, quality-check, predict, assistant).
    2. Single-administrator enforcement (403 register admin, 409 promote second admin).
    3. Researcher & ML Engineer tailored registration -> immediate independent access -> monitoring directories.
    4. ML Engineer model registry, deploy, and rollback lifecycle.
    5. Email-based 'Connect With a Clinician' consultation + Assistant honest availability check.
    """
    client = TestClient(app)

    # 1. Public unauthenticated lockout checks
    img_bytes = _make_lesion_jpeg_bytes()
    assert client.post("/api/cases/upload", files={"file": ("a.jpg", img_bytes, "image/jpeg")}).status_code == 401
    assert client.post("/api/cases/quality-check", files={"file": ("a.jpg", img_bytes, "image/jpeg")}).status_code == 401
    assert client.post("/api/models/predict", files={"file": ("a.jpg", img_bytes, "image/jpeg")}).status_code == 401
    assert client.post("/api/assistant/ask", json={"question": "What is this?"}).status_code == 401

    # 2. Single-Admin Enforcement
    admin_self_reg = client.post(
        "/api/auth/register",
        json={"email": "rogue_admin@example.com", "password": "Password123!", "role": "admin"},
    )
    assert admin_self_reg.status_code == 403

    adm_login = client.post(
        "/api/auth/admin-login",
        json={"email": "admin@dermai.health", "password": os.environ.get("ADMIN_PASSWORD", "Admin@DermAI2026!")},
    )
    assert adm_login.status_code == 200, adm_login.text
    adm_headers = {"Authorization": f"Bearer {adm_login.json()['access_token']}"}

    # 3. Tailored Patient Registration with consent + Assistant availability check
    pat_reg = client.post(
        "/api/auth/register/patient",
        json={
            "full_name": "Nadia Patel",
            "email": "nadia.stage12@example.com",
            "phone": "555-9911",
            "age": 31,
            "gender": "Female",
            "medical_history": "History of sunburns",
            "consent": True,
            "password": "PatientPass123!",
            "confirm_password": "PatientPass123!",
        },
    )
    assert pat_reg.status_code == 201, pat_reg.text
    pat_data = pat_reg.json()
    pat_headers = {"Authorization": f"Bearer {pat_data['access_token']}"}
    pat_id = pat_data["user"]["id"]

    # Attempt admin promoting Nadia to second admin -> 409 Conflict
    second_admin_res = client.post(
        "/api/admin/update-role",
        headers=adm_headers,
        json={"user_id": pat_id, "new_role": "admin"},
    )
    assert second_admin_res.status_code == 409

    # Check Assistant honest status when unconfigured
    asst_status = client.get("/api/assistant/status", headers=pat_headers)
    assert asst_status.status_code == 200
    assert asst_status.json()["available"] is False

    # 4. Researcher & ML Engineer tailored registration -> immediate independent access (no admin approval)
    res_reg = client.post(
        "/api/auth/register/researcher",
        json={
            "full_name": "Dr. Kai Chen",
            "email": "kai.researcher@example.com",
            "educational_qualification": "PhD Biomedical Imaging",
            "institution": "Skin Oncology Institute",
            "research_specialization": "Dermoscopic Calibration",
            "research_interests": "Melanoma Sensitivity",
            "password": "ResearchPass123!",
            "confirm_password": "ResearchPass123!",
        },
    )
    assert res_reg.status_code == 201, res_reg.text
    res_user = res_reg.json()["user"]
    assert res_user["role"] == "researcher"
    assert res_user["verification_status"] == "approved"
    res_headers = {"Authorization": f"Bearer {res_reg.json()['access_token']}"}

    mle_reg = client.post(
        "/api/auth/register/ml-engineer",
        json={
            "full_name": "Arjun Rao",
            "email": "arjun.mle@example.com",
            "educational_qualification": "M.S. Machine Learning",
            "technical_skills": ["PyTorch", "Grad-CAM", "FastAPI"],
            "years_of_experience": 4,
            "organization": "DermAI Vision Lab",
            "password": "MlEngPass123!",
            "confirm_password": "MlEngPass123!",
        },
    )
    assert mle_reg.status_code == 201, mle_reg.text
    mle_user = mle_reg.json()["user"]
    assert mle_user["role"] == "ml_engineer"
    assert mle_user["verification_status"] == "approved"
    mle_headers = {"Authorization": f"Bearer {mle_reg.json()['access_token']}"}

    # Immediate access to Model Registry upon independent registration
    assert client.get("/api/models/registry", headers=res_headers).status_code == 200
    assert client.get("/api/models/registry", headers=mle_headers).status_code == 200

    # Removed approval routes must return 404/405
    assert client.get("/api/admin/pending-accounts", headers=adm_headers).status_code in (404, 405)

    # Admin monitoring stats & analytics reflect researchers, ml_engineers, monitoring dirs, and active_model
    stats = client.get("/api/admin/stats", headers=adm_headers).json()
    assert stats["total_researchers"] >= 1
    assert stats["total_ml_engineers"] >= 1
    assert "total_uploaded_images" in stats
    assert "total_completed_predictions" in stats
    assert "active_model" in stats
    assert client.get("/api/admin/researchers", headers=adm_headers).status_code == 200
    assert client.get("/api/admin/ml-engineers", headers=adm_headers).status_code == 200
    analytics_res = client.get("/api/admin/analytics", headers=adm_headers)
    assert analytics_res.status_code == 200
    analytics_data = analytics_res.json()
    assert "disease_category_distribution" in analytics_data
    assert "monthly_analysis_trends" in analytics_data
    assert "image_upload_trends" in analytics_data

    # ML Engineer unlocks Model Registry, Deploy, and Rollback
    reg_list_res = client.get("/api/models/registry", headers=mle_headers)
    assert reg_list_res.status_code == 200, reg_list_res.text
    models_list = reg_list_res.json()["models"]
    assert len(models_list) >= 1
    alt_ckpt = next((m["checkpoint_filename"] for m in models_list if not m.get("is_active")), None)
    if alt_ckpt:
        dep_res = client.post(
            "/api/models/deploy",
            headers=mle_headers,
            json={"checkpoint_filename": alt_ckpt, "notes": "Stage 12 deploy verification"},
        )
        assert dep_res.status_code == 200, dep_res.text
        assert dep_res.json()["active_model"]["checkpoint_filename"] == alt_ckpt
        rb_res = client.post("/api/models/rollback", headers=mle_headers)
        assert rb_res.status_code == 200, rb_res.text

    # 5. Independently Registered Clinician + Patient Connect With Clinician By Email immediately
    clin_reg = client.post(
        "/api/auth/register/clinician",
        json={
            "full_name": "Dr. Maya Lin",
            "email": "maya.clinician@hospital.org",
            "phone": "555-8822",
            "medical_qualification": "MD Dermatology",
            "specialization": "Dermoscopy",
            "medical_registration_number": "DERM-9021",
            "years_of_experience": 9,
            "clinic_name": "SkinCare Center",
            "password": "ClinicianPass123!",
            "confirm_password": "ClinicianPass123!",
        },
    )
    assert clin_reg.status_code == 201
    assert clin_reg.json()["user"]["verification_status"] == "approved"
    clin_headers = {"Authorization": f"Bearer {clin_reg.json()['access_token']}"}

    up_res = client.post(
        "/api/cases/upload",
        headers=pat_headers,
        files={"file": ("scan.jpg", img_bytes, "image/jpeg")},
        data={"anatomical_site": "forearm"},
    )
    assert up_res.status_code == 201
    case_id = up_res.json()["case_id"]

    conn_res = client.post(
        "/api/consultations/connect-by-email",
        headers=pat_headers,
        json={"case_id": case_id, "clinician_email": "maya.clinician@hospital.org", "patient_notes": "Checking mole border"},
    )
    assert conn_res.status_code == 201, conn_res.text
    con_id = conn_res.json()["consultation_id"]
    assert client.post(
        f"/api/consultations/{con_id}/respond",
        headers=clin_headers,
        json={"decision": "accept"},
    ).status_code == 200
    assert client.post(
        f"/api/consultations/{con_id}/messages",
        headers=pat_headers,
        json={"body": "Hello Dr. Lin, please inspect this case."},
    ).status_code == 201
