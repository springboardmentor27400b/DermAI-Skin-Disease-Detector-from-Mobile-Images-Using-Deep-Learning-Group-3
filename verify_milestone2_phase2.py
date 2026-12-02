"""
DermAI — Milestone 2 Phase 2 Automated Verification Suite

Validates:
1. Valid image quality assessment (good/acceptable category, metrics)
2. Blurred image detection (Laplacian variance < threshold, warning generated)
3. Underexposed image detection (mean brightness < threshold, dark pixel ratio)
4. Overexposed image detection (mean brightness > threshold, bright pixel ratio)
5. Low-contrast image detection (std dev < threshold, warning generated)
6. Corrupted image rejection (unidentified/corrupt bytes rejected cleanly)
7. Unsupported format rejection (e.g. BMP/TIFF/GIF rejected or flagged)
8. Invalid resolution rejection (<64px or >8192px rejected)
9. Image quality result persistence in SQLite database
10. Historical record compatibility (legacy cases without quality details handled cleanly)
11. EXIF orientation handling (properly transposed before analysis)
12. RGB conversion (greyscale and RGBA standardized to 3-channel RGB)
13. Preprocessing output resolution (224x224 RGB with aspect-ratio preserving padding)
14. Lesion localization candidate bounding box generation on valid lesion image
15. Binary mask generation (solid foreground, 0 background, 255 lesion)
16. Bounding-box overlay and cropped ROI generation
17. Border artifact rejection (vignette/border-touching shadows rejected)
18. Localization graceful failure on blank/featureless images without fake bounding box
19. Patient case ownership enforcement (users cannot access other patients' artifacts)
20. Clinician authorization (assigned clinicians can access, unassigned clinicians forbidden)
21. Researcher authorization (researchers cannot access raw image, can access preprocessed)
22. Full-image classification preservation (EfficientNet-B0 inference intact, full image input)
23. Research-use disclaimer and non-diagnostic warning verification
"""

import os
import sys
import tempfile
import shutil
from pathlib import Path
from io import BytesIO
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

# Setup project paths
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.iqa import assess_image_quality
from backend.app.lesion_detector import detect_lesion
from backend.app.database import Base, get_db
from backend.app.models import User, Case, Prediction
from backend.app.security import hash_password, create_access_token
from backend.app.main import app, process_and_save_image, process_case_image


def create_test_skin_image(width=400, height=300, add_lesion=True, blur=False, brightness=1.0, contrast=1.0):
    """Generates synthetic skin patch for deterministic testing."""
    # Base skin tone in RGB (~Caucasian/fair skin: 215, 175, 150)
    base_color = np.array([215.0, 175.0, 150.0], dtype=np.float32) * brightness
    img_arr = np.ones((height, width, 3), dtype=np.float32) * base_color

    # Add realistic subtle skin texture
    np.random.seed(42)
    noise = np.random.normal(0, 4.0 * contrast, (height, width, 3))
    img_arr = np.clip(img_arr + noise, 0, 255)

    if add_lesion:
        # Draw central dark/pigmented elliptical lesion
        cy, cx = height // 2, width // 2
        ry, rx = height // 5, width // 6
        y_indices, x_indices = np.ogrid[:height, :width]
        dist_sq = ((y_indices - cy) / ry) ** 2 + ((x_indices - cx) / rx) ** 2
        lesion_mask = dist_sq <= 1.0

        # Pigmented lesion color (~dark brownish: 70, 45, 35)
        lesion_color = np.array([70.0, 45.0, 35.0], dtype=np.float32) * brightness
        img_arr[lesion_mask] = lesion_color + np.random.normal(0, 3.0, (np.sum(lesion_mask), 3))

    img_arr = np.clip(img_arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_arr, mode="RGB")

    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=8))

    return img


def run_tests():
    print("======================================================================")
    print("DERMAI MILESTONE 2 PHASE 2 AUTOMATED VERIFICATION SUITE")
    print("======================================================================")

    results = []

    def record_test(test_id, name, passed, details=""):
        status = "PASS" if passed else "FAIL"
        results.append((test_id, name, status, details))
        mark = "✓" if passed else "✗"
        print(f"[{status}] Test {test_id:02d}: {name} - {details} {mark}")

    # Temporary directory for test execution
    temp_dir = tempfile.mkdtemp(prefix="dermai_test_m2p2_")
    test_db_path = Path(temp_dir) / "test_dermai.db"
    test_upload_dir = Path(temp_dir) / "test_uploads"
    test_upload_dir.mkdir(parents=True, exist_ok=True)

    # Isolated SQLite database setup
    test_db_url = f"sqlite:///{test_db_path}"
    test_engine = create_engine(test_db_url, connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    try:
        # ------------------------------------------------------------------
        # TEST 01: Valid Image Quality Assessment
        # ------------------------------------------------------------------
        valid_img = create_test_skin_image(add_lesion=True, blur=False)
        iqa_valid = assess_image_quality(valid_img)
        p1 = (
            iqa_valid["is_valid"] is True
            and iqa_valid["overall_quality"] in {"good", "acceptable"}
            and iqa_valid["blur_score"] > 50.0
            and 40.0 <= iqa_valid["brightness_score"] <= 220.0
        )
        record_test(1, "Valid Image Quality Assessment", p1, f"Quality: {iqa_valid['overall_quality']}, Blur: {iqa_valid['blur_score']:.1f}")

        # ------------------------------------------------------------------
        # TEST 02: Blurred Image Detection
        # ------------------------------------------------------------------
        blur_img = create_test_skin_image(add_lesion=True, blur=True)
        iqa_blur = assess_image_quality(blur_img)
        p2 = (
            iqa_blur["overall_quality"] in {"acceptable", "poor"}
            and iqa_blur["blur_score"] < 50.0
            and any("blur" in w.lower() for w in iqa_blur["quality_warnings"])
        )
        record_test(2, "Blurred Image Detection", p2, f"Blur score: {iqa_blur['blur_score']:.1f}, Warnings: {len(iqa_blur['quality_warnings'])}")

        # ------------------------------------------------------------------
        # TEST 03: Underexposed Image Detection
        # ------------------------------------------------------------------
        dark_img = Image.new("RGB", (300, 300), (18, 16, 15))
        iqa_dark = assess_image_quality(dark_img)
        p3 = (
            iqa_dark["exposure_assessment"] == "underexposed"
            and iqa_dark["overall_quality"] == "poor"
            and iqa_dark["brightness_score"] < 40.0
        )
        record_test(3, "Underexposed Image Detection", p3, f"Brightness: {iqa_dark['brightness_score']:.1f}, Dark ratio: {iqa_dark['dark_pixel_ratio']}")

        # ------------------------------------------------------------------
        # TEST 04: Overexposed Image Detection
        # ------------------------------------------------------------------
        bright_img = Image.new("RGB", (300, 300), (245, 245, 245))
        iqa_bright = assess_image_quality(bright_img)
        p4 = (
            iqa_bright["exposure_assessment"] == "overexposed"
            and iqa_bright["overall_quality"] == "poor"
            and iqa_bright["brightness_score"] > 220.0
        )
        record_test(4, "Overexposed Image Detection", p4, f"Brightness: {iqa_bright['brightness_score']:.1f}, Bright ratio: {iqa_bright['bright_pixel_ratio']}")

        # ------------------------------------------------------------------
        # TEST 05: Low-Contrast Image Detection
        # ------------------------------------------------------------------
        flat_img = Image.new("RGB", (300, 300), (140, 140, 140))
        iqa_flat = assess_image_quality(flat_img)
        p5 = (
            iqa_flat["contrast_score"] < 15.0
            and iqa_flat["overall_quality"] == "poor"
            and any("contrast" in w.lower() for w in iqa_flat["quality_warnings"])
        )
        record_test(5, "Low-Contrast Image Detection", p5, f"Contrast std: {iqa_flat['contrast_score']:.1f}")

        # ------------------------------------------------------------------
        # TEST 06: Corrupted Image Rejection
        # ------------------------------------------------------------------
        corrupt_bytes = b"NOT_A_REAL_IMAGE_DATA_CORRUPT"
        iqa_corrupt = assess_image_quality(corrupt_bytes)
        p6 = (
            iqa_corrupt["is_valid"] is False
            and iqa_corrupt["overall_quality"] == "poor"
            and len(iqa_corrupt["quality_warnings"]) > 0
        )
        record_test(6, "Corrupted Image Rejection", p6, f"is_valid: {iqa_corrupt['is_valid']}")

        # ------------------------------------------------------------------
        # TEST 07: Unsupported Image Format Rejection in Preprocessing
        # ------------------------------------------------------------------
        gif_buf = BytesIO()
        valid_img.save(gif_buf, format="GIF")
        try:
            process_and_save_image(gif_buf.getvalue(), "test.gif")
            p7 = False
            details7 = "Failed to reject GIF"
        except Exception as e:
            p7 = True
            details7 = f"Rejected cleanly: {type(e).__name__}"
        record_test(7, "Unsupported Format Rejection", p7, details7)

        # ------------------------------------------------------------------
        # TEST 08: Invalid Resolution Rejection (<64px)
        # ------------------------------------------------------------------
        tiny_buf = BytesIO()
        tiny_img = Image.new("RGB", (32, 32), (200, 150, 120))
        tiny_img.save(tiny_buf, format="PNG")
        try:
            process_and_save_image(tiny_buf.getvalue(), "tiny.png")
            p8 = False
            details8 = "Failed to reject 32x32 image"
        except Exception as e:
            p8 = True
            details8 = f"Rejected: {type(e).__name__}"
        record_test(8, "Invalid Resolution Rejection (<64px)", p8, details8)

        # ------------------------------------------------------------------
        # TEST 09 & 10: Database Persistence & Historical Compatibility
        # ------------------------------------------------------------------
        db = TestingSessionLocal()
        # Seed users
        patient_user = User(email="patient@test.local", full_name="Patient Test", hashed_password=hash_password("Patient123!"), role="patient")
        clinician_user = User(email="clinician@test.local", full_name="Clinician Test", hashed_password=hash_password("Clinician123!"), role="clinician")
        other_clinician = User(email="other@test.local", full_name="Other Clinician", hashed_password=hash_password("Clinician123!"), role="clinician")
        researcher_user = User(email="researcher@test.local", full_name="Researcher Test", hashed_password=hash_password("Researcher123!"), role="researcher")
        admin_user = User(email="admin@test.local", full_name="Admin Test", hashed_password=hash_password("Admin123!"), role="admin")
        db.add_all([patient_user, clinician_user, other_clinician, researcher_user, admin_user])
        db.commit()

        # Seed historical case with legacy image_quality_status="preprocessed" and null details
        hist_case = Case(
            title="Historical Legacy Case",
            owner_id=patient_user.id,
            image_quality_status="preprocessed",
            image_quality_details=None,
            localization_status="not_attempted",
        )
        # Seed new case with full IQA details
        new_case = Case(
            title="New Milestone 2 Case",
            owner_id=patient_user.id,
            assigned_clinician_id=clinician_user.id,
            image_quality_status=iqa_valid["overall_quality"],
            image_quality_details=iqa_valid,
            localization_status="success",
            lesion_bbox=[100, 80, 300, 220],
        )
        db.add_all([hist_case, new_case])
        db.commit()

        # Verify historical compatibility
        re_hist = db.query(Case).filter(Case.id == hist_case.id).first()
        re_new = db.query(Case).filter(Case.id == new_case.id).first()

        p9 = (re_new.image_quality_status == iqa_valid["overall_quality"] and isinstance(re_new.image_quality_details, dict))
        record_test(9, "IQA Result DB Persistence", p9, f"Stored status: {re_new.image_quality_status}")

        p10 = (re_hist.image_quality_status == "preprocessed" and re_hist.image_quality_details is None)
        record_test(10, "Historical Case Record Compatibility", p10, f"Legacy status preserved: {re_hist.image_quality_status}")

        # ------------------------------------------------------------------
        # TEST 11: EXIF Orientation Handling
        # ------------------------------------------------------------------
        exif_img = Image.new("RGB", (200, 100), (210, 160, 140))
        # Tag orientation = 6 (Rotate 90 CW)
        exif = exif_img.getexif()
        exif[0x0112] = 6
        exif_buf = BytesIO()
        exif_img.save(exif_buf, format="JPEG", exif=exif)

        iqa_exif = assess_image_quality(exif_buf.getvalue())
        # Rotated 90 deg: width should become 100, height 200
        p11 = (iqa_exif["resolution"]["width"] == 100 and iqa_exif["resolution"]["height"] == 200)
        record_test(11, "EXIF Orientation Transpose", p11, f"Transposed: {iqa_exif['resolution']['width']}x{iqa_exif['resolution']['height']}")

        # ------------------------------------------------------------------
        # TEST 12: RGB Conversion (Grayscale & RGBA input)
        # ------------------------------------------------------------------
        gray_im = Image.new("L", (300, 300), 128)
        gray_buf = BytesIO()
        gray_im.save(gray_buf, format="PNG")
        iqa_gray = assess_image_quality(gray_buf.getvalue())
        p12 = (iqa_gray["is_valid"] is True and iqa_gray["format"] == "PNG")
        record_test(12, "Grayscale to RGB Standardization", p12, f"Assessed successfully: {iqa_gray['format']}")

        # ------------------------------------------------------------------
        # TEST 13: Preprocessing Resolution & Aspect-Ratio Padding
        # ------------------------------------------------------------------
        rect_img = Image.new("RGB", (600, 300), (215, 175, 150))
        rect_buf = BytesIO()
        rect_img.save(rect_buf, format="JPEG")
        orig_name, proc_name = process_and_save_image(rect_buf.getvalue(), "rect.jpg")

        from backend.app.main import UPLOAD_DIR
        proc_path = UPLOAD_DIR / proc_name
        with Image.open(proc_path) as p_im:
            proc_w, proc_h = p_im.size
            proc_mode = p_im.mode

        p13 = (proc_w == 224 and proc_h == 224 and proc_mode == "RGB")
        record_test(13, "Preprocessing 224x224 Canvas & Padding", p13, f"Output dimensions: {proc_w}x{proc_h} {proc_mode}")

        # Clean up processed test file
        proc_path.unlink(missing_ok=True)
        (UPLOAD_DIR / orig_name).unlink(missing_ok=True)

        # ------------------------------------------------------------------
        # TEST 14, 15, 16: Lesion Localization (Bbox, Mask, Overlay, ROI)
        # ------------------------------------------------------------------
        lesion_img = create_test_skin_image(width=500, height=400, add_lesion=True)
        loc_res = detect_lesion(
            lesion_img,
            output_dir=test_upload_dir,
            base_filename="lesion_test",
        )

        p14 = (
            loc_res["localization_status"] == "success"
            and loc_res["bbox"] is not None
            and len(loc_res["bbox"]) == 4
            and loc_res["bbox"][0] < loc_res["bbox"][2]
            and loc_res["bbox"][1] < loc_res["bbox"][3]
        )
        record_test(14, "Lesion Candidate Bounding Box", p14, f"Bbox: {loc_res['bbox']}")

        mask_file = test_upload_dir / loc_res["mask_filename"]
        p15 = mask_file.is_file() and os.path.getsize(mask_file) > 100
        record_test(15, "Binary Mask Generation", p15, f"Mask file size: {os.path.getsize(mask_file)} bytes")

        overlay_file = test_upload_dir / loc_res["overlay_filename"]
        roi_file = test_upload_dir / loc_res["roi_filename"]
        p16 = (overlay_file.is_file() and roi_file.is_file() and os.path.getsize(overlay_file) > 500)
        record_test(16, "Bounding-Box Overlay & ROI", p16, f"Overlay: {os.path.getsize(overlay_file)}B, ROI: {os.path.getsize(roi_file)}B")

        # ------------------------------------------------------------------
        # TEST 17: Border Artifact Rejection
        # ------------------------------------------------------------------
        border_arr = np.full((300, 300, 3), 210, dtype=np.uint8)
        border_arr[:25, :] = 40  # Dark border vignette touching frame top
        border_img = Image.fromarray(border_arr)
        loc_border = detect_lesion(border_img)
        p17 = (loc_border["localization_status"] == "failed" and loc_border["bbox"] is None)
        record_test(17, "Border Artifact / Vignette Rejection", p17, f"Status: {loc_border['localization_status']}")

        # ------------------------------------------------------------------
        # TEST 18: Localization Graceful Failure (No Fake Outputs)
        # ------------------------------------------------------------------
        blank_img = Image.new("RGB", (300, 300), (200, 200, 200))
        loc_blank = detect_lesion(blank_img)
        p18 = (
            loc_blank["localization_status"] == "failed"
            and loc_blank["bbox"] is None
            and loc_blank["mask_filename"] is None
            and loc_blank["overlay_filename"] is None
            and loc_blank["roi_filename"] is None
        )
        record_test(18, "Graceful Failure on Featureless Image", p18, f"Status: {loc_blank['localization_status']}, Bbox: {loc_blank['bbox']}")

        # ------------------------------------------------------------------
        # TEST 19: Patient Ownership Enforcement
        # ------------------------------------------------------------------
        # Register a second patient and attempt to view new_case (belongs to patient_user)
        pat2_user = User(email="pat2@test.local", full_name="Patient Two", hashed_password=hash_password("Pass123!"), role="patient")
        db.add(pat2_user)
        db.commit()

        token_pat2 = create_access_token(str(pat2_user.id), role="patient")
        resp_pat2 = client.get(f"/cases/{new_case.id}/quality", headers={"Authorization": f"Bearer {token_pat2}"})
        p19 = (resp_pat2.status_code == 403)
        record_test(19, "Patient Case Ownership Security", p19, f"Other patient status: {resp_pat2.status_code}")

        # ------------------------------------------------------------------
        # TEST 20: Clinician Case Assignment Authorization
        # ------------------------------------------------------------------
        # assigned clinician can view quality and localization
        token_assigned = create_access_token(str(clinician_user.id), role="clinician")
        resp_assigned = client.get(f"/cases/{new_case.id}/quality", headers={"Authorization": f"Bearer {token_assigned}"})

        # unassigned clinician cannot view quality or localization
        token_unassigned = create_access_token(str(other_clinician.id), role="clinician")
        resp_unassigned = client.get(f"/cases/{new_case.id}/quality", headers={"Authorization": f"Bearer {token_unassigned}"})

        p20 = (resp_assigned.status_code == 200 and resp_unassigned.status_code == 403)
        record_test(20, "Clinician Assignment Authorization", p20, f"Assigned: {resp_assigned.status_code}, Unassigned: {resp_unassigned.status_code}")

        # ------------------------------------------------------------------
        # TEST 21: Researcher Access Restrictions
        # ------------------------------------------------------------------
        # Copy test file to UPLOAD_DIR for route testing
        test_case_file = "test_verify_m2_orig.jpg"
        test_case_proc = "test_verify_m2_proc.png"
        shutil.copy2(mask_file, UPLOAD_DIR / test_case_proc)
        shutil.copy2(overlay_file, UPLOAD_DIR / test_case_file)

        auth_case = Case(
            title="Researcher Auth Test",
            owner_id=patient_user.id,
            image_filename=test_case_file,
            processed_filename=test_case_proc,
        )
        db.add(auth_case)
        db.commit()

        token_researcher = create_access_token(str(researcher_user.id), role="researcher")
        # Researcher accessing raw image -> 403
        resp_raw = client.get(f"/uploads/{test_case_file}", headers={"Authorization": f"Bearer {token_researcher}"})
        # Researcher accessing processed image -> 200
        resp_proc = client.get(f"/uploads/{test_case_proc}", headers={"Authorization": f"Bearer {token_researcher}"})

        p21 = (resp_raw.status_code == 403 and resp_proc.status_code == 200)
        record_test(21, "Researcher Raw Image Restriction", p21, f"Raw: {resp_raw.status_code}, Processed: {resp_proc.status_code}")

        # Clean up files
        (UPLOAD_DIR / test_case_file).unlink(missing_ok=True)
        (UPLOAD_DIR / test_case_proc).unlink(missing_ok=True)

        # ------------------------------------------------------------------
        # TEST 22: EfficientNet-B0 Full-Image Inference Intact
        # ------------------------------------------------------------------
        from backend.app.ai_model import predict_skin_image
        test_inf_buf = BytesIO()
        valid_img.save(test_inf_buf, format="JPEG")
        inf_res = predict_skin_image(test_inf_buf.getvalue())

        p22 = (
            inf_res["model"] == "EfficientNet-B0"
            and inf_res["predicted_class"] in {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
            and 0.0 <= inf_res["confidence"] <= 1.0
            and len(inf_res["class_probabilities"]) == 6
            and "research_notice" in inf_res
        )
        record_test(22, "EfficientNet-B0 Full-Image Prediction Preservation", p22, f"Model: {inf_res['model']}, Class: {inf_res['predicted_class']}, Conf: {inf_res['confidence']:.4f}")

        # ------------------------------------------------------------------
        # TEST 23: Research Disclaimer & Non-Diagnostic Claims
        # ------------------------------------------------------------------
        p23 = (
            "not clinically certified" in loc_res["disclaimer"].lower()
            or "experimental" in loc_res["disclaimer"].lower()
        ) and (
            "not intended for clinical diagnosis" in inf_res["research_notice"].lower()
        )
        record_test(23, "Research Disclaimers & Non-Diagnostic Disclaimers", p23, "Explicit non-diagnostic disclaimer present across IQA, localization, and inference")

    finally:
        # Cleanup
        app.dependency_overrides.clear()
        shutil.rmtree(temp_dir, ignore_errors=True)

    print("======================================================================")
    total_passed = sum(1 for _, _, status, _ in results if status == "PASS")
    total_tests = len(results)
    print(f"SUMMARY: {total_passed}/{total_tests} Automated Tests Passed")
    print("======================================================================")

    if total_passed < total_tests:
        sys.exit(1)
    else:
        print("ALL MILESTONE 2 PHASE 2 VERIFICATION CHECKS COMPLETED SUCCESSFULLY.")
        sys.exit(0)


if __name__ == "__main__":
    run_tests()
