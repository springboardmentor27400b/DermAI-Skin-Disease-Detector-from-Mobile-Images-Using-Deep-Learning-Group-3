"""
DermAI — Milestone 2 Phase 4 Performance & Latency Benchmark
Measures single-image component latencies and end-to-end API response times
under identical documented CPU hardware conditions (isolated temp DB & uploads).
Distinguishes single-image inference latency from batch-16 amortized latency.
"""

import io
import json
import os
import platform
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.iqa import assess_image_quality
from backend.app.lesion_detector import detect_lesion
from backend.app.ai_model import load_model, predict_skin_image
from backend.app.database import Base, get_db
from backend.app.models import User
from backend.app.security import create_access_token, hash_password
from backend.app.main import app, process_and_save_image

torch.set_num_threads(4)


def make_skin_jpeg_bytes(w=800, h=600) -> bytes:
    arr = np.full((h, w, 3), [215, 175, 150], dtype=np.float32)
    np.random.seed(42)
    arr += np.random.normal(0, 4.0, (h, w, 3))
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    mask = ((yy - cy) / (h // 5)) ** 2 + ((xx - cx) / (w // 6)) ** 2 <= 1.0
    arr[mask] = np.array([75.0, 45.0, 35.0]) + np.random.normal(0, 3.0, (int(mask.sum()), 3))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def bench_fn(fn, n_warmup=2, n_iters=10):
    for _ in range(n_warmup):
        fn()
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(float(np.mean(times)), 2),
        "median_ms": round(float(np.median(times)), 2),
        "min_ms": round(float(np.min(times)), 2),
        "max_ms": round(float(np.max(times)), 2),
        "iterations": n_iters,
    }


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix="dermai_bench_"))
    upload_dir = tmp_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    os.environ["UPLOAD_DIR"] = str(upload_dir)

    # Update backend.app.main UPLOAD_DIR if bound at import
    import backend.app.main as main_mod
    orig_upload_dir = main_mod.UPLOAD_DIR
    main_mod.UPLOAD_DIR = upload_dir

    test_db = tmp_dir / "bench.db"
    engine = create_engine(f"sqlite:///{test_db}", connect_args={"check_same_thread": False})
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    db = SessionLocal()
    patient = User(full_name="Bench Patient", email="p@bench.test", hashed_password=hash_password("Pass123!"), role="patient", is_active=True)
    ml_eng = User(full_name="Bench ML", email="ml@bench.test", hashed_password=hash_password("Pass123!"), role="ml_engineer", is_active=True)
    db.add_all([patient, ml_eng])
    db.commit()
    db.refresh(patient)
    db.refresh(ml_eng)
    p_tok = create_access_token(str(patient.id), role="patient")
    ml_tok = create_access_token(str(ml_eng.id), role="ml_engineer")
    db.close()

    def override_db():
        s = SessionLocal()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = override_db
    client = TestClient(app)

    try:
        raw_bytes = make_skin_jpeg_bytes(800, 600)
        load_model()  # Warm model cache once

        # Single-image component benchmarks
        iqa_stats = bench_fn(lambda: assess_image_quality(raw_bytes))
        preproc_stats = bench_fn(lambda: process_and_save_image(raw_bytes, "bench.jpg"))
        loc_stats = bench_fn(lambda: detect_lesion(raw_bytes, output_dir=upload_dir, base_filename="bench_loc"))
        infer_stats = bench_fn(lambda: predict_skin_image(raw_bytes))

        # API endpoint benchmarks
        r_case = client.post(
            "/cases",
            json={"title": "Benchmark Case", "notes": "Timing run"},
            headers={"Authorization": f"Bearer {p_tok}"},
        )
        assert r_case.status_code in (200, 201), r_case.text
        case_id = r_case.json()["id"]

        def api_upload():
            r = client.post(
                f"/cases/{case_id}/image",
                files={"image": ("skin.jpg", raw_bytes, "image/jpeg")},
                headers={"Authorization": f"Bearer {p_tok}"},
            )
            assert r.status_code == 200, r.text

        def api_predict():
            r = client.post(
                "/predict",
                data={"case_id": str(case_id)},
                files={"image": ("skin.jpg", raw_bytes, "image/jpeg")},
                headers={"Authorization": f"Bearer {p_tok}"},
            )
            assert r.status_code == 200, r.text

        def api_gradcam():
            r = client.post(
                "/ai/gradcam",
                files={"file": ("skin.jpg", raw_bytes, "image/jpeg")},
                headers={"Authorization": f"Bearer {p_tok}"},
            )
            assert r.status_code == 200, r.text

        def api_ml_exp():
            r = client.get("/ml/experiments", headers={"Authorization": f"Bearer {ml_tok}"})
            assert r.status_code == 200, r.text

        def api_ml_art():
            r = client.get("/ml/artifacts/comparison_chart", headers={"Authorization": f"Bearer {ml_tok}"})
            assert r.status_code == 200, r.text

        upload_api_stats = bench_fn(api_upload, n_warmup=1, n_iters=5)
        predict_api_stats = bench_fn(api_predict, n_warmup=1, n_iters=5)
        gradcam_api_stats = bench_fn(api_gradcam, n_warmup=1, n_iters=5)
        ml_exp_api_stats = bench_fn(api_ml_exp, n_warmup=1, n_iters=5)
        ml_art_api_stats = bench_fn(api_ml_art, n_warmup=1, n_iters=5)

        out = {
            "hardware_conditions": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "torch_num_threads": torch.get_num_threads(),
                "device": "cpu",
                "sample_image_resolution": "800x600 JPEG",
            },
            "single_image_components_ms": {
                "iqa": iqa_stats,
                "preprocessing": preproc_stats,
                "lesion_localization": loc_stats,
                "efficientnet_b0_single_image_inference": infer_stats,
            },
            "api_endpoints_ms": {
                "post_case_image_upload_full_pipeline": upload_api_stats,
                "post_predict_efficientnet_b0": predict_api_stats,
                "post_ai_gradcam": gradcam_api_stats,
                "get_ml_experiments": ml_exp_api_stats,
                "get_ml_artifact_png": ml_art_api_stats,
            },
            "batch_vs_single_note": (
                "Batch-16 amortized test-set latency was 297.96 ms/img (EfficientNet-B0) and "
                "196.37 ms/img (MobileNet-V3-Large). Single-image synchronous API latency differs "
                "from batch-16 throughput due to per-request tensor setup, Pillow decoding, and HTTP overhead."
            ),
        }

        out_path = PROJECT_ROOT / "training" / "outputs" / "model_comparison" / "phase4_latency_benchmark.json"
        out_path.write_text(json.dumps(out, indent=4), encoding="utf-8")
        print(json.dumps(out, indent=2))
    finally:
        app.dependency_overrides.clear()
        main_mod.UPLOAD_DIR = orig_upload_dir
        engine.dispose()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
