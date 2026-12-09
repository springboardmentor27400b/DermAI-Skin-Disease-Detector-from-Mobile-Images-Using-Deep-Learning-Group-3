import io
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.mongo_db import get_mongo_db

def run_live_verification():
    client = TestClient(app)
    db = get_mongo_db()

    print("=== 1. TESTING LIVE REAL JPEG UPLOAD ===")
    sample_img = next(Path("data").glob("**/*.jpg"), None)
    assert sample_img is not None, "No sample jpg found"
    print("Using sample image:", sample_img)
    with open(sample_img, "rb") as f:
        jpeg_bytes = f.read()

    pil_img = Image.open(io.BytesIO(jpeg_bytes))
    orig_w, orig_h = pil_img.size
    print(f"Original dimensions: {orig_w}x{orig_h}")

    res_jpeg = client.post(
        "/api/cases/upload",
        files={"file": ("live_test_mole.jpg", jpeg_bytes, "image/jpeg")},
        data={
            "patient_age": "42",
            "patient_sex": "male",
            "anatomical_site": "back",
            "clinical_notes": "Live upload verification test mole.",
        }
    )
    print("JPEG Upload HTTP Status:", res_jpeg.status_code)
    assert res_jpeg.status_code == 201, f"Upload failed: {res_jpeg.text}"
    payload = res_jpeg.json()
    case_id = payload["case_id"]
    image_id = payload["image_id"]
    print("Case ID:", case_id)
    print("Image ID:", image_id)
    print("Predicted Class:", payload["inference"].get("predicted_class"))
    print("Confidence:", payload["inference"].get("confidence_score"))
    print("Top 3:", [(p["class"], p["percentage"]) for p in payload["inference"].get("top_3_predictions", [])])

    # Verify MongoDB persistence
    img_doc = db.images.find_one({"image_id": image_id})
    assert img_doc is not None, "Image not saved in MongoDB"
    print("MongoDB Image Document:")
    print("  MIME Type:", img_doc["mime_type"])
    print("  Dimensions:", img_doc["dimensions"])
    assert img_doc["mime_type"] == "image/jpeg", f"Expected image/jpeg, got {img_doc['mime_type']}"
    assert img_doc["dimensions"] == {"width": orig_w, "height": orig_h}

    case_doc = db.cases.find_one({"case_id": case_id})
    assert case_doc is not None, "Case not saved in MongoDB"
    print("MongoDB Case Status:", case_doc["status"])

    pred_doc = db.predictions.find_one({"case_id": case_id})
    assert pred_doc is not None, "Prediction not saved in MongoDB"
    print("MongoDB Prediction Class:", pred_doc["predicted_class"])

    print("\n=== 2. TESTING LIVE PNG UPLOAD ===")
    png_img = Image.new("RGB", (180, 180), color=(200, 120, 90))
    buf = io.BytesIO()
    png_img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    res_png = client.post(
        "/api/cases/upload",
        files={"file": ("live_test_spot.png", png_bytes, "image/png")},
        data={"anatomical_site": "face"}
    )
    print("PNG Upload HTTP Status:", res_png.status_code)
    assert res_png.status_code == 201, f"PNG upload failed: {res_png.text}"
    png_payload = res_png.json()
    png_img_doc = db.images.find_one({"image_id": png_payload["image_id"]})
    assert png_img_doc["mime_type"] == "image/png"
    assert png_img_doc["dimensions"] == {"width": 180, "height": 180}
    print("PNG MongoDB MIME Type:", png_img_doc["mime_type"])
    print("PNG MongoDB Dimensions:", png_img_doc["dimensions"])

    print("\n=== 3. TESTING INVALID CORRUPT IMAGE REJECTION ===")
    res_corrupt = client.post(
        "/api/cases/upload",
        files={"file": ("corrupt.jpg", b"THIS_IS_CORRUPTED_BYTES_NOT_AN_IMAGE"*10, "image/jpeg")}
    )
    print("Corrupt upload HTTP Status:", res_corrupt.status_code)
    assert res_corrupt.status_code == 422, f"Expected 422, got {res_corrupt.status_code}"
    print("Corrupt detail message:", res_corrupt.json().get("detail"))

    print("\nALL LIVE VERIFICATION CHECKS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    run_live_verification()

