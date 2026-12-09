"""
DermAI - Quick MongoDB Database Inspector
Run anytime to see collection stats and recent records in your terminal:
    .\.venv\Scripts\python.exe view_database.py
"""

import os
from pymongo import MongoClient

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = "dermai_db"

def main():
    print("=" * 65)
    print(f"  DermAI - MongoDB Database Inspector")
    print(f"  Connecting to: {MONGO_URI} -> Database: '{DB_NAME}'")
    print("=" * 65)

    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
        client.admin.command("ping")
        db = client[DB_NAME]
        print("  [SUCCESS] Connected to MongoDB Server!\n")

        collections = [
            "users", "patients", "cases", "images", "image_quality",
            "preprocessing", "predictions", "model_metrics", "audit_logs"
        ]

        print(f"  {'Collection Name':<20} | {'Document Count':<16} | Status")
        print("  " + "-" * 55)

        for col_name in collections:
            count = db[col_name].count_documents({})
            status = "Ready" if count > 0 else "Empty"
            print(f"  {col_name:<20} | {count:<16} | {status}")

        print("\n" + "=" * 65)
        print("  RECENT ACTIVITY SAMPLE:")
        print("=" * 65)

        # Show registered users
        print("\n  [1] Registered Users (users):")
        for u in db.users.find({}, {"email": 1, "role": 1, "full_name": 1}).limit(5):
            print(f"      - {u.get('email', 'N/A'):<24} | Role: {u.get('role', 'N/A'):<14} | Name: {u.get('full_name', 'N/A')}")

        # Show cases
        cases_count = db.cases.count_documents({})
        print(f"\n  [2] Clinical Cases ({cases_count} total):")
        for c in db.cases.find({}).sort("_id", -1).limit(3):
            cid = c.get("case_id", "N/A")
            site = c.get("anatomical_site", "N/A")
            status = c.get("status", "N/A")
            print(f"      - Case ID: {cid:<16} | Site: {site:<12} | Status: {status}")

        # Show predictions
        preds_count = db.predictions.count_documents({})
        print(f"\n  [3] Deep Learning Predictions ({preds_count} total):")
        for p in db.predictions.find({}).sort("_id", -1).limit(3):
            cid = p.get("case_id", "N/A")
            cls = p.get("predicted_class", "N/A")
            conf = p.get("confidence_score")
            conf_str = f"{conf * 100:.1f}%" if conf is not None else "N/A"
            ver = p.get("model_version", "N/A")
            print(f"      - Case: {cid:<16} | Pred: {cls:<8} | Confidence: {conf_str:<8} | Model: {ver}")

        print("\n" + "=" * 65)
        print("  To view in MongoDB Compass, use Connection String:")
        print(f"  {MONGO_URI}")
        print("=" * 65 + "\n")

    except Exception as e:
        print(f"\n  [ERROR] Could not connect to MongoDB: {e}")
        print("  Make sure the MongoDB service is running (net start MongoDB).")

if __name__ == "__main__":
    main()

