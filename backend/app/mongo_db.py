"""
DermAI - MongoDB Connection and Collection Management
Provides robust PyMongo client initialization, schema indexing,
audit logging, ID generation, and automatic demo account seeding.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import logging
import os
from pathlib import Path
import secrets
from typing import Any, Dict, List, Optional
from bson import ObjectId
from dotenv import load_dotenv
import pymongo
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

logger = logging.getLogger("dermai.mongodb")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Load environment configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "dermai_db")

COLLECTIONS = [
    "users",
    "patients",
    "clinician_profiles",
    "researcher_profiles",
    "ml_engineer_profiles",
    "cases",
    "images",
    "image_quality",
    "preprocessing",
    "predictions",
    "model_metrics",
    "model_registry",
    "training_history",
    "reports",
    "audit_logs",
    "password_resets",
    "consultations",
    "messages",
    "notifications",
]

PBKDF2_ITERATIONS = 100_000


def hash_password_pbkdf2(password: str) -> str:
    """PBKDF2-HMAC-SHA256 password hashing with 16-byte random salt."""
    salt = secrets.token_hex(16)
    key = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        PBKDF2_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${key}"


class MongoDBManager:
    """Singleton MongoDB Client & Collection Manager."""

    _instance: Optional[MongoDBManager] = None
    client: Optional[MongoClient] = None
    db: Optional[Database] = None

    def __new__(cls) -> MongoDBManager:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.client = None
            cls._instance.db = None
        return cls._instance

    def connect(self) -> Database:
        """Connects to MongoDB and initializes collections."""
        if self.db is not None:
            return self.db

        try:
            logger.info(f"Connecting to MongoDB at {MONGO_URI} [Database: {MONGO_DB_NAME}]...")
            self.client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=4000)
            # Ping to verify connection
            self.client.admin.command("ping")
            self.db = self.client[MONGO_DB_NAME]
            logger.info("Successfully connected to MongoDB server.")
            self.ensure_indexes_and_seed()
            return self.db
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise RuntimeError(f"Could not connect to MongoDB server at {MONGO_URI}. Is MongoDB running? Error: {e}")

    def get_database(self) -> Database:
        """Returns the active MongoDB database instance."""
        if self.db is None:
            return self.connect()
        return self.db

    def get_collection(self, name: str) -> Collection:
        """Returns a specific collection."""
        db = self.get_database()
        return db[name]

    def ensure_indexes_and_seed(self) -> None:
        """Ensures all 9 collections exist, creates unique indexes, and seeds demo accounts."""
        if self.db is None:
            return

        # Ensure collections exist
        existing = self.db.list_collection_names()
        for col_name in COLLECTIONS:
            if col_name not in existing:
                self.db.create_collection(col_name)

        # 1. users indexes
        self.db.users.create_index([("email", pymongo.ASCENDING)], unique=True)
        self.db.users.create_index([("role", pymongo.ASCENDING)])
        self.db.users.create_index([("role", pymongo.ASCENDING), ("verification_status", pymongo.ASCENDING)])

        # 2. patients indexes
        self.db.patients.create_index([("patient_id", pymongo.ASCENDING)], unique=True)
        self.db.patients.create_index([("user_id", pymongo.ASCENDING)])

        # 3. cases indexes
        self.db.cases.create_index([("case_id", pymongo.ASCENDING)], unique=True)
        self.db.cases.create_index([("user_id", pymongo.ASCENDING)])
        self.db.cases.create_index([("patient_id", pymongo.ASCENDING)])

        # 4. images indexes
        self.db.images.create_index([("image_id", pymongo.ASCENDING)], unique=True)
        self.db.images.create_index([("case_id", pymongo.ASCENDING)])

        # 5. image_quality indexes
        self.db.image_quality.create_index([("image_id", pymongo.ASCENDING)])
        self.db.image_quality.create_index([("case_id", pymongo.ASCENDING)])

        # 6. preprocessing indexes
        self.db.preprocessing.create_index([("image_id", pymongo.ASCENDING)])
        self.db.preprocessing.create_index([("case_id", pymongo.ASCENDING)])

        # 7. predictions indexes
        self.db.predictions.create_index([("prediction_id", pymongo.ASCENDING)], unique=True)
        self.db.predictions.create_index([("case_id", pymongo.ASCENDING)])

        # 8. model_metrics indexes
        self.db.model_metrics.create_index([("model_name", pymongo.ASCENDING)])

        # 9. audit_logs indexes
        self.db.audit_logs.create_index([("timestamp", pymongo.DESCENDING)])
        self.db.audit_logs.create_index([("user_email", pymongo.ASCENDING)])

        # 10. password_resets indexes
        self.db.password_resets.create_index([("token", pymongo.ASCENDING)], unique=True)
        self.db.password_resets.create_index([("email", pymongo.ASCENDING)])

        # 11. consultations indexes
        self.db.consultations.create_index([("consultation_id", pymongo.ASCENDING)], unique=True)
        self.db.consultations.create_index([("case_id", pymongo.ASCENDING)])
        self.db.consultations.create_index([("patient_user_id", pymongo.ASCENDING)])
        self.db.consultations.create_index([("clinician_user_id", pymongo.ASCENDING)])
        self.db.consultations.create_index([("status", pymongo.ASCENDING)])

        # 12. messages indexes
        self.db.messages.create_index([("message_id", pymongo.ASCENDING)], unique=True)
        self.db.messages.create_index([("consultation_id", pymongo.ASCENDING), ("created_at", pymongo.ASCENDING)])
        self.db.messages.create_index([("case_id", pymongo.ASCENDING)])
        self.db.messages.create_index([("recipient_id", pymongo.ASCENDING), ("is_read", pymongo.ASCENDING)])

        # 13. notifications indexes
        self.db.notifications.create_index([("notification_id", pymongo.ASCENDING)], unique=True)
        self.db.notifications.create_index([("recipient_user_id", pymongo.ASCENDING), ("is_read", pymongo.ASCENDING), ("created_at", pymongo.DESCENDING)])
        self.db.notifications.create_index([("recipient_role", pymongo.ASCENDING), ("created_at", pymongo.DESCENDING)])

        # 14. Role-specific profiles & ML / Report governance indexes
        self.db.clinician_profiles.create_index([("user_id", pymongo.ASCENDING)], unique=True)
        self.db.researcher_profiles.create_index([("user_id", pymongo.ASCENDING)], unique=True)
        self.db.ml_engineer_profiles.create_index([("user_id", pymongo.ASCENDING)], unique=True)
        self.db.model_registry.create_index([("registry_id", pymongo.ASCENDING)], unique=True)
        self.db.model_registry.create_index([("is_active", pymongo.ASCENDING)])
        self.db.training_history.create_index([("created_at", pymongo.DESCENDING)])
        self.db.reports.create_index([("report_id", pymongo.ASCENDING)], unique=True)
        self.db.reports.create_index([("case_id", pymongo.ASCENDING), ("created_at", pymongo.DESCENDING)])

        # Automatic demo seeding is disabled by default to keep patient records authentic.
        # Set ENABLE_DEMO_SEED=true only when explicitly evaluating in an isolated sandbox.
        if os.getenv("ENABLE_DEMO_SEED", "false").strip().lower() == "true":
            self.seed_demo_accounts()

    def seed_demo_accounts(self) -> None:
        """Seeds the 5 default clinical roles for instant evaluation."""
        if self.db is None:
            return

        demo_accounts = [
            {
                "email": "admin@dermai.health",
                "full_name": "Lead System Administrator",
                "role": "admin",
                "phone": "+1 (555) 019-2830",
                "department": "Health Informatics & AI Governance",
                "password": "Admin@DermAI2026!",
            },
            {
                "email": "doctor@dermai.org",
                "full_name": "Dr. Sarah Chen, MD",
                "role": "dermatologist",
                "phone": "+1 (555) 014-9922",
                "department": "Clinical Dermatology & Oncology",
            },
            {
                "email": "researcher@dermai.org",
                "full_name": "Dr. Alan Vance, PhD",
                "role": "researcher",
                "phone": "+1 (555) 018-4433",
                "department": "Biomedical Imaging Research",
            },
            {
                "email": "mle@dermai.org",
                "full_name": "Elena Rostova",
                "role": "ml_engineer",
                "phone": "+1 (555) 012-7711",
                "department": "Deep Learning & MLOps",
            },
            {
                "email": "patient@dermai.org",
                "full_name": "Demo Patient",
                "role": "patient",
                "phone": "+1 (555) 011-3322",
                "department": "Outpatient Screening",
            },
        ]

        now = datetime.now(timezone.utc)
        default_pwd_hash = hash_password_pbkdf2("DemoPass123!")

        for acc in demo_accounts:
            existing = self.db.users.find_one({"email": acc["email"]})
            if not existing:
                pwd_to_hash = acc.get("password", "DemoPass123!")
                user_doc = {
                    "email": acc["email"],
                    "hashed_password": hash_password_pbkdf2(pwd_to_hash),
                    "full_name": acc["full_name"],
                    "role": acc["role"],
                    "phone": acc.get("phone"),
                    "department": acc.get("department"),
                    "verification_status": "approved" if acc["role"] == "dermatologist" else None,
                    "is_active": True,
                    "created_at": now,
                    "last_login_at": now,
                    "last_active_at": now,
                    "login_count": 1,
                }
                res = self.db.users.insert_one(user_doc)
                logger.info(f"Seeded demo account: {acc['email']} ({acc['role']})")

                # If it's the demo patient, also seed a matching patient profile
                if acc["role"] == "patient":
                    self.db.patients.update_one(
                        {"user_id": str(res.inserted_id)},
                        {
                            "$setOnInsert": {
                                "patient_id": "PAT-2026-0001",
                                "user_id": str(res.inserted_id),
                                "full_name": acc["full_name"],
                                "age": 42,
                                "sex": "female",
                                "blood_group": "O+",
                                "allergies": ["Latex"],
                                "notes": "Baseline screening patient for clinical demonstration.",
                                "created_at": now,
                            }
                        },
                        upsert=True,
                    )


db_manager = MongoDBManager()


def get_mongo_db() -> Database:
    """Dependency helper returning active MongoDB database."""
    return db_manager.get_database()


def generate_custom_id(collection_name: str, prefix: str) -> str:
    """Generates a unique incremental human-readable identifier (e.g. CAS-2026-0001)."""
    db = get_mongo_db()
    col = db[collection_name]
    id_field_map = {
        "patients": "patient_id",
        "cases": "case_id",
        "images": "image_id",
        "image_quality": "quality_id",
        "preprocessing": "preprocessing_id",
        "predictions": "prediction_id",
        "consultations": "consultation_id",
        "messages": "message_id",
        "notifications": "notification_id",
    }
    id_field = id_field_map.get(collection_name)
    seq = col.count_documents({}) + 1
    while True:
        candidate = f"{prefix}-2026-{seq:04d}"
        if not id_field or col.find_one({id_field: candidate}, {"_id": 1}) is None:
            return candidate
        seq += 1


def log_audit_event(
    action: str,
    user_email: Optional[str] = None,
    role: Optional[str] = None,
    details: Optional[str] = None,
    status: str = "SUCCESS",
    ip_address: Optional[str] = None,
) -> None:
    """Logs an immutable governance record to MongoDB audit_logs collection."""
    try:
        db = get_mongo_db()
        doc = {
            "timestamp": datetime.now(timezone.utc),
            "action": action,
            "user_email": user_email or "anonymous",
            "role": role or "public",
            "details": details or "",
            "status": status,
            "ip_address": ip_address or "127.0.0.1",
        }
        db.audit_logs.insert_one(doc)
    except Exception as e:
        logger.warning(f"Failed to write audit log: {e}")


def create_notification(
    recipient_user_id: Optional[str],
    recipient_role: str,
    category: str,
    title: str,
    message: str,
    related_case_id: Optional[str] = None,
    related_consultation_id: Optional[str] = None,
    link_tab: Optional[str] = None,
    action_label: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Persists a database-backed notification in MongoDB notifications collection with deduplication."""
    try:
        db = get_mongo_db()
        now = datetime.now(timezone.utc)

        # Prevent accidental duplicate unread alerts for identical events
        dup = db.notifications.find_one({
            "recipient_user_id": recipient_user_id,
            "category": category,
            "title": title,
            "related_case_id": related_case_id,
            "related_consultation_id": related_consultation_id,
            "is_read": False,
        })
        if dup:
            return serialize_doc(dup)

        # Smart actionable routing defaults by role & category
        if not link_tab:
            if recipient_role == "admin":
                link_tab = "admin_verification" if "clinician" in category or "verification" in category else "audit_logs"
            elif recipient_role == "dermatologist":
                link_tab = "clinician_messages" if "message" in category else "consultations"
            else:
                if "message" in category:
                    link_tab = "patient_messages"
                elif "consultation" in category or "review" in category or "follow" in category:
                    link_tab = "consultations"
                elif related_case_id:
                    link_tab = "results"
                else:
                    link_tab = "notifications"

        if not action_label:
            if recipient_role == "admin":
                action_label = "Open Governance"
            elif recipient_role == "dermatologist":
                action_label = "Open Patient Case" if related_case_id else "Open Consultation"
            elif related_case_id and link_tab == "results":
                action_label = "View Results"
            else:
                action_label = "Open"

        notif_id = generate_custom_id("notifications", "NOTIF")
        doc = {
            "notification_id": notif_id,
            "recipient_user_id": recipient_user_id,
            "recipient_role": recipient_role,
            "category": category,
            "title": title,
            "message": message,
            "related_case_id": related_case_id,
            "related_consultation_id": related_consultation_id,
            "reference_id": related_case_id or related_consultation_id,
            "link_tab": link_tab,
            "action_label": action_label,
            "is_read": False,
            "created_at": now,
            "read_at": None,
        }
        db.notifications.insert_one(doc)
        return serialize_doc(doc)
    except Exception as e:
        logger.warning(f"Failed to persist notification: {e}")
        return None


def notify_admins(
    category: str,
    title: str,
    message: str,
    related_case_id: Optional[str] = None,
) -> None:
    """Broadcasts a notification to all active admin accounts in MongoDB."""
    try:
        db = get_mongo_db()
        admins = list(db.users.find({"role": "admin", "is_active": True}, {"_id": 1}))
        for adm in admins:
            create_notification(
                recipient_user_id=str(adm["_id"]),
                recipient_role="admin",
                category=category,
                title=title,
                message=message,
                related_case_id=related_case_id,
            )
    except Exception as e:
        logger.warning(f"Failed to broadcast admin notification: {e}")


def serialize_doc(doc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Converts MongoDB BSON types (ObjectId, datetime) to JSON-serializable primitives."""
    if doc is None:
        return None
    res = {}
    for k, v in doc.items():
        if k == "_id":
            res["id"] = str(v)
            res["_id"] = str(v)
        elif k == "hashed_password":
            continue  # NEVER expose password hash
        elif isinstance(v, ObjectId):
            res[k] = str(v)
        elif isinstance(v, datetime):
            res[k] = v.isoformat()
        elif isinstance(v, list):
            res[k] = [serialize_doc(item) if isinstance(item, dict) else (str(item) if isinstance(item, ObjectId) else item) for item in v]
        elif isinstance(v, dict):
            res[k] = serialize_doc(v)
        else:
            res[k] = v
    return res

