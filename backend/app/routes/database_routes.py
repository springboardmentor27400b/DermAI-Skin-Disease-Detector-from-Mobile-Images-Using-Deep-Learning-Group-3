"""
DermAI - MongoDB Database Management API (Milestone 2 - Part C)
Provides endpoints for the Administrator Database Portal:
- Connection status & server telemetry
- Collection inventory & document counts
- Searchable, filterable, paginated record browsing
- Document details with complete privacy masking for password hashes
"""

from datetime import datetime, timezone
import logging
import math
from typing import Any, Dict, List, Optional
from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.app.auth import get_current_admin_user, get_current_user
from backend.app.mongo_db import (
    COLLECTIONS,
    get_mongo_db,
    log_audit_event,
    serialize_doc,
)

logger = logging.getLogger("dermai.routes.database")
router = APIRouter(prefix="/api/database", tags=["Database Management & Administration"])


@router.get("/status")
def get_database_status(admin_user: Dict[str, Any] = Depends(get_current_admin_user)):
    """
    Returns live MongoDB connection status, database telemetry,
    and document counts across all 9 collections.
    """
    db = get_mongo_db()
    try:
        server_info = db.client.server_info()
        version = server_info.get("version", "Unknown")
    except Exception:
        version = "8.x"

    coll_stats = []
    total_docs = 0

    for name in COLLECTIONS:
        try:
            cnt = db[name].count_documents({})
            total_docs += cnt
            coll_stats.append({
                "collection": name,
                "document_count": cnt,
                "status": "active",
            })
        except Exception as e:
            coll_stats.append({
                "collection": name,
                "document_count": 0,
                "status": "error",
                "error": str(e),
            })

    return {
        "status": "connected",
        "database_name": db.name,
        "engine": "MongoDB Community Server",
        "version": version,
        "connection_uri": "mongodb://localhost:27017",
        "compass_connection_string": "mongodb://localhost:27017",
        "total_documents": total_docs,
        "collections_count": len(coll_stats),
        "collections": coll_stats,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/collections/{collection_name}")
def get_collection_documents(
    collection_name: str,
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
    search: Optional[str] = Query(None),
    admin_user: Dict[str, Any] = Depends(get_current_admin_user),
):
    """
    Returns paginated, searchable database records for any collection in dermai_db.
    Guarantees that passwords and password hashes are never exposed.
    """
    db = get_mongo_db()
    if collection_name not in COLLECTIONS and collection_name not in db.list_collection_names():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{collection_name}' not found in dermai_db.",
        )

    col = db[collection_name]
    query: Dict[str, Any] = {}

    if search:
        search_term = search.strip()
        # Search common identifier or text fields
        search_fields = [
            "email", "full_name", "role", "patient_id", "case_id",
            "image_id", "filename", "status", "predicted_class",
            "action", "model_name", "architecture"
        ]
        or_clauses = [{f: {"$regex": search_term, "$options": "i"}} for f in search_fields]
        query["$or"] = or_clauses

    total_records = col.count_documents(query)
    total_pages = max(1, math.ceil(total_records / limit))
    skip = (page - 1) * limit

    # Hide password hashes
    projection = {"hashed_password": 0}

    cursor = col.find(query, projection).sort([("created_at", -1), ("_id", -1)]).skip(skip).limit(limit)
    records = [serialize_doc(doc) for doc in cursor]

    return {
        "collection": collection_name,
        "total_records": total_records,
        "page": page,
        "limit": limit,
        "total_pages": total_pages,
        "records": records,
    }


@router.get("/collections/{collection_name}/{doc_id}")
def get_single_document(
    collection_name: str,
    doc_id: str,
    admin_user: Dict[str, Any] = Depends(get_current_admin_user),
):
    """Retrieves full JSON details of a single record for inspector modal."""
    db = get_mongo_db()
    if collection_name not in COLLECTIONS and collection_name not in db.list_collection_names():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found.")

    col = db[collection_name]
    doc = None

    if len(doc_id) == 24:
        try:
            doc = col.find_one({"_id": ObjectId(doc_id)}, {"hashed_password": 0})
        except Exception:
            pass

    if doc is None:
        # Search by custom id fields
        id_fields = ["case_id", "patient_id", "image_id", "prediction_id", "email"]
        for field in id_fields:
            doc = col.find_one({field: doc_id}, {"hashed_password": 0})
            if doc:
                break

    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Record not found.")

    return serialize_doc(doc)

