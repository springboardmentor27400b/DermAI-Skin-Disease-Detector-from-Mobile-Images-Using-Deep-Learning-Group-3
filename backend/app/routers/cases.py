from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import current_user
from ..models import Case, User
from ..services.audit import audit

router = APIRouter(prefix="/cases", tags=["cases"])


class CaseIn(BaseModel):
    age: int | None = Field(default=None, ge=0, le=120)
    gender: str | None = None
    body_location: str | None = None
    fitzpatrick: str | None = None
    diameter_mm: float | None = Field(default=None, ge=0)
    history: str = ""
    allergies: str = ""
    notes: str = ""


def ser(c):
    return {"id": c.id, "age": c.age, "gender": c.gender, "body_location": c.body_location, "fitzpatrick": c.fitzpatrick,
            "diameter_mm": c.diameter_mm, "history": c.history, "allergies": c.allergies, "notes": c.notes,
            "created": c.created.isoformat(), "analyses": [a.id for a in c.analyses]}


def get_case(db, user, cid):
    c = db.get(Case, cid)
    if not c or (c.user_id != user.id and user.role != "clinician"):
        raise HTTPException(404, "Case not found")
    return c


@router.post("")
def create(b: CaseIn, u: User = Depends(current_user), db: Session = Depends(get_db)):
    c = Case(user_id=u.id, **b.model_dump())
    db.add(c); db.flush(); audit(db, u.id, "case_create", c.id); db.commit()
    return ser(c)


@router.get("")
def list_(u: User = Depends(current_user), db: Session = Depends(get_db)):
    q = db.query(Case) if u.role == "clinician" else db.query(Case).filter_by(user_id=u.id)
    return [ser(c) for c in q.order_by(Case.id.desc()).limit(200)]


@router.get("/{cid}")
def one(cid: int, u: User = Depends(current_user), db: Session = Depends(get_db)):
    return ser(get_case(db, u, cid))


@router.patch("/{cid}")
def update(cid: int, b: CaseIn, u: User = Depends(current_user), db: Session = Depends(get_db)):
    c = get_case(db, u, cid)
    for k, v in b.model_dump(exclude_unset=True).items():
        setattr(c, k, v)
    audit(db, u.id, "case_update", cid); db.commit()
    return ser(c)


@router.patch("/{cid}/notes")
def notes(cid: int, b: CaseIn, u: User = Depends(current_user), db: Session = Depends(get_db)):
    c = get_case(db, u, cid)
    c.notes = b.notes
    audit(db, u.id, "case_notes", cid); db.commit()
    return ser(c)
