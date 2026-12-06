from app.database import Base, engine
from app.models import (  # noqa: F401
    AnalysisRecord,
    AuditLog,
    Case,
    CaseAssignment,
    CaseImage,
    CaseNote,
    CaseFollowUp,
    PatientProfile,
    ModelRegistration,
    WorkflowNotification,
    User,
    RevokedToken,
)

Base.metadata.create_all(bind=engine)

print("Database tables created successfully.")
print("Registered table models:", list(Base.metadata.tables.keys()))
