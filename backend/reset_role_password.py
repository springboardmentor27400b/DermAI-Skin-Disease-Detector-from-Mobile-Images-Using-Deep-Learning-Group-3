
from getpass import getpass

from sqlalchemy import select

from app.database import SessionLocal
from app.models.user import User
from app.core.security import hash_password, verify_password


ACCOUNTS = {
    "administrator": "dermai.admin.test@example.com",
    "clinician": "test.clinician@example.com",
    "researcher": "test.researcher@example.com",
    "data_scientist": "test.datascientist@example.com",
}


def main():
    db = SessionLocal()

    try:
        for expected_role, email in ACCOUNTS.items():
            print(f"\n--- {expected_role.upper()} ---")

            user = db.scalar(
                select(User).where(User.email == email.lower())
            )

            if user is None:
                print("ACCOUNT NOT FOUND — skipped")
                continue

            if user.role != expected_role:
                print(
                    f"ROLE MISMATCH: database role is {user.role!r}. "
                    "Skipped for safety."
                )
                continue

            password = getpass("Enter NEW password (minimum 8 characters): ")
            confirm = getpass("Confirm NEW password: ")

            if len(password) < 8:
                print("Password too short — skipped.")
                continue

            if password != confirm:
                print("Passwords do not match — skipped.")
                continue

            user.hashed_password = hash_password(password)
            db.commit()
            db.refresh(user)

            if verify_password(password, user.hashed_password):
                print("RESET SUCCESSFUL; hash verification passed.")
            else:
                print("VERIFICATION FAILED.")

    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
