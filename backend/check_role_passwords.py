
from getpass import getpass

from sqlalchemy import select

from app.database import SessionLocal
from app.models.user import User
from app.core.security import verify_password

ACCOUNTS = {
    "administrator": "dermai.admin.test@example.com",
    "clinician": "test.clinician@example.com",
    "researcher": "test.researcher@example.com",
    "data_scientist": "test.datascientist@example.com",
}

def main():
    print("DermAI role account password verification")
    print("Patient accounts will not be checked or modified.\n")

    db = SessionLocal()

    try:
        for expected_role, email in ACCOUNTS.items():
            print(f"\nRole: {expected_role}")
            print(f"Email: {email}")

            user = db.scalar(
                select(User).where(User.email == email)
            )

            if user is None:
                print("RESULT: ACCOUNT NOT FOUND")
                continue

            print(f"Database role: {user.role}")
            print(f"Active: {user.is_active}")

            password = getpass(
                "Enter the password you currently expect for this account: "
            )

            try:
                matches = verify_password(
                    password,
                    user.hashed_password,
                )
            except Exception:
                matches = False

            if matches:
                print("RESULT: PASSWORD MATCHES")
            else:
                print("RESULT: PASSWORD DOES NOT MATCH")

    finally:
        db.close()

if __name__ == "__main__":
    main()
