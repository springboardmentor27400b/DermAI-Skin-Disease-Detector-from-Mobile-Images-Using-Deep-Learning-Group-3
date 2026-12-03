"""
DermAI CLI: Secure Initial Administrator Provisioning
=====================================================

This command allows system administrators or deployment operators to safely
provision the initial administrator account without exposing public endpoints,
without modifying existing user roles, and without executing ad-hoc raw SQL.

Safety Principles:
  1. Never promotes existing accounts automatically.
  2. Enforces password strength (>= 8 chars, uppercase, lowercase, digit, special char).
  3. Uses existing passlib bcrypt hashing implementation.
  4. Never logs or prints plain-text passwords or password hashes.
  5. Records an immutable audit log entry in the audit_logs table.
  6. Supports both interactive prompt (via getpass) and non-interactive flags/environment variables.

Usage:
  Interactive:
    python -m cli.create_admin

  Non-Interactive:
    python -m cli.create_admin --email admin@dermai.org --name "System Administrator" --password "SecurePass123!"

  Environment Variables:
    DERMAI_ADMIN_EMAIL="admin@dermai.org"
    DERMAI_ADMIN_PASSWORD="SecurePass123!"
    python -m cli.create_admin
"""

import argparse
import getpass
import os
import re
import sys
from pathlib import Path

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import SessionLocal
from models import AuditLog, User, utc_now
from security import hash_password


EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def validate_password_strength(password: str) -> None:
    """Enforces minimum password security policy."""
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters in length.")
    if not any(c.isupper() for c in password):
        raise ValueError("Password must contain at least one uppercase letter (A-Z).")
    if not any(c.islower() for c in password):
        raise ValueError("Password must contain at least one lowercase letter (a-z).")
    if not any(c.isdigit() for c in password):
        raise ValueError("Password must contain at least one numeric digit (0-9).")
    if not any(c in "!@#$%^&*()-_=+[]{}|;:,.<>?/~`" for c in password):
        raise ValueError("Password must contain at least one special character.")


def provision_admin(
    email: str,
    password: str,
    full_name: str | None = None,
    db_session=None,
) -> User:
    """
    Safely provisions an administrator user in the provided database session.
    Raises ValueError or PermissionError on validation or conflict errors.
    """
    email_clean = email.strip().lower()
    if not EMAIL_REGEX.match(email_clean):
        raise ValueError(f"Invalid email address format: '{email}'.")

    validate_password_strength(password)

    close_db_on_exit = False
    if db_session is None:
        db = SessionLocal()
        close_db_on_exit = True
    else:
        db = db_session

    try:
        existing_user = db.query(User).filter(User.email == email_clean).first()
        if existing_user is not None:
            if existing_user.role == "admin":
                raise ValueError(f"An administrator account with email '{email_clean}' already exists.")
            else:
                raise PermissionError(
                    f"A user with email '{email_clean}' already exists with role='{existing_user.role}'. "
                    "Automatic promotion of existing accounts is strictly prohibited for security. "
                    "Please choose a distinct administrative email address."
                )

        new_admin = User(
            email=email_clean,
            hashed_password=hash_password(password),
            role="admin",
            full_name=full_name.strip() if full_name else "System Administrator",
            is_active=True,
            verification_status="verified",
            token_version=1,
            created_at=utc_now(),
            updated_at=utc_now(),
        )
        db.add(new_admin)
        db.flush()

        audit_entry = AuditLog(
            user_id=new_admin.id,
            action="INITIAL_ADMIN_PROVISIONED",
            details=f"Administrator '{new_admin.email}' (ID: {new_admin.id}) provisioned via CLI tool.",
            ip_address="127.0.0.1",
            created_at=utc_now(),
        )
        db.add(audit_entry)
        db.commit()
        db.refresh(new_admin)

        return new_admin

    except Exception:
        db.rollback()
        raise
    finally:
        if close_db_on_exit:
            db.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Provision initial administrator account for DermAI backend."
    )
    parser.add_argument("--email", help="Administrator email address")
    parser.add_argument("--name", help="Administrator full name (default: System Administrator)")
    parser.add_argument("--password", help="Administrator password (prompted securely if omitted)")

    args = parser.parse_args()

    email = args.email or os.getenv("DERMAI_ADMIN_EMAIL")
    name = args.name or os.getenv("DERMAI_ADMIN_NAME", "System Administrator")
    password = args.password or os.getenv("DERMAI_ADMIN_PASSWORD")

    if not email:
        email = input("Enter Administrator Email: ").strip()

    if not password:
        password = getpass.getpass("Enter Administrator Password: ")
        confirm_password = getpass.getpass("Confirm Administrator Password: ")
        if password != confirm_password:
            print("[ERROR] Passwords do not match.", file=sys.stderr)
            return 1

    try:
        admin_user = provision_admin(email=email, password=password, full_name=name)
        print(f"[SUCCESS] Initial administrator created successfully.")
        print(f"  User ID : {admin_user.id}")
        print(f"  Email   : {admin_user.email}")
        print(f"  Role    : {admin_user.role}")
        print(f"  Status  : Active (Verified)")
        return 0
    except (ValueError, PermissionError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[UNEXPECTED ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
