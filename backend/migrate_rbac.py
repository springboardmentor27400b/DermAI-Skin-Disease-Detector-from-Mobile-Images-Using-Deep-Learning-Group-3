"""
DermAI Database Migration: Role-Based Access Control (RBAC) & Enhanced Cases
=============================================================================

This script performs a repeatable, non-destructive, and transactional migration on
dermai.db.

Safety Guarantees:
  1. Transactional: All changes are executed inside BEGIN TRANSACTION / COMMIT.
  2. Idempotent: Checks PRAGMA table_info before adding any column; skips existing columns.
  3. Non-Destructive: Preserves all existing users, cases, and password-reset records.
  4. Privacy Safe: Leaves patient_identifier as NULL for legacy cases; does NOT infer
     identities from owner_id.
  5. Least-Privilege Default: All existing accounts default to role='patient' and
     verification_status='verified'.
  6. Non-Overwriting: Never overwrites or restores live DB files automatically.

Usage:
  python migrate_rbac.py [--dry-run] [--db-path PATH]
"""

import argparse
import os
import sqlite3
import sys
from pathlib import Path


def get_existing_columns(cursor, table_name: str) -> set[str]:
    """Returns the set of column names present in the specified table."""
    return {row[1] for row in cursor.execute(f'PRAGMA table_info("{table_name}")').fetchall()}


def migrate_database(db_path: Path, dry_run: bool = False) -> bool:
    """
    Executes the idempotent migration against the target SQLite database.
    Returns True on success, False on failure.
    """
    if not db_path.exists():
        print(f"[ERROR] Database file not found at: {db_path}")
        return False

    print(f"Connecting to database: {db_path.resolve()}")
    if dry_run:
        print("[DRY RUN MODE] Changes will be rolled back at the end of the run.")

    conn = sqlite3.connect(db_path)
    conn.isolation_level = None  # Explicit transaction control
    cursor = conn.cursor()

    try:
        # Check SQLite version
        sqlite_ver = cursor.execute("SELECT sqlite_version()").fetchone()[0]
        print(f"SQLite Version: {sqlite_ver}")

        # Enable Foreign Keys
        cursor.execute("PRAGMA foreign_keys = ON;")

        # Start explicit transaction
        cursor.execute("BEGIN TRANSACTION;")

        # -------------------------------------------------------------
        # 1. Migrate Table: users
        # -------------------------------------------------------------
        print("\n--- Migrating Table: users ---")
        user_cols = get_existing_columns(cursor, "users")

        columns_to_add_users = [
            ("role", "VARCHAR(30) NOT NULL DEFAULT 'patient'"),
            ("full_name", "VARCHAR(100)"),
            ("is_active", "BOOLEAN NOT NULL DEFAULT 1"),
            ("verification_status", "VARCHAR(30) NOT NULL DEFAULT 'verified'"),
            ("license_number", "VARCHAR(100)"),
            ("specialization", "VARCHAR(100)"),
            ("hospital_affiliation", "VARCHAR(150)"),
            ("institution", "VARCHAR(150)"),
            ("research_focus", "VARCHAR(200)"),
            ("updated_at", "DATETIME"),
        ]

        for col_name, col_def in columns_to_add_users:
            if col_name not in user_cols:
                cursor.execute(f"ALTER TABLE users ADD COLUMN {col_name} {col_def};")
                print(f"  [+] users.{col_name} added successfully.")
            else:
                print(f"  [.] users.{col_name} already exists. Skipped.")

        # Ensure all existing users have role='patient' and verification_status='verified'
        cursor.execute("""
            UPDATE users 
            SET role = 'patient' 
            WHERE role IS NULL OR role = '';
        """)
        cursor.execute("""
            UPDATE users 
            SET verification_status = 'verified' 
            WHERE verification_status IS NULL OR verification_status = '';
        """)
        cursor.execute("""
            UPDATE users 
            SET is_active = 1 
            WHERE is_active IS NULL;
        """)

        # -------------------------------------------------------------
        # 2. Migrate Table: cases
        # -------------------------------------------------------------
        print("\n--- Migrating Table: cases ---")
        case_cols = get_existing_columns(cursor, "cases")

        columns_to_add_cases = [
            ("case_reference", "VARCHAR(50)"),
            ("patient_identifier", "VARCHAR(50)"),
            ("patient_age", "INTEGER"),
            ("patient_gender", "VARCHAR(20)"),
            ("anatomical_site", "VARCHAR(100)"),
            ("clinician_notes", "TEXT"),
            ("follow_up_date", "VARCHAR(50)"),
            ("follow_up_status", "VARCHAR(30) NOT NULL DEFAULT 'none'"),
            ("assigned_clinician_id", "INTEGER REFERENCES users(id) ON DELETE SET NULL"),
            ("updated_at", "DATETIME"),
        ]

        for col_name, col_def in columns_to_add_cases:
            if col_name not in case_cols:
                cursor.execute(f"ALTER TABLE cases ADD COLUMN {col_name} {col_def};")
                print(f"  [+] cases.{col_name} added successfully.")
            else:
                print(f"  [.] cases.{col_name} already exists. Skipped.")

        # Safely assign case_reference for legacy cases with NULL case_reference
        # patient_identifier is intentionally left NULL to avoid fabricating real-world identities
        legacy_cases = cursor.execute(
            "SELECT id FROM cases WHERE case_reference IS NULL OR case_reference = '' ORDER BY id"
        ).fetchall()

        for (case_id,) in legacy_cases:
            candidate_ref = f"CAS-LEGACY-{case_id:04d}"
            # Check for existing conflict
            conflict = cursor.execute(
                "SELECT id FROM cases WHERE case_reference = ? AND id != ?",
                (candidate_ref, case_id),
            ).fetchone()
            if conflict:
                candidate_ref = f"CAS-LEGACY-{case_id:04d}-{os.urandom(2).hex()}"

            cursor.execute(
                "UPDATE cases SET case_reference = ? WHERE id = ?",
                (candidate_ref, case_id),
            )
            print(f"  [+] Case #{case_id} assigned case_reference='{candidate_ref}' (patient_identifier left NULL).")

        # Create unique and foreign key indexes on cases
        cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS ix_cases_case_reference ON cases(case_reference);")
        cursor.execute("CREATE INDEX IF NOT EXISTS ix_cases_assigned_clinician_id ON cases(assigned_clinician_id);")
        print("  [+] cases indexes verified.")

        # -------------------------------------------------------------
        # 3. Create Table: audit_logs
        # -------------------------------------------------------------
        print("\n--- Migrating Table: audit_logs ---")
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                action VARCHAR(100) NOT NULL,
                details TEXT,
                ip_address VARCHAR(50),
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
            );
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS ix_audit_logs_user_id ON audit_logs(user_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS ix_audit_logs_created_at ON audit_logs(created_at);")
        print("  [+] audit_logs table and indexes verified.")

        # -------------------------------------------------------------
        # 4. Commit or Rollback
        # -------------------------------------------------------------
        if dry_run:
            cursor.execute("ROLLBACK;")
            print("\n[DRY RUN COMPLETE] Transaction rolled back cleanly. No changes persisted.")
        else:
            cursor.execute("COMMIT;")
            print("\n[MIGRATION SUCCESSFUL] Transaction committed successfully.")

        # Verification of record counts
        user_count = cursor.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        case_count = cursor.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
        token_count = cursor.execute("SELECT COUNT(*) FROM password_reset_tokens").fetchone()[0]
        print(f"\nFinal Record Counts: users={user_count}, cases={case_count}, password_reset_tokens={token_count}")

        return True

    except Exception as exc:
        try:
            cursor.execute("ROLLBACK;")
            print("[SAFETY] Transaction rolled back. Database remains in previous state.", file=sys.stderr)
        except Exception as rollback_err:
            print(f"[WARNING] Rollback attempt failed: {rollback_err}", file=sys.stderr)
        print(f"\n[ERROR] Migration failed: {exc}", file=sys.stderr)
        return False

    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DermAI RBAC Database Migration")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path(__file__).resolve().parent / "dermai.db",
        help="Path to dermai.db SQLite database file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate migration inside transaction and roll back",
    )
    args = parser.parse_args()

    success = migrate_database(args.db_path, dry_run=args.dry_run)
    sys.exit(0 if success else 1)
