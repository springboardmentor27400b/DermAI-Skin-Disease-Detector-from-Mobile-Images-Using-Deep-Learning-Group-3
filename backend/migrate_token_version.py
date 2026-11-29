"""
DermAI Database Migration: Add token_version to users table
============================================================

This migration script safely adds the 'token_version' column to the 'users' table
to enable reliable stateless JWT session invalidation upon password changes,
password resets, and account deactivation.

Safety Guarantees:
  1. Creates an automatic timestamped backup of the database before modifying.
  2. Transactional DDL execution with rollback on failure.
  3. Supports --dry-run to test execution without persistent changes.
  4. Idempotent: checks PRAGMA table_info before altering.
  5. Preserves all existing records, roles, passwords, and tokens.

Usage:
  Dry run:
    python migrate_token_version.py --dry-run

  Live execution:
    python migrate_token_version.py
"""

import argparse
import os
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path


DEFAULT_DB_PATH = Path(__file__).resolve().parent / "dermai.db"


def column_exists(cursor: sqlite3.Cursor, table_name: str, column_name: str) -> bool:
    cursor.execute(f"PRAGMA table_info({table_name});")
    columns = [row[1] for row in cursor.fetchall()]
    return column_name in columns


def backup_database(db_path: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = db_path.with_name(f"{db_path.name}.backup_{timestamp}")
    shutil.copy2(db_path, backup_path)
    if not backup_path.exists() or backup_path.stat().st_size == 0:
        raise RuntimeError(f"Backup failed or created empty file: {backup_path}")
    return backup_path


def run_migration(db_path: Path, dry_run: bool = False) -> int:
    print(f"Target Database: {db_path}")
    print(f"Mode: {'DRY RUN (no changes will persist)' if dry_run else 'LIVE MIGRATION'}")

    if not db_path.exists():
        print(f"[ERROR] Database file does not exist: {db_path}", file=sys.stderr)
        return 1

    # Pre-migration record counts
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    try:
        user_count = cursor.execute("SELECT count(*) FROM users").fetchone()[0]
        case_count = cursor.execute("SELECT count(*) FROM cases").fetchone()[0]
        token_count = cursor.execute("SELECT count(*) FROM password_reset_tokens").fetchone()[0]
        audit_count = cursor.execute("SELECT count(*) FROM audit_logs").fetchone()[0]
        print(f"Initial counts: users={user_count}, cases={case_count}, tokens={token_count}, audit_logs={audit_count}")

        if column_exists(cursor, "users", "token_version"):
            print("[INFO] 'token_version' column already exists in 'users' table. No migration required.")
            return 0
    finally:
        conn.close()

    # Step 1: Backup
    if not dry_run:
        backup_file = backup_database(db_path)
        print(f"[BACKUP] Created verified backup: {backup_file.name} ({backup_file.stat().st_size} bytes)")

    # Step 2: Transactional ALTER TABLE
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    try:
        cursor.execute("BEGIN TRANSACTION;")
        print("[MIGRATION] Adding column: ALTER TABLE users ADD COLUMN token_version INTEGER DEFAULT 1 NOT NULL;")
        cursor.execute("ALTER TABLE users ADD COLUMN token_version INTEGER DEFAULT 1 NOT NULL;")

        # Ensure all existing users have token_version=1
        cursor.execute("UPDATE users SET token_version = 1 WHERE token_version IS NULL;")

        # Verification in transaction
        cursor.execute("SELECT count(*), count(token_version) FROM users;")
        tot, with_ver = cursor.fetchone()
        print(f"[VERIFY] Total users={tot}, users with token_version={with_ver}")
        assert tot == user_count, f"User count mismatch: expected {user_count}, got {tot}"
        assert with_ver == tot, f"Not all users have token_version: {with_ver} vs {tot}"

        if dry_run:
            conn.rollback()
            print("[DRY RUN] Transaction rolled back successfully. No changes persisted.")
            return 0
        else:
            conn.commit()
            print("[MIGRATION] Transaction committed successfully.")

    except Exception as exc:
        conn.rollback()
        print(f"[ERROR] Migration failed and was rolled back: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()

    # Post-migration check
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    try:
        post_users = cursor.execute("SELECT count(*) FROM users").fetchone()[0]
        post_cases = cursor.execute("SELECT count(*) FROM cases").fetchone()[0]
        post_tokens = cursor.execute("SELECT count(*) FROM password_reset_tokens").fetchone()[0]
        post_audits = cursor.execute("SELECT count(*) FROM audit_logs").fetchone()[0]
        print(f"Final counts: users={post_users}, cases={post_cases}, tokens={post_tokens}, audit_logs={post_audits}")
        assert post_users == user_count
        assert post_cases == case_count
        assert post_tokens == token_count
        assert post_audits == audit_count
        print("[SUCCESS] Schema migration verified successfully.")
        return 0
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Add token_version column to users table.")
    parser.add_argument("--dry-run", action="store_true", help="Run migration in a transaction and roll back.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH, help="Path to SQLite database file.")
    args = parser.parse_args()

    return run_migration(args.db_path, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
