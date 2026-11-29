import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "dermai.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

tables = {
    "uploaded_images": "ix_uploaded_images_user_id",
    "predictions": "ix_predictions_user_id",
}

try:
    for table, index_name in tables.items():
        cursor.execute(f"PRAGMA table_info({table})")
        columns = [row[1] for row in cursor.fetchall()]

        if "user_id" not in columns:
            cursor.execute(
                f"ALTER TABLE {table} "
                "ADD COLUMN user_id INTEGER REFERENCES users(id)"
            )
            print(f"Added user_id to {table}")
        else:
            print(f"user_id already exists in {table}")

        cursor.execute(
            f"CREATE INDEX IF NOT EXISTS {index_name} "
            f"ON {table}(user_id)"
        )

    conn.commit()
    print("Database migration completed successfully!")

except Exception as error:
    conn.rollback()
    print("Migration failed:", error)

finally:
    conn.close()