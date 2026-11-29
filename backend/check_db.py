
import sqlite3

connection = sqlite3.connect("dermai.db")
cursor = connection.cursor()

tables = cursor.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
).fetchall()

print("DATABASE TABLES:")

for (table_name,) in tables:
    print(f"\nTable: {table_name}")

    columns = cursor.execute(
        f'PRAGMA table_info("{table_name}")'
    ).fetchall()
    print("Columns:", [column[1] for column in columns])

    count = cursor.execute(
        f'SELECT COUNT(*) FROM "{table_name}"'
    ).fetchone()[0]
    print("Record count:", count)

connection.close()
