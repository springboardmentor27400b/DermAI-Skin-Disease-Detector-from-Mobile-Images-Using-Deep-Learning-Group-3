from sqlalchemy import inspect
from app.database import engine

inspector = inspect(engine)

print("\nExisting tables:")
for table in sorted(inspector.get_table_names()):
    print("-", table)

print("\nFollow-up table exists:", inspector.has_table("case_follow_ups"))

if inspector.has_table("case_follow_ups"):
    print("\nFollow-up columns:")
    for column in inspector.get_columns("case_follow_ups"):
        print(column["name"], column["type"], "nullable:", column["nullable"])
