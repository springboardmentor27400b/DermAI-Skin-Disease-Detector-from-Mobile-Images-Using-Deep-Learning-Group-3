from sqlalchemy import text
from app.database import engine

with engine.connect() as connection:
    result = connection.execute(
        text("""
            SELECT
                current_database(),
                inet_server_addr()::text,
                inet_server_port(),
                current_user
        """)
    )

    print("Backend database connection:", result.fetchone())