"""
DermAI - Safe Database Initialization Module
Creates necessary relational tables in dermai_db if they do not already exist.
Safely adds new columns if tables already exist, preserving all data.
"""

import logging
from sqlalchemy import text
from backend.app.database import engine, Base
from backend.app.models import User, SkinCase, CaseImage, PredictionResult

logger = logging.getLogger("dermai.database")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def initialize_database():
    """
    Safely creates all mapped tables using SQLAlchemy metadata and applies non-destructive alterations.
    """
    logger.info("Initializing DermAI database schema in PostgreSQL...")
    Base.metadata.create_all(bind=engine)

    with engine.begin() as conn:
        # 1. Safely ensure user_id column on skin_cases
        conn.execute(text("""
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM information_schema.columns 
                    WHERE table_name = 'skin_cases' AND column_name = 'user_id'
                ) THEN
                    ALTER TABLE skin_cases ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE SET NULL;
                    CREATE INDEX IF NOT EXISTS ix_skin_cases_user_id ON skin_cases (user_id);
                END IF;
            END $$;
        """))

        # 2. Safely ensure last_login_at, last_active_at, login_count on users
        conn.execute(text("""
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM information_schema.columns 
                    WHERE table_name = 'users' AND column_name = 'last_login_at'
                ) THEN
                    ALTER TABLE users ADD COLUMN last_login_at TIMESTAMP WITH TIME ZONE;
                END IF;

                IF NOT EXISTS (
                    SELECT 1 FROM information_schema.columns 
                    WHERE table_name = 'users' AND column_name = 'last_active_at'
                ) THEN
                    ALTER TABLE users ADD COLUMN last_active_at TIMESTAMP WITH TIME ZONE;
                    CREATE INDEX IF NOT EXISTS ix_users_last_active_at ON users (last_active_at);
                END IF;

                IF NOT EXISTS (
                    SELECT 1 FROM information_schema.columns 
                    WHERE table_name = 'users' AND column_name = 'login_count'
                ) THEN
                    ALTER TABLE users ADD COLUMN login_count INTEGER NOT NULL DEFAULT 0;
                END IF;
            END $$;
        """))

        # 3. Safely ensure recommendations column on prediction_results
        conn.execute(text("""
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM information_schema.columns 
                    WHERE table_name = 'prediction_results' AND column_name = 'recommendations'
                ) THEN
                    ALTER TABLE prediction_results ADD COLUMN recommendations JSON;
                END IF;
            END $$;
        """))

    # 4. Seed default administrator account if none exists
    from backend.app.database import SessionLocal
    from backend.app.auth import hash_password
    db = SessionLocal()
    try:
        admin_user = db.query(User).filter(User.email == "admin@dermai.health").first()
        if not admin_user:
            admin_pwd_hash = hash_password("Admin@DermAI2026!")
            admin_user = User(
                email="admin@dermai.health",
                hashed_password=admin_pwd_hash,
                full_name="DermAI System Administrator",
                role="admin",
                is_active=True,
            )
            db.add(admin_user)
            db.commit()
            logger.info("Created default system administrator account: admin@dermai.health")
        else:
            # Ensure role is admin
            if admin_user.role != "admin":
                admin_user.role = "admin"
                db.commit()
    except Exception as e:
        db.rollback()
        logger.warning(f"Note during admin seeding: {e}")
    finally:
        db.close()

    logger.info("Database tables and columns verified/created successfully.")


if __name__ == "__main__":
    initialize_database()
