# Backend database

The local SQLite database is created here as `dermai.db` and is ignored by Git. Its default path is anchored to the backend package, so starting Uvicorn from a different working directory uses the same database.

Set `DATABASE_URL` or the `DB_HOST`/`DB_USER`/`DB_PASSWORD` variables to use an external database. Docker Compose uses PostgreSQL and its named volume instead of this local SQLite file.

`archive/` contains preserved legacy database files that are not used by the application.
