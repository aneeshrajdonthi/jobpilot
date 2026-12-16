"""SQLAlchemy engine and session management (SQLite default, Postgres-ready)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from jobpilot.db.models import Base

logger = logging.getLogger(__name__)


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    """Create parent directory for file-backed SQLite URLs if needed."""
    url = make_url(database_url)
    if url.get_backend_name() != "sqlite":
        return
    db_path = url.database
    if db_path and db_path != ":memory:":
        Path(db_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy 2.x Engine configured for SQLite or Postgres."""
    _ensure_sqlite_parent_dir(database_url)
    is_sqlite = make_url(database_url).get_backend_name() == "sqlite"
    connect_args: dict[str, Any] = {"check_same_thread": False} if is_sqlite else {}
    engine = create_engine(
        database_url,
        connect_args=connect_args,
        future=True,
        pool_pre_ping=True,
    )

    if is_sqlite:
        db_name = make_url(database_url).database

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn: Any, _connection_record: Any) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            if db_name and db_name != ":memory:":
                cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a configured ``sessionmaker`` bound to ``engine``."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create database tables via SQLAlchemy metadata (for tests/bootstrap)."""
    Base.metadata.create_all(bind=engine)
    logger.debug("Database schema initialized on %s", engine.url)


def run_migrations(database_url: str, *, alembic_dir: Path | None = None) -> None:
    """Run Alembic migrations up to ``head`` against ``database_url``."""
    from alembic import command
    from alembic.config import Config

    _ensure_sqlite_parent_dir(database_url)
    root = Path(__file__).resolve().parents[3]
    script_location = alembic_dir or (root / "alembic")
    if not script_location.is_dir():
        engine = create_db_engine(database_url)
        try:
            init_db(engine)
        finally:
            engine.dispose()
        return

    cfg = Config()
    cfg.set_main_option("script_location", str(script_location))
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(cfg, "head")
    logger.info("Alembic migrations applied (head) on %s", database_url)
