"""Database connection management for SQLite, DuckDB, and PostgreSQL."""

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.engine import Connection

from app.config import Settings


class DatabaseConnector:
    """Manages SQLAlchemy engines and read-safe connections."""

    def __init__(self, settings: Settings, read_only: bool = True) -> None:
        self.settings = settings
        self.read_only = read_only
        self.db_type = settings.db_type
        self.engine: Engine = self._create_engine()

    def _create_engine(self) -> Engine:
        url = self.settings.get_database_url()
        connect_args: dict[str, object] = {}

        if self.db_type == "sqlite":
            connect_args["timeout"] = self.settings.query_timeout_seconds
        elif self.db_type == "duckdb" and self.read_only:
            db_file = Path(self.settings.db_path)
            if db_file.exists():
                connect_args["read_only"] = True

        engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)

        if self.db_type == "sqlite" and self.read_only:
            @event.listens_for(engine, "connect")
            def _set_sqlite_read_only(dbapi_conn, _connection_record) -> None:
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA query_only = ON;")
                cursor.close()

        return engine

    def get_sqlglot_dialect(self) -> str:
        """Map configured db_type to the corresponding SQLGlot dialect name."""
        mapping = {
            "sqlite": "sqlite",
            "duckdb": "duckdb",
            "postgresql": "postgres",
        }
        return mapping.get(self.db_type, "sqlite")

    @contextmanager
    def connect(self) -> Iterator[Connection]:
        """Yield a SQLAlchemy connection and close it cleanly."""
        with self.engine.connect() as conn:
            yield conn

    def test_connection(self) -> bool:
        """Verify database connectivity with a lightweight SELECT 1 check."""
        try:
            with self.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def dispose(self) -> None:
        """Dispose underlying connection pool."""
        self.engine.dispose()
