"""Phase 1 tests: configuration, logging, sample database, and FastAPI health endpoint."""

import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.logging_config import setup_logging
from app.main import create_app
from scripts.init_sample_db import build_sample_database


def test_settings_defaults() -> None:
    """Verify default settings load without secrets."""
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.app_name == "Agentic Data Intelligence"
    assert settings.db_type in {"sqlite", "duckdb", "postgresql"}
    assert settings.max_query_rows > 0
    assert settings.llm_provider == "mock"


def test_settings_database_url_sqlite() -> None:
    """Verify SQLite URL builder."""
    s = Settings(db_type="sqlite", db_path="datasets/sample_sales.db")
    assert s.get_database_url() == "sqlite:///datasets/sample_sales.db"


def test_logging_setup(tmp_path: Path) -> None:
    """Verify logger initializes and writes to file when requested."""
    log_file = tmp_path / "app.log"
    logger = setup_logging(level="INFO", log_file=log_file)
    logger.info("Phase 1 logging check")
    assert log_file.exists()
    assert "Phase 1 logging check" in log_file.read_text(encoding="utf-8")


def test_sample_database_creation(tmp_path: Path) -> None:
    """Verify deterministic sample database creation and expected tables/rows."""
    db_file = tmp_path / "test_sales.db"
    created = build_sample_database(db_path=db_file)
    assert created.exists()

    conn = sqlite3.connect(created)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        assert tables == {"regions", "customers", "products", "orders", "order_items"}

        order_count = conn.execute("SELECT COUNT(*) FROM orders;").fetchone()[0]
        item_count = conn.execute("SELECT COUNT(*) FROM order_items;").fetchone()[0]
        assert order_count == 240
        assert item_count >= 240
    finally:
        conn.close()


def test_health_endpoint() -> None:
    """Verify FastAPI /api/v1/health responds with HTTP 200 and expected fields."""
    app = create_app()
    client = TestClient(app)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app_name"] == "Agentic Data Intelligence"
    assert payload["db_type"] == "sqlite"
