"""Phase 2 tests: database connectors, schema inspection, SQLGlot validation, safe execution, and hybrid RAG."""

from pathlib import Path

from app.config import Settings
from database.connection import DatabaseConnector
from database.query_validator import QueryValidator
from database.safe_executor import SafeExecutor
from database.schema_inspector import SchemaInspector
from rag.hybrid_search import HybridRetriever
from rag.ingestion import SchemaIngestor
from rag.reranker import SchemaReranker
from scripts.init_sample_db import build_sample_database


def _make_connector(tmp_path: Path) -> tuple[DatabaseConnector, Settings]:
    db_file = tmp_path / "phase2_sales.db"
    build_sample_database(db_path=db_file)
    settings = Settings(db_type="sqlite", db_path=str(db_file), max_query_rows=50)
    return DatabaseConnector(settings=settings, read_only=True), settings


def test_database_connection_and_schema_inspection(tmp_path: Path) -> None:
    """Verify connection test and schema extraction of tables, columns, and foreign keys."""
    connector, _ = _make_connector(tmp_path)
    try:
        assert connector.test_connection() is True
        inspector = SchemaInspector(connector)
        schema = inspector.inspect_schema(include_sample_rows=True, sample_limit=2)

        table_names = set(schema.get_table_names())
        assert table_names == {"regions", "customers", "products", "orders", "order_items"}

        orders_tbl = schema.get_table("orders")
        assert orders_tbl is not None
        assert orders_tbl.row_count == 240
        assert any(fk.referred_table == "customers" for fk in orders_tbl.foreign_keys)
    finally:
        connector.dispose()


def test_sqlglot_validation_allows_and_blocks(tmp_path: Path) -> None:
    """Verify SQLGlot validator allows safe SELECT/CTE and rejects destructive/unsafe SQL."""
    connector, settings = _make_connector(tmp_path)
    try:
        schema = SchemaInspector(connector).inspect_schema(include_sample_rows=False)
        validator = QueryValidator(
            dialect="sqlite",
            allowed_tables=set(schema.get_table_names()),
            table_columns=schema.get_table_column_map(),
            max_rows=settings.max_query_rows,
        )

        # Valid SELECT without LIMIT -> auto-injected LIMIT
        res_ok = validator.validate("SELECT product_name, unit_price FROM products")
        assert res_ok.is_valid is True
        assert "LIMIT 50" in res_ok.sanitized_sql.upper()

        # Valid CTE
        res_cte = validator.validate(
            "WITH top_p AS (SELECT product_id, product_name FROM products) "
            "SELECT * FROM top_p LIMIT 5"
        )
        assert res_cte.is_valid is True

        # Reject destructive SQL & multi-statement & unknown table
        for bad_sql in [
            "DROP TABLE orders;",
            "DELETE FROM customers WHERE customer_id = 1;",
            "INSERT INTO regions VALUES (99, 'X', 'Y');",
            "SELECT * FROM products; DROP TABLE orders;",
            "SELECT * FROM secret_users;",
        ]:
            bad_res = validator.validate(bad_sql)
            assert bad_res.is_valid is False
            assert len(bad_res.errors) >= 1
    finally:
        connector.dispose()


def test_safe_executor(tmp_path: Path) -> None:
    """Verify SafeExecutor executes valid SQL and blocks writes."""
    connector, settings = _make_connector(tmp_path)
    try:
        schema = SchemaInspector(connector).inspect_schema(include_sample_rows=False)
        validator = QueryValidator(
            dialect="sqlite",
            allowed_tables=set(schema.get_table_names()),
            table_columns=schema.get_table_column_map(),
            max_rows=settings.max_query_rows,
        )
        executor = SafeExecutor(connector, validator, max_rows=settings.max_query_rows)

        ok = executor.execute(
            "SELECT region_name, country FROM regions ORDER BY region_id"
        )
        assert ok.success is True
        assert ok.row_count == 4
        assert ok.columns == ["region_name", "country"]

        blocked = executor.execute("UPDATE products SET unit_price = 0")
        assert blocked.success is False
        assert blocked.error is not None
    finally:
        connector.dispose()


def test_hybrid_rag_retrieval_and_reranking(tmp_path: Path) -> None:
    """Verify schema ingestion, FAISS+BM25 hybrid search, and reranking."""
    connector, _ = _make_connector(tmp_path)
    try:
        schema = SchemaInspector(connector).inspect_schema(include_sample_rows=True)
        ingestor = SchemaIngestor()
        docs = ingestor.ingest_schema(
            schema,
            business_glossary={
                "Revenue": "SUM(order_items.quantity * products.unit_price * (1 - order_items.discount))"
            },
        )
        assert len(docs) >= 6

        retriever = HybridRetriever(alpha=0.6)
        indexed_count = retriever.index_documents(docs)
        assert indexed_count >= 6

        hits = retriever.retrieve("Which products generated the highest unit_price revenue?", top_k=5)
        assert len(hits) >= 2
        top_tables = {h.document.table_name for h in hits[:3]}
        assert "products" in top_tables or "order_items" in top_tables

        reranker = SchemaReranker()
        reranked = reranker.rerank("product unit_price category", hits, top_k=3)
        context = reranker.build_context(reranked)
        assert "products" in context
    finally:
        connector.dispose()
