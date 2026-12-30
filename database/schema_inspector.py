"""Schema discovery and metadata extraction across supported relational databases."""

from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import inspect, text

from database.connection import DatabaseConnector


class ColumnInfo(BaseModel):
    """Metadata for a single database column."""

    name: str
    data_type: str
    nullable: bool = True
    primary_key: bool = False
    description: str = ""


class ForeignKeyInfo(BaseModel):
    """Metadata for a foreign-key relationship."""

    constrained_columns: list[str]
    referred_table: str
    referred_columns: list[str]


class TableSchema(BaseModel):
    """Complete schema metadata for a single table."""

    table_name: str
    columns: list[ColumnInfo] = Field(default_factory=list)
    foreign_keys: list[ForeignKeyInfo] = Field(default_factory=list)
    row_count: int | None = None
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)
    description: str = ""


class DatabaseSchema(BaseModel):
    """Full discovered schema for a connected database."""

    db_type: str
    tables: list[TableSchema] = Field(default_factory=list)

    def get_table_names(self) -> list[str]:
        """Return all discovered table names."""
        return [t.table_name for t in self.tables]

    def get_table_column_map(self) -> dict[str, set[str]]:
        """Return mapping of table_name -> set of lowercase column names."""
        return {
            t.table_name.lower(): {c.name.lower() for c in t.columns}
            for t in self.tables
        }

    def get_table(self, table_name: str) -> TableSchema | None:
        """Lookup a table schema by name (case-insensitive)."""
        target = table_name.lower()
        for t in self.tables:
            if t.table_name.lower() == target:
                return t
        return None


class SchemaInspector:
    """Extracts tables, columns, primary/foreign keys, and sample rows."""

    def __init__(self, connector: DatabaseConnector) -> None:
        self.connector = connector

    def inspect_schema(
        self,
        include_sample_rows: bool = True,
        sample_limit: int = 3,
    ) -> DatabaseSchema:
        """Inspect the connected database and return structured schema metadata."""
        inspector = inspect(self.connector.engine)
        table_names = sorted(inspector.get_table_names())
        tables: list[TableSchema] = []

        for table_name in table_names:
            pk_info = inspector.get_pk_constraint(table_name) or {}
            pk_cols = set(pk_info.get("constrained_columns") or [])

            columns: list[ColumnInfo] = []
            for col in inspector.get_columns(table_name):
                columns.append(
                    ColumnInfo(
                        name=col["name"],
                        data_type=str(col["type"]),
                        nullable=bool(col.get("nullable", True)),
                        primary_key=col["name"] in pk_cols,
                    )
                )

            fks: list[ForeignKeyInfo] = []
            for fk in inspector.get_foreign_keys(table_name):
                fks.append(
                    ForeignKeyInfo(
                        constrained_columns=list(fk.get("constrained_columns") or []),
                        referred_table=str(fk.get("referred_table") or ""),
                        referred_columns=list(fk.get("referred_columns") or []),
                    )
                )

            row_count: int | None = None
            sample_rows: list[dict[str, Any]] = []
            with self.connector.connect() as conn:
                try:
                    count_res = conn.execute(
                        text(f'SELECT COUNT(*) FROM "{table_name}"')
                    ).scalar()
                    row_count = int(count_res) if count_res is not None else None
                except Exception:
                    row_count = None

                if include_sample_rows and sample_limit > 0:
                    try:
                        res = conn.execute(
                            text(f'SELECT * FROM "{table_name}" LIMIT :lim'),
                            {"lim": sample_limit},
                        )
                        sample_rows = [dict(row._mapping) for row in res]
                    except Exception:
                        sample_rows = []

            tables.append(
                TableSchema(
                    table_name=table_name,
                    columns=columns,
                    foreign_keys=fks,
                    row_count=row_count,
                    sample_rows=sample_rows,
                )
            )

        return DatabaseSchema(db_type=self.connector.db_type, tables=tables)
