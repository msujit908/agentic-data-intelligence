"""Schema document generation from discovered database metadata."""

from typing import Any

from pydantic import BaseModel, Field

from database.schema_inspector import DatabaseSchema, TableSchema


class SchemaDocument(BaseModel):
    """Structured document representing a table, relationship, or SQL example."""

    doc_id: str
    table_name: str
    doc_type: str = "table_schema"
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SchemaIngestor:
    """Converts DatabaseSchema and optional domain knowledge into RAG documents."""

    def ingest_schema(
        self,
        schema: DatabaseSchema,
        business_glossary: dict[str, str] | None = None,
        example_queries: list[dict[str, str]] | None = None,
    ) -> list[SchemaDocument]:
        """Generate structured documents for each table, glossary term, and SQL example."""
        docs: list[SchemaDocument] = []

        for table in schema.tables:
            docs.append(self._build_table_document(table))

        if business_glossary:
            for term, definition in business_glossary.items():
                docs.append(
                    SchemaDocument(
                        doc_id=f"glossary:{term.lower().replace(' ', '_')}",
                        table_name="__glossary__",
                        doc_type="glossary",
                        content=f"Business Term: {term}\nDefinition: {definition}",
                        metadata={"term": term},
                    )
                )

        if example_queries:
            for idx, ex in enumerate(example_queries):
                q = ex.get("question", "")
                sql = ex.get("sql", "")
                tbl = ex.get("table", "__examples__")
                docs.append(
                    SchemaDocument(
                        doc_id=f"example:{idx}",
                        table_name=tbl,
                        doc_type="example_sql",
                        content=f"Example Question: {q}\nReference SQL:\n{sql}",
                        metadata={"question": q},
                    )
                )

        return docs

    def _build_table_document(self, table: TableSchema) -> SchemaDocument:
        lines: list[str] = [f"Table: {table.table_name}"]
        if table.description:
            lines.append(f"Description: {table.description}")
        if table.row_count is not None:
            lines.append(f"Approximate Row Count: {table.row_count}")

        lines.append("Columns:")
        col_names: list[str] = []
        for col in table.columns:
            col_names.append(col.name)
            flags: list[str] = []
            if col.primary_key:
                flags.append("PRIMARY KEY")
            if not col.nullable:
                flags.append("NOT NULL")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            desc_str = f" - {col.description}" if col.description else ""
            lines.append(f"  - {col.name} ({col.data_type}){flag_str}{desc_str}")

        if table.foreign_keys:
            lines.append("Relationships (Foreign Keys):")
            for fk in table.foreign_keys:
                src = ", ".join(fk.constrained_columns)
                dst = ", ".join(fk.referred_columns)
                lines.append(
                    f"  - {table.table_name}.{src} -> {fk.referred_table}.{dst}"
                )

        if table.sample_rows:
            lines.append("Sample Rows:")
            for row in table.sample_rows[:2]:
                lines.append(f"  - {row}")

        return SchemaDocument(
            doc_id=f"table:{table.table_name}",
            table_name=table.table_name,
            doc_type="table_schema",
            content="\n".join(lines),
            metadata={
                "table_name": table.table_name,
                "columns": col_names,
                "row_count": table.row_count,
            },
        )
