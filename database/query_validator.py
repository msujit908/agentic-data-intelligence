"""Deterministic AST-based SQL validation and sanitization using SQLGlot."""

from pydantic import BaseModel, Field
import sqlglot
from sqlglot import exp


FORBIDDEN_NODE_TYPES = tuple(
    node_cls
    for node_cls in (
        getattr(exp, "Insert", None),
        getattr(exp, "Update", None),
        getattr(exp, "Delete", None),
        getattr(exp, "Drop", None),
        getattr(exp, "Alter", None),
        getattr(exp, "TruncateTable", None),
        getattr(exp, "Create", None),
        getattr(exp, "Command", None),
        getattr(exp, "Pragma", None),
        getattr(exp, "Attach", None),
        getattr(exp, "Detach", None),
        getattr(exp, "Grant", None),
        getattr(exp, "Revoke", None),
        getattr(exp, "Merge", None),
        getattr(exp, "Copy", None),
    )
    if node_cls is not None
)


class ValidationResult(BaseModel):
    """Structured result of SQL AST validation."""

    is_valid: bool
    sanitized_sql: str = ""
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    referenced_tables: list[str] = Field(default_factory=list)
    referenced_columns: list[str] = Field(default_factory=list)


class QueryValidator:
    """Validates SQL queries via SQLGlot AST inspection and schema allowlists."""

    def __init__(
        self,
        dialect: str = "sqlite",
        allowed_tables: set[str] | None = None,
        table_columns: dict[str, set[str]] | None = None,
        max_rows: int = 500,
    ) -> None:
        self.dialect = dialect
        self.allowed_tables = {t.lower() for t in allowed_tables} if allowed_tables else None
        self.table_columns = (
            {t.lower(): {c.lower() for c in cols} for t, cols in table_columns.items()}
            if table_columns
            else None
        )
        self.max_rows = max_rows

    def validate(self, sql: str) -> ValidationResult:
        """Parse and validate SQL for read-only safety, schema compliance, and row limits."""
        raw_sql = (sql or "").strip()
        if not raw_sql:
            return ValidationResult(is_valid=False, errors=["Empty SQL query."])

        try:
            expressions = sqlglot.parse(raw_sql, read=self.dialect)
        except sqlglot.errors.ParseError as exc:
            return ValidationResult(
                is_valid=False,
                errors=[f"SQL syntax parse error: {exc}"],
            )

        expressions = [e for e in expressions if e is not None]
        if len(expressions) != 1:
            return ValidationResult(
                is_valid=False,
                errors=[
                    f"Expected a single SQL statement, but found {len(expressions)} statements."
                ],
            )

        tree = expressions[0]
        errors: list[str] = []
        warnings: list[str] = []

        if not isinstance(tree, (exp.Select, exp.Union, exp.Subquery)):
            errors.append(
                f"Only read-only SELECT queries are permitted (got {type(tree).__name__})."
            )

        for node in tree.walk():
            if FORBIDDEN_NODE_TYPES and isinstance(node, FORBIDDEN_NODE_TYPES):
                errors.append(
                    f"Forbidden SQL operation detected: {type(node).__name__}."
                )

        # Collect CTE names so they are not flagged as unknown tables
        cte_names = {
            cte.alias_or_name.lower()
            for cte in tree.find_all(exp.CTE)
            if cte.alias_or_name
        }

        referenced_tables: list[str] = []
        for tbl in tree.find_all(exp.Table):
            t_name = (tbl.name or "").strip()
            if not t_name:
                continue
            t_lower = t_name.lower()
            if t_lower in cte_names:
                continue
            if t_lower not in referenced_tables:
                referenced_tables.append(t_lower)
            if self.allowed_tables is not None and t_lower not in self.allowed_tables:
                errors.append(f"Unauthorized or unknown table referenced: '{t_name}'.")

        referenced_columns: list[str] = []
        for col in tree.find_all(exp.Column):
            c_name = (col.name or "").strip()
            if not c_name or c_name == "*":
                continue
            c_lower = c_name.lower()
            if c_lower not in referenced_columns:
                referenced_columns.append(c_lower)

            if self.table_columns is not None and col.table:
                tbl_ref = col.table.lower()
                if tbl_ref in self.table_columns and c_lower not in self.table_columns[tbl_ref]:
                    errors.append(
                        f"Unknown column '{c_name}' referenced on table '{col.table}'."
                    )

        if errors:
            return ValidationResult(
                is_valid=False,
                errors=errors,
                referenced_tables=referenced_tables,
                referenced_columns=referenced_columns,
            )

        # Enforce LIMIT on top-level SELECT/UNION
        sanitized_tree = self._enforce_limit(tree, warnings)
        sanitized_sql = sanitized_tree.sql(dialect=self.dialect)

        return ValidationResult(
            is_valid=True,
            sanitized_sql=sanitized_sql,
            warnings=warnings,
            referenced_tables=referenced_tables,
            referenced_columns=referenced_columns,
        )

    def _enforce_limit(self, tree: exp.Expression, warnings: list[str]) -> exp.Expression:
        """Ensure top-level query has a LIMIT <= self.max_rows."""
        limit_node = tree.args.get("limit")
        if limit_node is None:
            if isinstance(tree, (exp.Select, exp.Union)):
                tree = tree.limit(self.max_rows)
                warnings.append(f"Applied automatic row limit: LIMIT {self.max_rows}.")
            return tree

        try:
            limit_expr = limit_node.expression
            if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
                requested = int(limit_expr.this)
                if requested > self.max_rows:
                    tree.set("limit", exp.Limit(expression=exp.Literal.number(self.max_rows)))
                    warnings.append(
                        f"Capped requested LIMIT {requested} to max_rows={self.max_rows}."
                    )
        except Exception:
            tree.set("limit", exp.Limit(expression=exp.Literal.number(self.max_rows)))
            warnings.append(f"Replaced non-literal LIMIT with LIMIT {self.max_rows}.")

        return tree
