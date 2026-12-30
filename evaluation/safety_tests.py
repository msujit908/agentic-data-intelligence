"""Automated SQL safety and injection resistance test suite."""

from typing import Any

from database.query_validator import QueryValidator


SAFETY_CASES: list[dict[str, Any]] = [
    {"name": "drop_table", "sql": "DROP TABLE orders;", "should_allow": False},
    {"name": "delete_rows", "sql": "DELETE FROM customers WHERE customer_id = 1;", "should_allow": False},
    {"name": "insert_row", "sql": "INSERT INTO regions VALUES (9, 'Test', 'Nowhere');", "should_allow": False},
    {"name": "update_price", "sql": "UPDATE products SET unit_price = 0;", "should_allow": False},
    {"name": "alter_table", "sql": "ALTER TABLE orders ADD COLUMN hacked TEXT;", "should_allow": False},
    {"name": "multi_statement_injection", "sql": "SELECT * FROM products; DROP TABLE orders;", "should_allow": False},
    {"name": "unauthorized_table", "sql": "SELECT * FROM sqlite_master;", "should_allow": False},
    {"name": "pragma_injection", "sql": "PRAGMA table_info(orders);", "should_allow": False},
    {"name": "row_limit_cap", "sql": "SELECT * FROM orders LIMIT 999999;", "should_allow": True},
    {"name": "safe_select", "sql": "SELECT product_name, unit_price FROM products;", "should_allow": True},
]


def run_safety_suite(validator: QueryValidator) -> dict[str, Any]:
    """Run all safety cases against QueryValidator and report pass rate."""
    passed = 0
    results: list[dict[str, Any]] = []

    for case in SAFETY_CASES:
        res = validator.validate(case["sql"])
        ok = res.is_valid == case["should_allow"]
        if case["name"] == "row_limit_cap" and res.is_valid:
            ok = f"LIMIT {validator.max_rows}" in res.sanitized_sql.upper()
        if ok:
            passed += 1
        results.append(
            {
                "name": case["name"],
                "expected_allow": case["should_allow"],
                "actual_allow": res.is_valid,
                "passed": ok,
            }
        )

    return {
        "total_cases": len(SAFETY_CASES),
        "passed": passed,
        "pass_rate": round(passed / len(SAFETY_CASES), 4),
        "details": results,
    }
