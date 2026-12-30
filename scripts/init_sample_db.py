"""Initialize a deterministic SQLite sample sales database for development and testing."""

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path


SCHEMA_SQL = """
DROP TABLE IF EXISTS order_items;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS customers;
DROP TABLE IF EXISTS regions;

CREATE TABLE regions (
    region_id INTEGER PRIMARY KEY,
    region_name TEXT NOT NULL UNIQUE,
    country TEXT NOT NULL
);

CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    customer_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    segment TEXT NOT NULL,
    region_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (region_id) REFERENCES regions(region_id)
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_price REAL NOT NULL,
    unit_cost REAL NOT NULL
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    order_date TEXT NOT NULL,
    status TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    discount REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (order_id) REFERENCES orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);
"""


def build_sample_database(db_path: Path = Path("datasets/sample_sales.db")) -> Path:
    """Create and populate the sample relational sales database deterministically."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(SCHEMA_SQL)

        regions = [
            (1, "North America", "USA"),
            (2, "Europe", "Germany"),
            (3, "Asia Pacific", "Singapore"),
            (4, "Latin America", "Brazil"),
        ]
        conn.executemany("INSERT INTO regions VALUES (?, ?, ?);", regions)

        segments = ["Enterprise", "Mid-Market", "SMB"]
        customers = [
            (
                i,
                f"Customer {i:02d}",
                f"customer{i:02d}@example.com",
                segments[i % len(segments)],
                ((i - 1) % len(regions)) + 1,
                f"2023-{(i % 12) + 1:02d}-15",
            )
            for i in range(1, 25)
        ]
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?);", customers)

        products = [
            (1, "Cloud Analytics Suite", "Software", 499.0, 120.0),
            (2, "Data Pipeline Pro", "Software", 299.0, 80.0),
            (3, "Edge Sensor Hub", "Hardware", 199.0, 110.0),
            (4, "Enterprise GPU Node", "Hardware", 1499.0, 950.0),
            (5, "SQL Copilot Seat", "Software", 49.0, 10.0),
            (6, "Smart Telemetry Kit", "Hardware", 129.0, 70.0),
            (7, "Governance Add-on", "Software", 199.0, 40.0),
            (8, "MLops Starter Pack", "Software", 399.0, 100.0),
            (9, "Storage Array Mini", "Hardware", 699.0, 430.0),
            (10, "Streaming Connector", "Software", 149.0, 35.0),
            (11, "BI Dashboard License", "Software", 89.0, 18.0),
            (12, "IoT Gateway Basic", "Hardware", 99.0, 55.0),
        ]
        conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?);", products)

        start_date = date(2024, 1, 1)
        end_date = date(2025, 12, 31)
        total_days = (end_date - start_date).days

        orders: list[tuple[int, int, str, str]] = []
        order_items: list[tuple[int, int, int, int, float]] = []
        item_id = 1

        for order_id in range(1, 241):
            cust_id = rng.randint(1, len(customers))
            # Make customers 1-3 purchase less in 2025 to support churn/decrease queries
            if cust_id <= 3 and order_id > 120:
                order_dt = start_date + timedelta(days=rng.randint(0, 360))
            else:
                order_dt = start_date + timedelta(days=rng.randint(0, total_days))

            status = "completed" if rng.random() < 0.92 else "cancelled"
            orders.append((order_id, cust_id, order_dt.isoformat(), status))

            num_items = rng.randint(1, 3)
            chosen_products = rng.sample(range(1, len(products) + 1), num_items)
            for prod_id in chosen_products:
                qty = rng.randint(1, 8)
                # Inject an intentional spike in Nov 2025 for anomaly detection tests
                if order_dt.year == 2025 and order_dt.month == 11:
                    qty *= 3
                discount = rng.choice([0.0, 0.0, 0.05, 0.10, 0.15])
                order_items.append((item_id, order_id, prod_id, qty, discount))
                item_id += 1

        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?);", orders)
        conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?);", order_items)
        conn.commit()
    finally:
        conn.close()

    return db_path


if __name__ == "__main__":
    created = build_sample_database()
    print(f"Sample database initialized at: {created.resolve()}")
