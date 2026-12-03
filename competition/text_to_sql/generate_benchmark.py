#!/usr/bin/env python
"""Generate the compositional SQLite text-to-SQL benchmark used by the Halo competition submission."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import date, timedelta
from pathlib import Path

SCHEMA_SQL = """CREATE TABLE customers (
  customer_id INTEGER PRIMARY KEY,
  full_name TEXT NOT NULL,
  region TEXT NOT NULL,
  segment TEXT NOT NULL,
  signup_date TEXT NOT NULL
);
CREATE TABLE products (
  product_id INTEGER PRIMARY KEY,
  product_name TEXT NOT NULL,
  category TEXT NOT NULL,
  unit_price REAL NOT NULL,
  launch_date TEXT NOT NULL
);
CREATE TABLE orders (
  order_id INTEGER PRIMARY KEY,
  customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
  order_date TEXT NOT NULL,
  status TEXT NOT NULL,
  channel TEXT NOT NULL
);
CREATE TABLE order_items (
  order_item_id INTEGER PRIMARY KEY,
  order_id INTEGER NOT NULL REFERENCES orders(order_id),
  product_id INTEGER NOT NULL REFERENCES products(product_id),
  quantity INTEGER NOT NULL,
  unit_price REAL NOT NULL
);"""

REGIONS = ["North", "South", "East", "West", "Central", "Pacific"]
SEGMENTS = ["consumer", "business", "enterprise", "education"]
CATEGORIES = ["audio", "home", "fitness", "office", "outdoor", "gaming"]
STATUSES = ["completed", "pending", "cancelled", "refunded"]
CHANNELS = ["web", "mobile", "partner", "store"]
FIRST_NAMES = [
    "Avery",
    "Blake",
    "Casey",
    "Devon",
    "Emerson",
    "Finley",
    "Harper",
    "Jordan",
    "Kai",
    "Logan",
    "Morgan",
    "Noor",
    "Parker",
    "Quinn",
    "Riley",
    "Rowan",
    "Sawyer",
    "Skyler",
    "Tatum",
    "Wren",
]
LAST_NAMES = [
    "Alvarez",
    "Bennett",
    "Chen",
    "Diaz",
    "Ellis",
    "Foster",
    "Garcia",
    "Hughes",
    "Ivers",
    "Jones",
    "Kim",
    "Lopez",
    "Meyer",
    "Nguyen",
    "Ortiz",
    "Patel",
    "Reed",
    "Singh",
    "Turner",
    "Walker",
]
PRODUCT_WORDS = {
    "audio": ["Aurora Earbuds", "Echo Speaker", "Tempo Headphones", "Wave Microphone"],
    "home": ["Nest Lamp", "Hearth Kettle", "Aria Diffuser", "Haven Vacuum"],
    "fitness": ["Pulse Band", "Trail Rope", "Core Mat", "Stride Sensor"],
    "office": ["Focus Timer", "Ledger Notebook", "Desk Dock", "Ergo Stand"],
    "outdoor": ["Summit Pack", "Northstar Bottle", "Trek Stove", "Compass Light"],
    "gaming": ["Pixel Controller", "Nova Mouse", "Arcade Pad", "Vector Keyboard"],
}
INSTRUCTION = (
    "Write one SQLite query that answers the question. Use only the schema shown, return only SQL, "
    "and do not include markdown or explanation."
)


def quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def iso(d: date) -> str:
    return d.isoformat()


def random_date(rng: random.Random, start: date, end: date) -> date:
    return start + timedelta(days=rng.randint(0, (end - start).days))


def schema_sql_for_variant(schema_variant: int) -> str:
    schema = SCHEMA_SQL
    if schema_variant == 1:
        schema = schema.replace(
            "signup_date TEXT NOT NULL\n);", "signup_date TEXT NOT NULL,\n  loyalty_tier TEXT NOT NULL\n);"
        )
        schema = schema.replace(
            "launch_date TEXT NOT NULL\n);", "launch_date TEXT NOT NULL,\n  is_active INTEGER NOT NULL\n);"
        )
    elif schema_variant == 2:
        schema = schema.replace("channel TEXT NOT NULL\n);", "channel TEXT NOT NULL,\n  tax_rate REAL NOT NULL\n);")
        schema = schema.replace(
            "quantity INTEGER NOT NULL,\n  unit_price REAL NOT NULL\n);",
            "quantity INTEGER NOT NULL,\n  unit_price REAL NOT NULL,\n  discount_pct REAL NOT NULL\n);",
        )
    elif schema_variant == 3:
        schema = schema.replace(
            "signup_date TEXT NOT NULL\n);", "signup_date TEXT NOT NULL,\n  account_manager TEXT NOT NULL\n);"
        )
        schema = schema.replace(
            "launch_date TEXT NOT NULL\n);", "launch_date TEXT NOT NULL,\n  supplier TEXT NOT NULL\n);"
        )
        schema = schema.replace(
            "channel TEXT NOT NULL\n);", "channel TEXT NOT NULL,\n  expedited INTEGER NOT NULL\n);"
        )
    return schema


def build_database(seed: int, schema_variant: int = 0) -> dict:
    rng = random.Random(seed)
    customers = []
    for customer_id in range(1, 29):
        customers.append(
            {
                "customer_id": customer_id,
                "full_name": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
                "region": rng.choice(REGIONS),
                "segment": rng.choice(SEGMENTS),
                "signup_date": iso(random_date(rng, date(2022, 1, 1), date(2024, 12, 31))),
            }
        )

    products = []
    product_id = 1
    for category in CATEGORIES:
        for offset, word in enumerate(PRODUCT_WORDS[category]):
            products.append(
                {
                    "product_id": product_id,
                    "product_name": f"{word} {rng.choice(['S', 'M', 'Pro', 'Plus']) if offset % 2 else rng.choice(['One', 'Two', 'Max'])}",
                    "category": category,
                    "unit_price": round(rng.uniform(18.0, 220.0), 2),
                    "launch_date": iso(random_date(rng, date(2021, 1, 1), date(2024, 6, 30))),
                }
            )
            product_id += 1

    orders = []
    order_items = []
    order_item_id = 1
    for order_id in range(1, 121):
        status = rng.choices(STATUSES, weights=[72, 10, 10, 8], k=1)[0]
        order = {
            "order_id": order_id,
            "customer_id": rng.choice(customers)["customer_id"],
            "order_date": iso(random_date(rng, date(2024, 1, 1), date(2025, 10, 31))),
            "status": status,
            "channel": rng.choice(CHANNELS),
        }
        orders.append(order)
        for _ in range(rng.randint(1, 4)):
            product = rng.choice(products)
            order_items.append(
                {
                    "order_item_id": order_item_id,
                    "order_id": order_id,
                    "product_id": product["product_id"],
                    "quantity": rng.randint(1, 5),
                    "unit_price": round(product["unit_price"] * rng.uniform(0.88, 1.12), 2),
                }
            )
            order_item_id += 1
    if schema_variant == 1:
        for row in customers:
            row["loyalty_tier"] = rng.choice(["bronze", "silver", "gold"])
        for row in products:
            row["is_active"] = rng.choice([0, 1])
    elif schema_variant == 2:
        for row in orders:
            row["tax_rate"] = rng.choice([0.0, 0.05, 0.08])
        for row in order_items:
            row["discount_pct"] = rng.choice([0.0, 5.0, 10.0, 15.0])
    elif schema_variant == 3:
        for row in customers:
            row["account_manager"] = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        for row in products:
            row["supplier"] = rng.choice(["Northwind", "Fabrikam", "Contoso", "Acme"])
        for row in orders:
            row["expedited"] = rng.choice([0, 1])
    return {
        "db_id": f"db_{seed:05d}",
        "schema_variant": schema_variant,
        "schema_sql": schema_sql_for_variant(schema_variant),
        "tables": {
            "customers": customers,
            "products": products,
            "orders": orders,
            "order_items": order_items,
        },
    }


def date_window(rng: random.Random) -> tuple[str, str]:
    start = random_date(rng, date(2024, 1, 1), date(2025, 5, 31))
    end = min(start + timedelta(days=rng.randint(90, 270)), date(2025, 10, 31))
    return iso(start), iso(end)


def revenue_by_region(rng: random.Random) -> tuple[str, str, str]:
    start, end = date_window(rng)
    status = rng.choice(["completed", "refunded"])
    question = (
        f"For {status} orders placed between {start} and {end}, what was the total revenue by customer region? "
        "Show the region and revenue, highest first."
    )
    sql = f"""SELECT c.region, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_revenue
FROM orders o
JOIN customers c ON c.customer_id = o.customer_id
JOIN order_items oi ON oi.order_id = o.order_id
WHERE o.status = {quote(status)} AND o.order_date BETWEEN {quote(start)} AND {quote(end)}
GROUP BY c.region
ORDER BY total_revenue DESC;"""
    return "revenue_by_region", question, sql


def top_products(rng: random.Random) -> tuple[str, str, str]:
    start, end = date_window(rng)
    category = rng.choice(CATEGORIES)
    limit = rng.choice([3, 5])
    question = (
        f"Between {start} and {end}, which {limit} {category} products had the highest completed-order revenue? "
        "Include product name, units sold, and revenue."
    )
    sql = f"""SELECT p.product_name, SUM(oi.quantity) AS units_sold,
       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
FROM products p
JOIN order_items oi ON oi.product_id = p.product_id
JOIN orders o ON o.order_id = oi.order_id
WHERE p.category = {quote(category)} AND o.status = 'completed'
  AND o.order_date BETWEEN {quote(start)} AND {quote(end)}
GROUP BY p.product_id, p.product_name
ORDER BY revenue DESC, units_sold DESC, p.product_name
LIMIT {limit};"""
    return "top_products", question, sql


def repeat_customers(rng: random.Random) -> tuple[str, str, str]:
    start, end = date_window(rng)
    minimum = rng.choice([2, 3, 4])
    region = rng.choice(REGIONS)
    question = (
        f"Which customers in the {region} region placed at least {minimum} completed orders between {start} and {end}? "
        "Show customer name and order count, most orders first."
    )
    sql = f"""SELECT c.full_name, COUNT(DISTINCT o.order_id) AS order_count
FROM customers c
JOIN orders o ON o.customer_id = c.customer_id
WHERE c.region = {quote(region)} AND o.status = 'completed'
  AND o.order_date BETWEEN {quote(start)} AND {quote(end)}
GROUP BY c.customer_id, c.full_name
HAVING COUNT(DISTINCT o.order_id) >= {minimum}
ORDER BY order_count DESC, c.full_name;"""
    return "repeat_customers", question, sql


def average_order_value(rng: random.Random) -> tuple[str, str, str]:
    start, end = date_window(rng)
    segment = rng.choice(SEGMENTS)
    question = (
        f"What was the average completed-order value for {segment} customers between {start} and {end}, "
        "grouped by customer region? Include only orders and round the average to two decimals."
    )
    sql = f"""WITH order_values AS (
  SELECT o.order_id, c.region, SUM(oi.quantity * oi.unit_price) AS order_value
  FROM orders o
  JOIN customers c ON c.customer_id = o.customer_id
  JOIN order_items oi ON oi.order_id = o.order_id
  WHERE c.segment = {quote(segment)} AND o.status = 'completed'
    AND o.order_date BETWEEN {quote(start)} AND {quote(end)}
  GROUP BY o.order_id, c.region
)
SELECT region, ROUND(AVG(order_value), 2) AS average_order_value, COUNT(*) AS included_orders
FROM order_values
GROUP BY region
ORDER BY average_order_value DESC;"""
    return "average_order_value", question, sql


def unsold_products(rng: random.Random) -> tuple[str, str, str]:
    start, end = date_window(rng)
    category = rng.choice(CATEGORIES)
    question = (
        f"Which {category} products had no completed order item between {start} and {end}? "
        "Show product name and launch date alphabetically."
    )
    sql = f"""SELECT p.product_name, p.launch_date
FROM products p
WHERE p.category = {quote(category)}
  AND NOT EXISTS (
    SELECT 1
    FROM order_items oi
    JOIN orders o ON o.order_id = oi.order_id
    WHERE oi.product_id = p.product_id AND o.status = 'completed'
      AND o.order_date BETWEEN {quote(start)} AND {quote(end)}
  )
ORDER BY p.product_name;"""
    return "unsold_products", question, sql


def first_order_cohorts(rng: random.Random) -> tuple[str, str, str]:
    region = rng.choice(REGIONS)
    question = (
        f"For customers in the {region} region, how many had their first completed order in each calendar month? "
        "Show month and customer count chronologically."
    )
    sql = f"""WITH first_orders AS (
  SELECT c.customer_id, MIN(o.order_date) AS first_order_date
  FROM customers c
  JOIN orders o ON o.customer_id = c.customer_id
  WHERE c.region = {quote(region)} AND o.status = 'completed'
  GROUP BY c.customer_id
)
SELECT strftime('%Y-%m', first_order_date) AS first_order_month, COUNT(*) AS customers
FROM first_orders
GROUP BY first_order_month
ORDER BY first_order_month;"""
    return "first_order_cohorts", question, sql


def channel_mix(rng: random.Random) -> tuple[str, str, str]:
    start, end = date_window(rng)
    category = rng.choice(CATEGORIES)
    question = (
        f"For completed orders containing {category} products between {start} and {end}, compare sales channels. "
        "Show channel, distinct orders, and revenue descending by revenue."
    )
    sql = f"""SELECT o.channel, COUNT(DISTINCT o.order_id) AS order_count,
       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
FROM orders o
JOIN order_items oi ON oi.order_id = o.order_id
JOIN products p ON p.product_id = oi.product_id
WHERE p.category = {quote(category)} AND o.status = 'completed'
  AND o.order_date BETWEEN {quote(start)} AND {quote(end)}
GROUP BY o.channel
ORDER BY revenue DESC, o.channel;"""
    return "channel_mix", question, sql


def top_customer_per_region(rng: random.Random) -> tuple[str, str, str]:
    start, end = date_window(rng)
    question = (
        f"Between {start} and {end}, who was the highest-spending completed-order customer in each region? "
        "Show region, customer name, and spend."
    )
    sql = f"""WITH customer_spend AS (
  SELECT c.region, c.full_name, SUM(oi.quantity * oi.unit_price) AS spend
  FROM customers c
  JOIN orders o ON o.customer_id = c.customer_id
  JOIN order_items oi ON oi.order_id = o.order_id
  WHERE o.status = 'completed' AND o.order_date BETWEEN {quote(start)} AND {quote(end)}
  GROUP BY c.region, c.customer_id, c.full_name
), ranked AS (
  SELECT *, ROW_NUMBER() OVER (PARTITION BY region ORDER BY spend DESC, full_name) AS rn
  FROM customer_spend
)
SELECT region, full_name, ROUND(spend, 2) AS spend
FROM ranked
WHERE rn = 1
ORDER BY region;"""
    return "top_customer_per_region", question, sql


def repeat_customer_rate(rng: random.Random) -> tuple[str, str, str]:
    start, end = date_window(rng)
    segment = rng.choice(SEGMENTS)
    question = (
        f"Among {segment} customers with at least one completed order between {start} and {end}, "
        "what percentage placed two or more completed orders? Return one row with the percentage."
    )
    sql = f"""WITH order_counts AS (
  SELECT c.customer_id, COUNT(DISTINCT o.order_id) AS order_count
  FROM customers c
  JOIN orders o ON o.customer_id = c.customer_id
  WHERE c.segment = {quote(segment)} AND o.status = 'completed'
    AND o.order_date BETWEEN {quote(start)} AND {quote(end)}
  GROUP BY c.customer_id
)
SELECT ROUND(100.0 * SUM(CASE WHEN order_count >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS repeat_customer_pct
FROM order_counts;"""
    return "repeat_customer_rate", question, sql


def category_rank_by_region(rng: random.Random) -> tuple[str, str, str]:
    start, end = date_window(rng)
    region = rng.choice(REGIONS)
    question = (
        f"In the {region} region between {start} and {end}, rank product categories by completed-order revenue. "
        "Show category, revenue, and rank."
    )
    sql = f"""WITH category_revenue AS (
  SELECT p.category, SUM(oi.quantity * oi.unit_price) AS revenue
  FROM products p
  JOIN order_items oi ON oi.product_id = p.product_id
  JOIN orders o ON o.order_id = oi.order_id
  JOIN customers c ON c.customer_id = o.customer_id
  WHERE c.region = {quote(region)} AND o.status = 'completed'
    AND o.order_date BETWEEN {quote(start)} AND {quote(end)}
  GROUP BY p.category
)
SELECT category, ROUND(revenue, 2) AS revenue,
       RANK() OVER (ORDER BY revenue DESC, category) AS revenue_rank
FROM category_revenue
ORDER BY revenue_rank, category;"""
    return "category_rank_by_region", question, sql


def returning_after_gap(rng: random.Random) -> tuple[str, str, str]:
    midpoint = iso(random_date(rng, date(2024, 6, 1), date(2025, 3, 31)))
    question = (
        f"Which customers completed an order before {midpoint}, had no completed order in the 90 days after {midpoint}, "
        "and then completed another order later? Show customer name and region alphabetically."
    )
    sql = f"""WITH first_phase AS (
  SELECT DISTINCT c.customer_id, c.full_name, c.region
  FROM customers c
  JOIN orders o ON o.customer_id = c.customer_id
  WHERE o.status = 'completed' AND o.order_date < {quote(midpoint)}
), later_orders AS (
  SELECT DISTINCT customer_id
  FROM orders
  WHERE status = 'completed' AND order_date > date({quote(midpoint)}, '+90 days')
)
SELECT fp.full_name, fp.region
FROM first_phase fp
JOIN later_orders lo ON lo.customer_id = fp.customer_id
WHERE NOT EXISTS (
  SELECT 1 FROM orders o
  WHERE o.customer_id = fp.customer_id AND o.status = 'completed'
    AND o.order_date BETWEEN {quote(midpoint)} AND date({quote(midpoint)}, '+90 days')
)
ORDER BY fp.full_name;"""
    return "returning_after_gap", question, sql


def multi_item_high_value_orders(rng: random.Random) -> tuple[str, str, str]:
    distinct_products = rng.choice([2, 3])
    minimum_total = rng.choice([150, 250, 400])
    question = (
        f"Find completed orders containing at least {distinct_products} distinct products and totaling at least "
        f"{minimum_total} dollars. Show order id, order date, distinct product count, and order total, highest total first."
    )
    sql = f"""SELECT o.order_id, o.order_date, COUNT(DISTINCT oi.product_id) AS distinct_products,
       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS order_total
FROM orders o
JOIN order_items oi ON oi.order_id = o.order_id
WHERE o.status = 'completed'
GROUP BY o.order_id, o.order_date
HAVING COUNT(DISTINCT oi.product_id) >= {distinct_products}
   AND SUM(oi.quantity * oi.unit_price) >= {minimum_total}
ORDER BY order_total DESC, o.order_id;"""
    return "multi_item_high_value_orders", question, sql


TRAIN_GENERATORS: tuple[Callable[[random.Random], tuple[str, str, str]], ...] = (
    revenue_by_region,
    top_products,
    repeat_customers,
    average_order_value,
    unsold_products,
    first_order_cohorts,
    channel_mix,
    top_customer_per_region,
)
EVAL_GENERATORS: tuple[Callable[[random.Random], tuple[str, str, str]], ...] = (
    repeat_customer_rate,
    category_rank_by_region,
    returning_after_gap,
    multi_item_high_value_orders,
)


def user_prompt(schema_sql: str, question: str) -> str:
    return f"{INSTRUCTION}\n\nSchema:\n{schema_sql}\n\nQuestion: {question}"


def make_query_row(
    db: dict, generator: Callable[[random.Random], tuple[str, str, str]], rng: random.Random, ordinal: int
) -> dict:
    family, question, sql = generator(rng)
    row_id = f"{db['db_id']}_{family}_{ordinal:04d}"
    prompt = user_prompt(db["schema_sql"], question)
    return {
        "id": row_id,
        "db_id": db["db_id"],
        "family": family,
        "question": question,
        "sql": sql,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": sql},
        ],
    }


def insert_database(conn: sqlite3.Connection, db: dict) -> None:
    conn.executescript(db["schema_sql"])
    for table, rows in db["tables"].items():
        if not rows:
            continue
        columns = list(rows[0])
        placeholders = ", ".join("?" for _ in columns)
        column_sql = ", ".join(columns)
        conn.executemany(
            f"INSERT INTO {table} ({column_sql}) VALUES ({placeholders})",
            [[row[column] for column in columns] for row in rows],
        )


def execute_canonical(db: dict, sql: str) -> tuple[bool, int, str]:
    conn = sqlite3.connect(":memory:")
    try:
        insert_database(conn, db)
        rows = conn.execute(sql).fetchall()
        return True, len(rows), ""
    except sqlite3.Error as exc:
        return False, 0, str(exc)
    finally:
        conn.close()


def rows_digest(rows: Iterable[dict]) -> str:
    canonical = json.dumps(list(rows), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            count += 1
    return count


def generate_benchmark(out: Path, *, train_rows: int, eval_rows: int, database_count: int, seed: int) -> dict:
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    train_databases = [
        build_database(seed * 1000 + index, schema_variant=index % 2) for index in range(database_count)
    ]
    eval_databases = [
        build_database(seed * 1000 + database_count + index, schema_variant=2 + (index % 2))
        for index in range(database_count)
    ]
    databases = train_databases + eval_databases
    train = []
    eval_rows_out = []
    failures = []

    for index in range(train_rows):
        db = train_databases[rng.randrange(len(train_databases))]
        generator = TRAIN_GENERATORS[index % len(TRAIN_GENERATORS)]
        row = make_query_row(db, generator, rng, index)
        ok, result_count, error = execute_canonical(db, row["sql"])
        if not ok:
            failures.append({"id": row["id"], "error": error})
        row["canonical_result_count"] = result_count
        train.append(row)

    for index in range(eval_rows):
        db = eval_databases[rng.randrange(len(eval_databases))]
        generator = EVAL_GENERATORS[index % len(EVAL_GENERATORS)]
        row = make_query_row(db, generator, rng, index)
        ok, result_count, error = execute_canonical(db, row["sql"])
        if not ok:
            failures.append({"id": row["id"], "error": error})
        row["canonical_result_count"] = result_count
        eval_rows_out.append(row)

    db_rows = [
        {
            "db_id": db["db_id"],
            "split": "train" if db in train_databases else "eval",
            "schema_variant": db["schema_variant"],
            "schema_sql": db["schema_sql"],
            "tables_json": json.dumps(db["tables"], sort_keys=True, separators=(",", ":")),
        }
        for db in databases
    ]
    counts = {
        "train": write_jsonl(out / "train.jsonl", train),
        "eval": write_jsonl(out / "eval.jsonl", eval_rows_out),
        "databases": write_jsonl(out / "databases.jsonl", db_rows),
    }
    train_pairs = {(row["question"], row["sql"]) for row in train}
    eval_pairs = {(row["question"], row["sql"]) for row in eval_rows_out}
    audit = {
        "seed": seed,
        "counts": counts,
        "train_families": dict(sorted(Counter(row["family"] for row in train).items())),
        "eval_families": dict(sorted(Counter(row["family"] for row in eval_rows_out).items())),
        "train_eval_exact_overlap": len(train_pairs & eval_pairs),
        "train_eval_database_overlap": len(
            {db["db_id"] for db in train_databases} & {db["db_id"] for db in eval_databases}
        ),
        "train_schema_variants": sorted({db["schema_variant"] for db in train_databases}),
        "eval_schema_variants": sorted({db["schema_variant"] for db in eval_databases}),
        "canonical_sql_failures": failures,
        "train_digest": rows_digest(train),
        "eval_digest": rows_digest(eval_rows_out),
        "database_digest": rows_digest(db_rows),
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=20_000)
    parser.add_argument("--eval-rows", type=int, default=500)
    parser.add_argument("--databases", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    audit = generate_benchmark(
        args.out,
        train_rows=args.train_rows,
        eval_rows=args.eval_rows,
        database_count=args.databases,
        seed=args.seed,
    )
    sys.stdout.write(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    return (
        1
        if audit["canonical_sql_failures"] or audit["train_eval_exact_overlap"] or audit["train_eval_database_overlap"]
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
