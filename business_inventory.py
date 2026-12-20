
import sqlite3

from pathlib import Path
from decimal import Decimal, InvalidOperation
from contextlib import contextmanager

import pandas as pd


def inventory_database_path(root, mode):

    filenames = {
        "Demo Mode": "inventory_demo.sqlite3",
        "Real Shop Mode": "inventory_real_shop.sqlite3"
    }

    if mode not in filenames:
        raise ValueError("Unknown application mode.")

    return Path(root) / filenames[mode]


@contextmanager
def inventory_connection(db_path):

    db_path = Path(db_path)

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = sqlite3.connect(
        str(db_path),
        timeout=10
    )

    try:

        conn.execute("PRAGMA foreign_keys = ON")

        with conn:
            yield conn

    finally:

        conn.close()


def initialize_inventory(db_path):

    with inventory_connection(db_path) as conn:

        conn.executescript("""
            CREATE TABLE IF NOT EXISTS inventory_products (
                store_nbr INTEGER NOT NULL CHECK(store_nbr > 0),
                sku TEXT NOT NULL,
                product_name TEXT NOT NULL,
                family TEXT NOT NULL,
                unit TEXT NOT NULL,
                reorder_milli INTEGER NOT NULL
                    CHECK(reorder_milli >= 0),

                PRIMARY KEY (store_nbr, sku)
            );

            CREATE TABLE IF NOT EXISTS inventory_batches (
                batch_id TEXT PRIMARY KEY,
                store_nbr INTEGER NOT NULL,
                sku TEXT NOT NULL,
                received_date TEXT NOT NULL,
                expiry_date TEXT,
                remaining_milli INTEGER NOT NULL
                    CHECK(remaining_milli >= 0),

                FOREIGN KEY (store_nbr, sku)
                    REFERENCES inventory_products(store_nbr, sku),

                CHECK (
                    expiry_date IS NULL
                    OR expiry_date >= received_date
                )
            );

            CREATE TABLE IF NOT EXISTS inventory_movements (
                movement_id TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL,
                movement_date TEXT NOT NULL,
                movement_type TEXT NOT NULL CHECK (
                    movement_type IN (
                        'receipt', 'sale', 'disposal'
                    )
                ),
                quantity_milli INTEGER NOT NULL
                    CHECK(quantity_milli > 0),
                note TEXT,

                FOREIGN KEY (batch_id)
                    REFERENCES inventory_batches(batch_id)
            );

            CREATE INDEX IF NOT EXISTS inventory_batch_lookup
                ON inventory_batches(store_nbr, sku, expiry_date);
        """)


def quantity_to_milli(value, allow_zero=False):

    try:

        amount = Decimal(str(value))

    except (InvalidOperation, ValueError):

        raise ValueError("Invalid quantity.")

    if not amount.is_finite():
        raise ValueError("Quantity must be finite.")

    if amount < 0 or (amount == 0 and not allow_zero):
        raise ValueError("Invalid stock quantity.")

    if amount > Decimal("1000000000"):
        raise ValueError("Quantity exceeds the supported limit.")

    scaled = amount * 1000

    if scaled != scaled.to_integral_value():
        raise ValueError(
            "Quantity supports up to three decimal places."
        )

    return int(scaled)


def clean_text(value, maximum_length):

    if value is None:
        raise ValueError("Required product information is missing.")

    value = str(value).strip()

    if not value or len(value) > maximum_length:
        raise ValueError("Invalid product information.")

    return value


def register_product(
    db_path,
    store_nbr,
    sku,
    product_name,
    family,
    unit,
    reorder_level
):

    store = Decimal(str(store_nbr))

    if (
        not store.is_finite()
        or store <= 0
        or store != store.to_integral_value()
        or store > 1000000000
    ):
        raise ValueError("Invalid store number.")

    sku = clean_text(sku, 64).upper()

    product_name = clean_text(product_name, 120)

    family = clean_text(family, 80).upper()

    unit = clean_text(unit, 24).lower()

    reorder = quantity_to_milli(
        reorder_level, allow_zero=True
    )

    initialize_inventory(db_path)

    try:

        with inventory_connection(db_path) as conn:

            conn.execute("""
                INSERT INTO inventory_products
                (
                    store_nbr, sku, product_name,
                    family, unit, reorder_milli
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                int(store),
                sku,
                product_name,
                family,
                unit,
                reorder
            ))

    except sqlite3.IntegrityError as error:

        raise ValueError(
            "This product SKU already exists in this store."
        ) from error


def list_products(db_path):

    initialize_inventory(db_path)

    with inventory_connection(db_path) as conn:

        return pd.read_sql_query("""
            SELECT
                store_nbr,
                sku,
                product_name,
                family,
                unit,
                reorder_milli / 1000.0 AS reorder_level
            FROM inventory_products
            ORDER BY store_nbr, product_name
        """, conn)


# INVENTORY_MOVEMENTS_START

import uuid

from datetime import date, datetime


def inventory_date(value):

    if isinstance(value, datetime):
        return value.date()

    if isinstance(value, date):
        return value

    try:
        return date.fromisoformat(str(value))

    except ValueError:
        raise ValueError("Invalid inventory date.")


def validate_movement_date(value):

    movement_date = inventory_date(value)

    if movement_date > date.today():
        raise ValueError("Future stock movements are not allowed.")

    return movement_date


def inventory_product_key(store_nbr, sku):

    try:
        store = Decimal(str(store_nbr))

    except (InvalidOperation, ValueError):
        raise ValueError("Invalid store number.")

    if (
        not store.is_finite()
        or store <= 0
        or store != store.to_integral_value()
        or store > 1000000000
    ):
        raise ValueError("Invalid store number.")

    return int(store), clean_text(sku, 64).upper()


def check_movement_order(conn, store, sku, movement_date):

    latest = conn.execute("""
        SELECT MAX(m.movement_date)
        FROM inventory_movements m
        JOIN inventory_batches b
            ON b.batch_id = m.batch_id
        WHERE b.store_nbr = ? AND b.sku = ?
    """, (store, sku)).fetchone()[0]

    if latest and movement_date.isoformat() < latest:

        raise ValueError(
            "Stock movement cannot precede the latest recorded movement."
        )


def receive_stock(
    db_path,
    store_nbr,
    sku,
    quantity,
    received_date,
    expiry_date=None,
    note=""
):

    store, sku = inventory_product_key(store_nbr, sku)

    amount = quantity_to_milli(quantity)

    received = validate_movement_date(received_date)

    expiry = (
        inventory_date(expiry_date)
        if expiry_date is not None
        else None
    )

    if expiry and expiry < received:

        raise ValueError(
            "Expiry date cannot precede receipt date."
        )

    initialize_inventory(db_path)

    batch_id = uuid.uuid4().hex

    with inventory_connection(db_path) as conn:

        conn.execute("BEGIN IMMEDIATE")

        exists = conn.execute("""
            SELECT 1
            FROM inventory_products
            WHERE store_nbr = ? AND sku = ?
        """, (store, sku)).fetchone()

        if not exists:
            raise ValueError("Product is not registered.")

        check_movement_order(
            conn, store, sku, received
        )

        conn.execute("""
            INSERT INTO inventory_batches
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            batch_id,
            store,
            sku,
            received.isoformat(),
            expiry.isoformat() if expiry else None,
            amount
        ))

        conn.execute("""
            INSERT INTO inventory_movements
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            uuid.uuid4().hex,
            batch_id,
            received.isoformat(),
            "receipt",
            amount,
            str(note)
        ))

    return batch_id


def record_stock_sale(
    db_path,
    store_nbr,
    sku,
    quantity,
    movement_date
):

    store, sku = inventory_product_key(store_nbr, sku)

    requested = quantity_to_milli(quantity)

    day = validate_movement_date(movement_date)

    initialize_inventory(db_path)

    allocations = []

    with inventory_connection(db_path) as conn:

        conn.execute("BEGIN IMMEDIATE")

        check_movement_order(conn, store, sku, day)

        batches = conn.execute("""
            SELECT batch_id, remaining_milli
            FROM inventory_batches
            WHERE store_nbr = ?
                AND sku = ?
                AND remaining_milli > 0
                AND received_date <= ?
                AND (
                    expiry_date IS NULL
                    OR expiry_date > ?
                )
            ORDER BY
                CASE WHEN expiry_date IS NULL
                    THEN 1 ELSE 0 END,
                expiry_date,
                received_date,
                batch_id
        """, (
            store,
            sku,
            day.isoformat(),
            day.isoformat()
        )).fetchall()

        available = sum(
            amount for _, amount in batches
        )

        if requested > available:

            raise ValueError(
                "Insufficient available stock."
            )

        remaining = requested

        for batch_id, available_amount in batches:

            if remaining == 0:
                break

            used = min(remaining, available_amount)

            conn.execute("""
                UPDATE inventory_batches
                SET remaining_milli = remaining_milli - ?
                WHERE batch_id = ?
            """, (used, batch_id))

            conn.execute("""
                INSERT INTO inventory_movements
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                uuid.uuid4().hex,
                batch_id,
                day.isoformat(),
                "sale",
                used,
                "Earliest expiry first"
            ))

            allocations.append({
                "batch_id": batch_id,
                "quantity": used / 1000
            })

            remaining -= used

    return allocations


def dispose_stock(
    db_path,
    batch_id,
    quantity,
    movement_date,
    reason
):

    amount = quantity_to_milli(quantity)

    day = validate_movement_date(movement_date)

    reason = clean_text(reason, 300)

    initialize_inventory(db_path)

    with inventory_connection(db_path) as conn:

        conn.execute("BEGIN IMMEDIATE")

        row = conn.execute("""
            SELECT store_nbr, sku, remaining_milli
            FROM inventory_batches
            WHERE batch_id = ?
        """, (batch_id,)).fetchone()

        if not row:
            raise ValueError("Stock batch not found.")

        store, sku, available = row

        check_movement_order(conn, store, sku, day)

        if amount > available:

            raise ValueError(
                "Disposal quantity exceeds remaining stock."
            )

        conn.execute("""
            UPDATE inventory_batches
            SET remaining_milli = remaining_milli - ?
            WHERE batch_id = ?
        """, (amount, batch_id))

        conn.execute("""
            INSERT INTO inventory_movements
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            uuid.uuid4().hex,
            batch_id,
            day.isoformat(),
            "disposal",
            amount,
            reason
        ))

# INVENTORY_MOVEMENTS_END


# INVENTORY_REPORTS_START

from datetime import timedelta


def expiry_warning_limit(days):

    try:
        value = Decimal(str(days))

    except (InvalidOperation, ValueError):
        raise ValueError("Invalid expiry warning period.")

    if (
        not value.is_finite()
        or value != value.to_integral_value()
        or not 1 <= value <= 90
    ):
        raise ValueError(
            "Expiry warning period must be between 1 and 90 days."
        )

    return date.today() + timedelta(days=int(value))


def inventory_summary(db_path, warning_days=7):

    initialize_inventory(db_path)

    today = date.today().isoformat()

    deadline = expiry_warning_limit(
        warning_days
    ).isoformat()

    with inventory_connection(db_path) as conn:

        report = pd.read_sql_query("""
            SELECT
                p.store_nbr,
                p.sku,
                p.product_name,
                p.family,
                p.unit,
                p.reorder_milli,

                COALESCE(
                    SUM(b.remaining_milli), 0
                ) AS physical_stock,

                COALESCE(SUM(
                    CASE
                        WHEN b.expiry_date IS NULL
                            OR b.expiry_date > ?
                        THEN b.remaining_milli
                        ELSE 0
                    END
                ), 0) AS available_stock,

                COALESCE(SUM(
                    CASE WHEN b.expiry_date <= ?
                        THEN b.remaining_milli
                        ELSE 0
                    END
                ), 0) AS expiry_blocked_stock,

                COALESCE(SUM(
                    CASE WHEN b.expiry_date > ?
                        AND b.expiry_date <= ?
                        THEN b.remaining_milli
                        ELSE 0
                    END
                ), 0) AS expiring_soon_stock

            FROM inventory_products p

            LEFT JOIN inventory_batches b
                ON p.store_nbr = b.store_nbr
                AND p.sku = b.sku

            GROUP BY
                p.store_nbr,
                p.sku,
                p.product_name,
                p.family,
                p.unit,
                p.reorder_milli

            ORDER BY p.store_nbr, p.product_name

        """, conn, params=(
            today, today, today, deadline
        ))

    report["low_stock"] = (
        report["available_stock"]
        <= report["reorder_milli"]
    )

    report = report.rename(
        columns={
            "reorder_milli": "reorder_level"
        }
    )

    for column in [
        "reorder_level",
        "physical_stock",
        "available_stock",
        "expiry_blocked_stock",
        "expiring_soon_stock"
    ]:

        report[column] = report[column] / 1000

    return report


def list_inventory_batches(
    db_path,
    warning_days=7,
    include_empty=False
):

    initialize_inventory(db_path)

    today = date.today().isoformat()

    deadline = expiry_warning_limit(
        warning_days
    ).isoformat()

    with inventory_connection(db_path) as conn:

        report = pd.read_sql_query("""
            SELECT
                b.batch_id,
                b.store_nbr,
                b.sku,
                p.product_name,
                p.unit,
                b.received_date,
                b.expiry_date,
                b.remaining_milli / 1000.0
                    AS remaining_stock,

                CASE
                    WHEN b.remaining_milli = 0
                        THEN 'Depleted'
                    WHEN b.expiry_date <= ?
                        THEN 'Expired or due today'
                    WHEN b.expiry_date <= ?
                        THEN 'Expiring soon'
                    WHEN b.expiry_date IS NULL
                        THEN 'No expiry recorded'
                    ELSE 'Available'
                END AS status

            FROM inventory_batches b

            JOIN inventory_products p
                ON p.store_nbr = b.store_nbr
                AND p.sku = b.sku

            WHERE (? = 1 OR b.remaining_milli > 0)

            ORDER BY
                CASE WHEN b.expiry_date IS NULL
                    THEN 1 ELSE 0 END,
                b.expiry_date,
                b.store_nbr,
                b.sku

        """, conn, params=(
            today,
            deadline,
            int(include_empty)
        ))

    return report


def recent_inventory_movements(db_path, limit=200):

    initialize_inventory(db_path)

    if not isinstance(limit, int) or not 1 <= limit <= 1000:

        raise ValueError("Invalid movement history limit.")

    with inventory_connection(db_path) as conn:

        return pd.read_sql_query("""
            SELECT
                m.movement_id,
                b.store_nbr,
                b.sku,
                p.product_name,
                p.unit,
                m.batch_id,
                m.movement_date,
                m.movement_type,
                m.quantity_milli / 1000.0 AS quantity,
                m.note

            FROM inventory_movements m

            JOIN inventory_batches b
                ON m.batch_id = b.batch_id

            JOIN inventory_products p
                ON p.store_nbr = b.store_nbr
                AND p.sku = b.sku

            ORDER BY
                m.movement_date DESC,
                m.rowid DESC

            LIMIT ?

        """, conn, params=(limit,))

# INVENTORY_REPORTS_END
