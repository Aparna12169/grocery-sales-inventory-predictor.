
import numpy as np
import pandas as pd

from datetime import date, timedelta, datetime, timezone

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from business_inventory import (
    initialize_inventory,
    inventory_connection,
    inventory_product_key,
    validate_movement_date
)


def initialize_sku_history(db):

    initialize_inventory(db)

    with inventory_connection(db) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS sku_daily_closures (
                store_nbr INTEGER NOT NULL,
                sku TEXT NOT NULL,
                sales_date TEXT NOT NULL,
                sales_milli INTEGER NOT NULL
                    CHECK(sales_milli >= 0),
                promoted INTEGER NOT NULL
                    CHECK(promoted IN (0, 1)),
                confirmed_at TEXT NOT NULL,

                PRIMARY KEY (
                    store_nbr, sku, sales_date
                ),

                FOREIGN KEY (store_nbr, sku)
                    REFERENCES inventory_products(store_nbr, sku)
            )
        """)


def confirm_sku_sales_day(
    db, store_nbr, sku, sales_date, promoted=False
):

    store, sku = inventory_product_key(
        store_nbr, sku
    )

    day = validate_movement_date(sales_date)

    if promoted not in [False, True, 0, 1]:
        raise ValueError("Invalid promotion status.")

    initialize_sku_history(db)

    with inventory_connection(db) as conn:

        conn.execute("BEGIN IMMEDIATE")

        first_receipt = conn.execute("""
            SELECT MIN(received_date)
            FROM inventory_batches
            WHERE store_nbr = ? AND sku = ?
        """, (store, sku)).fetchone()[0]

        if not first_receipt or day.isoformat() < first_receipt:

            raise ValueError(
                "Cannot confirm sales before the first recorded stock receipt."
            )

        units = conn.execute("""
            SELECT COALESCE(SUM(m.quantity_milli), 0)
            FROM inventory_movements m
            JOIN inventory_batches b
                ON m.batch_id = b.batch_id
            WHERE b.store_nbr = ?
                AND b.sku = ?
                AND m.movement_type = 'sale'
                AND m.movement_date = ?
        """, (
            store, sku, day.isoformat()
        )).fetchone()[0]

        conn.execute("""
            INSERT INTO sku_daily_closures
            VALUES (?, ?, ?, ?, ?, ?)

            ON CONFLICT(store_nbr, sku, sales_date)
            DO UPDATE SET
                sales_milli = excluded.sales_milli,
                promoted = excluded.promoted,
                confirmed_at = excluded.confirmed_at
        """, (
            store,
            sku,
            day.isoformat(),
            units,
            int(promoted),
            datetime.now(timezone.utc).isoformat()
        ))

    return units / 1000


def sku_daily_history(db, store_nbr, sku):

    store, sku = inventory_product_key(
        store_nbr, sku
    )

    initialize_sku_history(db)

    with inventory_connection(db) as conn:

        data = pd.read_sql_query("""
            WITH daily_sales AS (

                SELECT
                    m.movement_date AS sales_date,
                    SUM(m.quantity_milli) AS total

                FROM inventory_movements m

                JOIN inventory_batches b
                    ON m.batch_id = b.batch_id

                WHERE b.store_nbr = ?
                    AND b.sku = ?
                    AND m.movement_type = 'sale'

                GROUP BY m.movement_date
            )

            SELECT
                c.sales_date AS date,
                c.sales_milli / 1000.0 AS sales,
                c.promoted,

                CASE
                    WHEN c.sales_milli = COALESCE(s.total, 0)
                        THEN 1 ELSE 0
                END AS confirmed

            FROM sku_daily_closures c

            LEFT JOIN daily_sales s
                ON c.sales_date = s.sales_date

            WHERE c.store_nbr = ? AND c.sku = ?

            ORDER BY c.sales_date

        """, conn, params=(
            store, sku, store, sku
        ))

    return data


def sku_features(values, day, promoted):

    weekday_angle = 2 * np.pi * day.weekday() / 7

    return [
        values[-1],
        values[-7],
        np.mean(values[-7:]),
        np.sin(weekday_angle),
        np.cos(weekday_angle),
        float(promoted)
    ]


def sku_method_forecast(
    method, history, future_dates, future_promotions
):

    values = history["sales"].astype(float).tolist()

    average = float(np.mean(values[-7:]))

    if method == "ridge":

        X = []
        y = []

        for i in range(7, len(history)):

            X.append(
                sku_features(
                    values[:i],
                    history["date"].iloc[i],
                    history["promoted"].iloc[i]
                )
            )

            y.append(values[i])

        model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=5.0)
        )

        model.fit(X, y)

    predictions = []

    for day, promoted in zip(
        future_dates, future_promotions
    ):

        if method == "weekly":

            predicted = values[-7]

        elif method == "average":

            predicted = average

        else:

            predicted = model.predict([
                sku_features(
                    values, day, promoted
                )
            ])[0]

        predicted = max(0.0, float(predicted))

        if not np.isfinite(predicted):
            raise ValueError("Invalid forecast result.")

        predictions.append(predicted)

        values.append(predicted)

    return np.array(predictions)


def forecast_sku(
    db, store_nbr, sku, horizon=7,
    planned_promotion=False
):

    if horizon not in [1, 7, 14, 30]:
        raise ValueError("Unsupported forecast duration.")

    history = sku_daily_history(
        db, store_nbr, sku
    )

    if history.empty:

        raise ValueError(
            "At least seven consecutive confirmed sales days are required."
        )

    history["date"] = pd.to_datetime(history["date"])

    if not bool(history.iloc[-1]["confirmed"]):

        raise ValueError(
            "Recent sales changed. Confirm the sales day again."
        )

    # Keep only consecutive confirmed dates.

    start = len(history) - 1

    while start > 0:

        previous = history.iloc[start - 1]
        current = history.iloc[start]

        if not bool(previous["confirmed"]):
            break

        if (
            current["date"] - previous["date"]
        ).days != 1:
            break

        start -= 1

    history = history.iloc[start:].reset_index(
        drop=True
    )

    if len(history) < 7:

        raise ValueError(
            "At least seven consecutive confirmed sales days are required."
        )

    selected = "weekly"

    errors = {}

    # Compare forecasting methods with historical
    # walk-forward validation after 42 days.

    if len(history) >= 42:

        for method in [
            "weekly", "average", "ridge"
        ]:

            actual_errors = []

            for offset in [21, 14, 7]:

                split = len(history) - offset

                train = history.iloc[:split]

                validation = history.iloc[
                    split:split + 7
                ]

                predicted = sku_method_forecast(
                    method,
                    train,
                    validation["date"],
                    validation["promoted"]
                )

                actual_errors.extend(
                    np.abs(
                        validation["sales"].to_numpy()
                        - predicted
                    )
                )

            errors[method] = float(
                np.mean(actual_errors)
            )

        best = min(errors, key=errors.get)

        if (
            errors[best] < errors["weekly"]
            and errors[best] <= 0.95 * errors["weekly"]
        ):

            selected = best

    future_dates = pd.date_range(
        history["date"].iloc[-1] + pd.Timedelta(days=1),
        periods=horizon
    )

    promotions = [
        int(bool(planned_promotion))
    ] * horizon

    predictions = sku_method_forecast(
        selected,
        history,
        future_dates,
        promotions
    )

    baseline = sku_method_forecast(
        "weekly",
        history,
        future_dates,
        promotions
    )

    report = pd.DataFrame({
        "forecast_date": future_dates.date,
        "predicted_sales": predictions.round(3),
        "weekly_baseline": baseline.round(3)
    })

    information = {
        "selected_method": selected,
        "history_days": len(history),
        "validation_mae": errors.get(selected),
        "weekly_mae": errors.get("weekly"),
        "latest_confirmed_date": history[
            "date"
        ].iloc[-1].date().isoformat()
    }

    return report, information


# SKU_STOCK_SHORTAGE_START

def estimate_sku_shortage(
    db, store_nbr, sku, forecast
):

    from business_inventory import (
        list_inventory_batches,
        quantity_to_milli
    )

    store, sku = inventory_product_key(
        store_nbr, sku
    )

    batches = list_inventory_batches(db)

    batches = batches.loc[
        (batches["store_nbr"] == store)
        & (batches["sku"] == sku)
    ]

    stock = []

    for row in batches.itertuples():

        expiry = (
            date.fromisoformat(str(row.expiry_date))
            if pd.notna(row.expiry_date)
            else None
        )

        stock.append([
            expiry,
            quantity_to_milli(
                row.remaining_stock,
                allow_zero=True
            )
        ])

    shortage = 0

    for i, row in enumerate(forecast.itertuples()):

        day = pd.Timestamp(row.forecast_date).date()

        if day != date.today() + timedelta(days=i + 1):

            raise ValueError(
                "Stock planning requires forecasts starting tomorrow."
            )

        demand = quantity_to_milli(
            round(float(row.predicted_sales), 3),
            allow_zero=True
        )

        for batch in stock:

            expiry, remaining = batch

            if expiry and expiry <= day:
                continue

            used = min(demand, remaining)

            batch[1] -= used

            demand -= used

            if demand == 0:
                break

        shortage += demand

    return shortage / 1000

# SKU_STOCK_SHORTAGE_END
