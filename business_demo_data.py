
from datetime import date, timedelta

import business_inventory as inv

from business_sku_forecast import (
    confirm_sku_sales_day
)


def seed_demo_inventory(root):

    db = inv.inventory_database_path(
        root, "Demo Mode"
    )

    if not inv.list_products(db).empty:
        return

    today = date.today()

    start = today - timedelta(days=44)

    products = [
        (
            "DEMO001", "UHT milk 1 L",
            "DAIRY", "packet", 60,
            500, today + timedelta(days=3)
        ),
        (
            "DEMO002", "Rice",
            "GRAINS", "kg", 50,
            400, today + timedelta(days=120)
        )
    ]

    for sku, name, family, unit, reorder, stock, expiry in products:

        inv.register_product(
            db, 1, sku, name,
            family, unit, reorder
        )

        inv.receive_stock(
            db, 1, sku, stock,
            start, expiry
        )

        for i in range(45):

            day = start + timedelta(days=i)

            if sku == "DEMO001":

                quantity = 5 + i // 5

            else:

                quantity = 2.5 + (i % 4) * 0.5

            inv.record_stock_sale(
                db, 1, sku, quantity, day
            )

            confirm_sku_sales_day(
                db, 1, sku, day,
                promoted=(i % 7 == 0)
            )
