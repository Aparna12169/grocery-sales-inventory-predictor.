
from datetime import date, timedelta

import streamlit as st
import business_inventory as inv
import business_ui as ui


def inventory_table(data, t, demo=False):

    display = data.copy()
    if demo:
        for col in ("family", "product_name", "unit"):
            if col in display.columns:
                display[col] = display[col].map(lambda x: t(x) if x in (
                    "BEVERAGES", "DAIRY", "GRAINS", "Rice", "UHT milk 1 L", "packet", "kg"
                ) else x)
    if "note" in display.columns and "movement_type" in display.columns:
        display.loc[(display["movement_type"] == "sale") &
                    (display["note"] == "Earliest expiry first"), "note"] = t("Earliest expiry first")

    if "low_stock" in display.columns:

        display["low_stock"] = display["low_stock"].map({
            True: t("Yes"),
            False: t("No")
        })

    if "status" in display.columns:

        display["status"] = display["status"].apply(t)

    if "movement_type" in display.columns:

        display["movement_type"] = display[
            "movement_type"
        ].map({
            "receipt": t("Stock receipt"),
            "sale": t("Stock sale"),
            "disposal": t("Stock disposal")
        })

    headings = {
        "store_nbr": "Store",
        "sku": "Product SKU",
        "product_name": "Product name",
        "family": "Product category",
        "unit": "Stock unit",
        "reorder_level": "Reorder threshold",
        "physical_stock": "Physical stock",
        "available_stock": "Available stock",
        "expiry_blocked_stock": "Expiry-blocked stock",
        "expiring_soon_stock": "Expiring soon",
        "low_stock": "Low stock?",
        "batch_id": "Batch ID",
        "received_date": "Received date",
        "expiry_date": "Expiry date",
        "remaining_stock": "Remaining stock",
        "status": "Stock status",
        "movement_id": "Movement ID",
        "movement_date": "Movement date",
        "movement_type": "Movement type",
        "quantity": "Quantity",
        "note": "Notes"
    }

    display = display.rename(
        columns={
            column: t(label)
            for column, label in headings.items()
        }
    )

    st.dataframe(
        display,
        width="stretch",
        hide_index=True
    )


def render_inventory(root, mode, t, advanced_view=False, profile_id=None):

    db = inv.inventory_database_path(root, mode)

    inv.initialize_inventory(db)

    prefix = "inventory_" + mode

    if profile_id not in [None, "default", "demo"]:
        prefix += "_" + profile_id

    st.header(t("Product inventory"))

    st.caption(
        t("Manage individual products and stock independently of category-level sales forecasts.")
    )

    action = ui.radio(
        t("Inventory activity"),
        [
            "Stock overview",
            "Register product",
            "Receive stock",
            "Record stock sale",
            "Dispose stock",
            "Batch and movement history",
            "Product forecasts"
        ],
        format_func=t, horizontal=True,
        key=prefix + "_action"
    )

    products = inv.list_products(db)
    demo = mode == "Demo Mode"
    def show_table(data, _t):
        inventory_table(data, _t, demo)
    def sample_label(value):
        return t(value) if demo and value in ("Rice", "UHT milk 1 L", "packet", "kg") else value

    try:

        if action == "Stock overview":

            warning_days = st.number_input(
                t("Expiry warning days"),
                min_value=1,
                max_value=90,
                value=7,
                step=1
            )

            report = inv.inventory_summary(
                db, warning_days
            )

            if report.empty:

                st.info(t("Register your first inventory product."))

                return

            a, b, c, d = st.columns(4)

            a.metric(
                t("Registered products"),
                len(report)
            )

            b.metric(
                t("Low-stock products"),
                int(report["low_stock"].sum())
            )

            c.metric(
                t("Products approaching expiry"),
                int(
                    (report["expiring_soon_stock"] > 0).sum()
                )
            )

            d.metric(
                t("Products with blocked stock"),
                int(
                    (report["expiry_blocked_stock"] > 0).sum()
                )
            )

            if report["low_stock"].any():

                st.warning(
                    t("Some products have reached their reorder threshold.")
                )

            if (report["expiry_blocked_stock"] > 0).any():

                st.warning(
                    t("Stock at or past its recorded expiry date is blocked from automatic sales allocation.")
                )

            show_table(report, t)

            st.caption(
                t("Stock without a recorded expiry date is not automatically blocked.")
            )

        elif action == "Register product":

            with st.form(prefix + "_register"):

                store = st.number_input(
                    t("Store number"),
                    min_value=1,
                    max_value=1000000000,
                    value=1,
                    step=1
                )

                sku = st.text_input(
                    t("Product SKU"), max_chars=64, placeholder=t("Example: MILK001"), key=prefix + "_register_sku"
                )

                name = st.text_input(
                    t("Product name"), max_chars=120, key=prefix + "_register_name"
                )

                family = st.text_input(
                    t("Product category"), max_chars=80, key=prefix + "_register_family"
                )

                unit = st.text_input(
                    t("Stock unit"),
                    value="", placeholder=t("Examples: packet, kg, bottle"),
                    max_chars=24, key=prefix + "_register_unit"
                )

                threshold = st.number_input(
                    t("Reorder threshold"),
                    min_value=0.0,
                    max_value=1000000000.0,
                    value=None,
                    step=0.001,
                    placeholder=t("Enter minimum stock quantity"),
                    format="%.3f"
                )

                submitted = st.form_submit_button(
                    t("Save product")
                )

            if submitted:
                for value, label in ((sku, "Product SKU"), (name, "Product name"),
                                     (family, "Product category"), (unit, "Stock unit")):
                    if not value.strip():
                        st.error(t("Please enter: {0}").format(t(label)))
                        return
                if threshold is None:
                    st.error(t("Please enter: {0}").format(t("Reorder threshold")))
                    return
                inv.register_product(
                    db, store, sku, name,
                    family, unit, threshold
                )

                st.success(t("Product registered successfully."))

            show_table(inv.list_products(db), t)

        elif action in [
            "Receive stock",
            "Record stock sale"
        ]:

            if products.empty:

                st.info(t("Register a product first."))

                return

            choices = {
                (int(row.store_nbr), row.sku): (
                    f"{t('Store')} {row.store_nbr}: "
                    f"{sample_label(row.product_name)} ({row.sku})"
                    f" — {sample_label(row.unit)}"
                )
                for row in products.itertuples()
            }

            selected_product = ui.selectbox(
                t("Choose inventory product"), list(choices), index=None,
                format_func=lambda item: choices[item],
                key=prefix + "_product"
            )
            if selected_product is None:
                st.info(t("Select a product to continue."))
                return
            store, sku = selected_product
            has_expiry = action == "Receive stock" and st.checkbox(
                t("Record expiry date"), key=prefix + "_has_expiry"
            )


            with st.form(prefix + "_" + action):

                quantity = st.number_input(
                    t("Quantity"),
                    min_value=0.001,
                    max_value=1000000000.0,
                    value=None,
                    step=0.001,
                    format="%.3f"
                )

                movement_day = st.date_input(
                    t("Movement date"),
                    value=date.today(),
                    max_value=date.today()
                )

                if action == "Receive stock":

                    expiry = None
                    if has_expiry:
                        expiry = st.date_input(t("Expiry date"), value=None,
                                               key=prefix + "_receipt_expiry")

                    note = st.text_input(t("Notes"))

                submitted = st.form_submit_button(
                    t("Save stock movement")
                )

            if submitted:
                if quantity is None:
                    st.error(t("Please enter: {0}").format(t("Quantity")))
                    return
                if action == "Receive stock" and has_expiry and expiry is None:
                    st.error(t("Please enter: {0}").format(t("Expiry date")))
                    return
                if action == "Receive stock":

                    inv.receive_stock(
                        db, store, sku,
                        quantity, movement_day,
                        expiry if has_expiry else None,
                        note
                    )

                    st.success(t("Stock received successfully."))

                else:

                    inv.record_stock_sale(
                        db, store, sku,
                        quantity, movement_day
                    )

                    st.success(t("Stock sale recorded successfully."))

            report = inv.inventory_summary(db)

            show_table(
                report.loc[
                    (report["store_nbr"] == store)
                    & (report["sku"] == sku)
                ],
                t
            )

        elif action == "Dispose stock":

            batches = inv.list_inventory_batches(db)

            if batches.empty:

                st.info(t("No remaining stock batches."))

                return

            choices = {
                row.batch_id: (
                    f"{t('Store')} {row.store_nbr}: "
                    f"{sample_label(row.product_name)} — "
                    f"{row.remaining_stock} {sample_label(row.unit)} — "
                    f"{row.expiry_date or t('No expiry recorded')} "
                    f"({row.batch_id[:8]})"
                )
                for row in batches.itertuples()
            }

            batch_id = ui.selectbox(
                t("Choose stock batch"),
                list(choices), index=None,
                format_func=lambda item: choices[item],
                key=prefix + "_disposal_batch"
            )

            if batch_id is None:
                st.info(t("Select a stock batch to continue."))
                return
            row = batches.loc[
                batches["batch_id"] == batch_id
            ].iloc[0]

            available = float(row["remaining_stock"])

            with st.form(
                prefix + "_dispose_" + batch_id
            ):

                quantity = st.number_input(
                    t("Disposal quantity"),
                    min_value=0.001,
                    value=None,
                    max_value=available,
                    step=0.001,
                    format="%.3f"
                )

                movement_day = st.date_input(
                    t("Movement date"),
                    value=date.today(),
                    max_value=date.today()
                )

                reason = st.text_input(
                    t("Disposal reason"),
                    max_chars=300
                )

                confirmed = st.checkbox(
                    t("Confirm stock removal")
                )

                submitted = st.form_submit_button(
                    t("Save disposal")
                )

            if submitted:

                if not confirmed:

                    st.warning(t("Confirm the stock removal first."))

                elif quantity is None:
                    st.error(t("Please enter: {0}").format(t("Disposal quantity")))
                elif not reason.strip():
                    st.error(t("Please enter: {0}").format(t("Disposal reason")))
                else:
                    inv.dispose_stock(
                        db, batch_id, quantity,
                        movement_day, reason
                    )

                    st.success(t("Stock disposal recorded successfully."))

            show_table(
                inv.list_inventory_batches(db),
                t
            )

        elif action == "Product forecasts":

            render_sku_forecast(
                db, products, t, prefix, advanced_view, demo
            )

        else:

            st.subheader(t("Stock batches"))

            show_table(
                inv.list_inventory_batches(db),
                t
            )

            st.subheader(t("Recent stock movements"))

            movements = inv.recent_inventory_movements(
                db, limit=200
            )

            if not advanced_view:

                movements = movements.drop(
                    columns=["movement_id", "batch_id"]
                )

            show_table(movements, t)

            st.caption(
                t("Showing up to 200 recent stock movements.")
            )

    except Exception as error:

        st.error(
            t("Inventory operation failed: {0}").format(
                t(str(error))
            )
        )


# SKU_FORECAST_UI_START

def render_sku_forecast(db, products, t, prefix, advanced_view=False, demo=False):

    from business_sku_forecast import (
        confirm_sku_sales_day,
        sku_daily_history,
        forecast_sku,
        estimate_sku_shortage
    )

    if products.empty:

        st.info(t("Register a product first."))

        return

    choices = {
        (int(row.store_nbr), row.sku): (
            f"{t('Store')} {row.store_nbr}: "
            f"{t(row.product_name) if demo and row.product_name in ("Rice", "UHT milk 1 L") else row.product_name} ({row.sku})"
        )
        for row in products.itertuples()
    }

    store, sku = ui.selectbox(
        t("Choose inventory product"),
        list(choices),
        format_func=lambda item: choices[item],
        key=prefix + "_sku_forecast_product"
    )

    product = products.loc[
        (products["store_nbr"] == store)
        & (products["sku"] == sku)
    ].iloc[0]

    unit = t(product["unit"]) if demo and product["unit"] in ("kg", "packet") else product["unit"]

    st.subheader(t("Confirm daily product sales"))

    st.caption(
        t("Confirm every calendar day, including days with zero sales. Only recorded inventory sales are counted.")
    )

    with st.form(prefix + "_sku_confirm_form"):

        day = st.date_input(
            t("Sales date"),
            value=date.today(),
            max_value=date.today()
        )

        promoted = st.checkbox(
            t("Product was on promotion")
        )

        confirmed = st.checkbox(
            t("All sales for this product and date are recorded")
        )

        submitted = st.form_submit_button(
            t("Confirm daily product sales")
        )

    if submitted:

        if not confirmed:

            st.warning(
                t("Confirm that all daily sales are recorded first.")
            )

        else:

            quantity = confirm_sku_sales_day(
                db, store, sku, day, promoted
            )

            st.success(
                t("Confirmed daily sales: {0} {1}.").format(
                    quantity, unit
                )
            )

    history = sku_daily_history(
        db, store, sku
    )

    if not history.empty:

        with st.expander(
            t("Daily product sales history")
        ):

            display = history.tail(30).copy()

            display["confirmed"] = display[
                "confirmed"
            ].map({
                1: t("Confirmed"),
                0: t("Needs reconfirmation")
            })

            display["promoted"] = display[
                "promoted"
            ].map({
                1: t("Yes"),
                0: t("No")
            })

            st.dataframe(
                display.rename(columns={
                    "date": t("Sales date"),
                    "sales": t("Sales quantity"),
                    "promoted": t("Product was on promotion"),
                    "confirmed": t("Confirmation status")
                }),
                width="stretch",
                hide_index=True
            )

    st.subheader(t("Individual product forecasts"))

    horizon = ui.selectbox(
        t("Forecast duration"),
        [1, 7, 14, 30],
        index=1,
        format_func=lambda days: ui.format_duration(days, t),
        key=prefix + "_sku_horizon"
    )

    promotion = st.checkbox(
        t("Planned product promotion")
    )

    try:

        forecast, info = forecast_sku(
            db, store, sku,
            horizon, promotion
        )

    except ValueError as error:

        st.info(t(str(error)))

        return

    methods = {
        "weekly": t("Weekly sales pattern"),
        "average": t("Recent average"),
        "ridge": t("Ridge regression")
    }

    if advanced_view:
        st.write(t("Selected method: {0}").format(methods[info["selected_method"]]))

    st.metric(
        t("Forecast sales total"),
        f"{forecast['predicted_sales'].sum():,.3f} {unit}"
    )

    if info["validation_mae"] is not None:

        st.metric(
            t("Historical validation error (units)"),
            f"{info['validation_mae']:.3f}"
        )

        st.caption(
            t("Method-selection validation error is not an independent test result.")
        )

    st.dataframe(
        forecast.rename(columns={
            "forecast_date": t("Forecast date"),
            "predicted_sales": t("Estimated product sales"),
            "weekly_baseline": t("Weekly baseline")
        }),
        width="stretch",
        hide_index=True
    )

    st.caption(
        t("Forecasts begin after the latest confirmed sales date. Promotions affect only the Ridge method.")
    )

    if info["latest_confirmed_date"] == date.today().isoformat():

        shortage = estimate_sku_shortage(
            db, store, sku, forecast
        )

        st.metric(
            t("Estimated product stock shortage"),
            f"{shortage:,.3f} {unit}"
        )

        st.caption(
            t("Assumes no new deliveries and excludes stock after its recorded expiry date. This is an estimate, not a purchase instruction.")
        )

    else:

        st.info(
            t("Confirm today's complete sales to estimate future stock shortages.")
        )

# SKU_FORECAST_UI_END
