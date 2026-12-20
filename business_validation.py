
import pandas as pd
import numpy as np

REQUIRED_COLUMNS = [
    "date",
    "store_nbr",
    "family",
    "sales",
    "onpromotion"
]


def validate_upload_structure(data):

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:
        return f"Missing columns: {missing_columns}"

    if data.empty:
        return "No sales records found."

    return f"Structure Valid: {len(data)} records"


def validate_sales_values(data):

    structure = validate_upload_structure(data)

    if not structure.startswith("Structure Valid:"):
        return structure

    dates = pd.to_datetime(
        data["date"],
        format="%Y-%m-%d",
        errors="coerce"
    )

    sales = pd.to_numeric(
        data["sales"],
        errors="coerce"
    )

    invalid_dates = dates.isna().sum()

    invalid_sales = (
        ~np.isfinite(sales) | (sales < 0)
    ).sum()

    if invalid_dates or invalid_sales:
        return (
            f"Invalid dates: {invalid_dates}, "
            f"Invalid sales: {invalid_sales}"
        )

    return "Dates and Sales Values Valid!"


def validate_promotions(data):

    previous_check = validate_sales_values(data)

    if previous_check != "Dates and Sales Values Valid!":
        return previous_check

    promotions = pd.to_numeric(
        data["onpromotion"],
        errors="coerce"
    )

    invalid_promotions = (
        ~np.isfinite(promotions)
        | (promotions < 0)
        | (promotions % 1 != 0)
    ).sum()

    if invalid_promotions > 0:
        return f"Invalid Promotion Values: {invalid_promotions}"

    return "Promotion Values Valid!"


def validate_duplicates(data):

    previous_check = validate_promotions(data)

    if previous_check != "Promotion Values Valid!":
        return previous_check

    duplicate_count = data.duplicated(
        subset=["date", "store_nbr", "family"]
    ).sum()

    if duplicate_count > 0:
        return f"Duplicate Daily Records: {duplicate_count}"

    return "No Duplicate Daily Records!"


def validate_store_and_family(data):

    previous_check = validate_duplicates(data)

    if previous_check != "No Duplicate Daily Records!":
        return previous_check

    store_ids = pd.to_numeric(
        data["store_nbr"],
        errors="coerce"
    )

    invalid_stores = (
        ~np.isfinite(store_ids)
        | (store_ids <= 0)
        | (store_ids % 1 != 0)
    ).sum()

    family_names = (
        data["family"]
        .astype("string")
        .str.strip()
        .fillna("")
    )

    invalid_families = family_names.eq("").sum()

    if invalid_stores or invalid_families:
        return (
            f"Invalid Store IDs: {invalid_stores}, "
            f"Invalid Categories: {invalid_families}"
        )

    return "Store IDs and Categories Valid!"


def find_missing_sales_dates(data):

    previous_check = validate_store_and_family(data)

    if previous_check != "Store IDs and Categories Valid!":
        return previous_check

    checked = data.copy()

    checked["date"] = pd.to_datetime(
        checked["date"],
        format="%Y-%m-%d"
    )

    missing_report = []

    for (store, family), group in checked.groupby(
        ["store_nbr", "family"]
    ):

        recorded_dates = pd.DatetimeIndex(group["date"])

        full_calendar = pd.date_range(
            start=recorded_dates.min(),
            end=recorded_dates.max(),
            freq="D"
        )

        missing_dates = full_calendar.difference(
            recorded_dates
        )

        if len(missing_dates) > 0:
            missing_report.append({
                "store_nbr": int(store),
                "family": family,
                "missing_dates": missing_dates.strftime(
                    "%Y-%m-%d"
                ).tolist()
            })

    return missing_report


def check_forecast_history(data):

    previous_check = validate_store_and_family(data)

    if previous_check != "Store IDs and Categories Valid!":
        return previous_check

    checked = data.copy()

    checked["date"] = pd.to_datetime(
        checked["date"],
        format="%Y-%m-%d"
    )

    results = []

    for (store, family), group in checked.groupby(
        ["store_nbr", "family"]
    ):

        last_date = group["date"].max()

        required_dates = pd.date_range(
            end=last_date,
            periods=14,
            freq="D"
        )

        missing_dates = required_dates.difference(
            pd.DatetimeIndex(group["date"])
        )

        results.append({
            "store_nbr": int(store),
            "family": family,
            "history_ready": len(missing_dates) == 0,
            "missing_recent_days": len(missing_dates)
        })

    return pd.DataFrame(results)
