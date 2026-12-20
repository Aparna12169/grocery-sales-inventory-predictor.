
import hashlib
import uuid
from datetime import datetime, timezone

import pandas as pd


def _model_data(data, package):

    selected = data.loc[
        (data["family"].astype(str).str.strip().str.upper()
         == str(package["family"]).strip().upper())
        & data["store_nbr"].isin(package["store_numbers"])
    ].copy()

    selected = selected[[
        "date", "store_nbr", "family", "sales", "onpromotion"
    ]]

    selected["date"] = pd.to_datetime(
        selected["date"]
    ).dt.normalize()

    selected["store_nbr"] = selected["store_nbr"].astype(int)

    selected["family"] = (
        selected["family"].astype(str).str.strip().str.upper()
    )

    selected["sales"] = selected["sales"].astype(float)

    selected["onpromotion"] = selected["onpromotion"].astype(float)

    return selected.sort_values([
        "store_nbr", "family", "date"
    ]).reset_index(drop=True)


def _fingerprint(data):

    content = data.to_csv(
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.17g",
        lineterminator="\n"
    ).encode("utf-8")

    return hashlib.sha256(content).hexdigest()


def create_model_lineage(data, package):

    selected = _model_data(data, package)

    if selected.empty:
        raise ValueError("No matching model history.")

    cutoffs = {
        str(store): date.date().isoformat()
        for store, date in selected.groupby(
            "store_nbr"
        )["date"].max().items()
    }

    return {
        "version_id": uuid.uuid4().hex[:12],
        "trained_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "training_rows": len(selected),
        "history_fingerprint": _fingerprint(selected),
        "store_cutoffs": cutoffs
    }


def check_model_lineage(data, package):

    lineage = package.get("lineage")

    if not lineage:
        return {"status": "unknown", "new_days": None}

    selected = _model_data(data, package)

    historical_parts = []
    new_days = []

    for store in package["store_numbers"]:

        current = selected.loc[
            selected["store_nbr"] == int(store)
        ]

        cutoff_value = lineage["store_cutoffs"].get(str(store))

        if current.empty or cutoff_value is None:

            return {"status": "invalidated", "new_days": None}

        cutoff = pd.Timestamp(cutoff_value)

        historical_parts.append(
            current.loc[current["date"] <= cutoff]
        )

        latest = current["date"].max()

        new_days.append(
            max(0, int((latest - cutoff).days))
        )

    historical = pd.concat(
        historical_parts,
        ignore_index=True
    ).sort_values([
        "store_nbr", "family", "date"
    ]).reset_index(drop=True)

    if (
        len(historical) != lineage["training_rows"]
        or _fingerprint(historical)
        != lineage["history_fingerprint"]
    ):

        return {"status": "invalidated", "new_days": None}

    days = max(new_days)

    if days == 0:
        status = "current"

    elif days < 7:
        status = "append_only"

    else:
        status = "refresh_required"

    return {
        "status": status,
        "new_days": days
    }

