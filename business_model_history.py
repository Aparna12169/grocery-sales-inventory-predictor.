
import json
import re
import os
import tempfile

from pathlib import Path

import pandas as pd


def history_directory(root, mode):

    modes = {
        "Demo Mode": "demo",
        "Real Shop Mode": "real_shop"
    }

    if mode not in modes:
        raise ValueError("Unknown application mode.")

    return (
        Path(root)
        / "model_version_history"
        / modes[mode]
    )


def record_model_versions(root, mode, packages):

    directory = history_directory(root, mode)

    directory.mkdir(parents=True, exist_ok=True)

    created = 0

    for family, package in packages.items():

        lineage = package.get("lineage")

        if not lineage:
            continue

        version_id = str(lineage["version_id"])

        if not re.fullmatch(r"[0-9a-f]{12}", version_id):
            raise ValueError("Invalid model version ID.")

        metadata = {
            "version_id": version_id,
            "family": str(family),
            "store_numbers": [
                int(store)
                for store in package["store_numbers"]
            ],
            "trained_at_utc": lineage.get(
                "trained_at_utc"
            ),
            "registered_at_utc": lineage.get(
                "registered_at_utc",
                lineage.get("trained_at_utc")
            ),
            "training_rows": int(
                lineage["training_rows"]
            ),
            "store_cutoffs": lineage["store_cutoffs"],
            "origin": lineage.get("origin", "trained")
        }

        destination = directory / f"{version_id}.json"

        if destination.exists():

            existing = json.loads(
                destination.read_text(encoding="utf-8")
            )

            if existing != metadata:
                raise ValueError(
                    "Conflicting model version metadata."
                )

            continue

        temporary = None

        try:

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=directory,
                suffix=".tmp",
                delete=False
            ) as file:

                temporary = Path(file.name)

                json.dump(
                    metadata,
                    file,
                    indent=2,
                    ensure_ascii=False
                )

            os.replace(temporary, destination)

            created += 1

        finally:

            if temporary is not None:
                temporary.unlink(missing_ok=True)

    return created


def read_model_versions(root, mode):

    directory = history_directory(root, mode)

    records = []
    unreadable = 0

    for file in directory.glob("*.json"):

        try:

            record = json.loads(
                file.read_text(encoding="utf-8")
            )

            if record["version_id"] != file.stem:
                raise ValueError("Version ID mismatch.")

            records.append({
                "version_id": record["version_id"],
                "family": record["family"],
                "stores": ", ".join(
                    str(store)
                    for store in record["store_numbers"]
                ),
                "trained_at_utc": record["trained_at_utc"],
                "registered_at_utc": record[
                    "registered_at_utc"
                ],
                "training_rows": record["training_rows"],
                "last_training_date": max(
                    record["store_cutoffs"].values()
                ),
                "origin": record["origin"]
            })

        except Exception:

            unreadable += 1

    columns = [
        "version_id",
        "family",
        "stores",
        "trained_at_utc",
        "registered_at_utc",
        "training_rows",
        "last_training_date",
        "origin"
    ]

    report = pd.DataFrame(records, columns=columns)

    if not report.empty:

        report = report.sort_values(
            "registered_at_utc",
            ascending=False
        ).reset_index(drop=True)

    return report, unreadable
