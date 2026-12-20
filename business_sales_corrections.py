
import hashlib
import io
import json
import os
import tempfile
import time
from contextlib import contextmanager
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


@contextmanager
def sales_write_lock(csv_path, timeout=10):
    """Serialize read/modify/write operations for one shop across sessions."""
    lock_path = Path(csv_path).with_suffix(".csv.lock")
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(lock_path), flags, 0o600)
    locked = False
    try:
        deadline = time.monotonic() + timeout
        while not locked:
            try:
                if os.name == "nt":
                    import msvcrt
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except (BlockingIOError, PermissionError):
                if time.monotonic() >= deadline:
                    raise ValueError("Another session is saving sales. Please try again.")
                time.sleep(0.05)
        yield
    finally:
        # Closing the descriptor releases the operating-system file lock.
        os.close(fd)


def save_sales_bytes(csv_path, content):
    """Caller must hold sales_write_lock while checking and replacing records."""
    _atomic_write(csv_path, content)

def data_fingerprint(content):
    return hashlib.sha256(content).hexdigest()


def _atomic_write(path, content):

    path = Path(path)

    fd, temp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=path.name + "."
    )

    try:

        with os.fdopen(fd, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temp_name, path)

    finally:
        Path(temp_name).unlink(missing_ok=True)


def _correct_sales_record_unlocked(
    csv_path,
    expected_hash,
    sale_date,
    store_id,
    family,
    new_sales,
    new_promotions,
    validator
):

    csv_path = Path(csv_path)

    original = csv_path.read_bytes()

    if data_fingerprint(original) != expected_hash:
        raise ValueError(
            "Sales data changed. Review the record again."
        )

    sales_value = float(new_sales)
    promotion_value = float(new_promotions)

    if (
        not np.isfinite(sales_value)
        or sales_value < 0
        or not np.isfinite(promotion_value)
        or promotion_value < 0
        or not promotion_value.is_integer()
    ):
        raise ValueError("Invalid corrected sales or promotion values.")

    data = pd.read_csv(io.BytesIO(original))

    category = str(family).strip().upper()

    date = pd.Timestamp(sale_date).normalize()

    mask = (
        (pd.to_datetime(data["date"]).dt.normalize() == date)
        & (pd.to_numeric(data["store_nbr"]) == int(store_id))
        & (data["family"].astype(str).str.strip().str.upper() == category)
    )

    if mask.sum() != 1:
        raise ValueError("The existing sales record could not be identified uniquely.")

    old_sales = float(data.loc[mask, "sales"].iloc[0])
    old_promotions = int(data.loc[mask, "onpromotion"].iloc[0])

    if (
        old_sales == sales_value
        and old_promotions == int(promotion_value)
    ):
        return {"status": "unchanged"}

    data["sales"] = pd.to_numeric(data["sales"]).astype(float)

    data.loc[mask, "sales"] = sales_value
    data.loc[mask, "onpromotion"] = int(promotion_value)

    candidate = data.to_csv(
        index=False
    ).encode("utf-8")

    _, _, error = validator(candidate)

    if error:
        raise ValueError(error)

    audit_dir = csv_path.parent / "sales_correction_audit"

    audit_dir.mkdir(exist_ok=True)

    transaction_id = uuid.uuid4().hex

    audit_path = audit_dir / (transaction_id + ".json")

    audit = {
        "transaction_id": transaction_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "date": date.date().isoformat(),
        "store_nbr": int(store_id),
        "family": category,
        "old_sales": old_sales,
        "new_sales": sales_value,
        "old_promotions": old_promotions,
        "new_promotions": int(promotion_value),
        "before_hash": expected_hash,
        "after_hash": data_fingerprint(candidate),
        "status": "pending"
    }

    def save_audit():
        _atomic_write(
            audit_path,
            json.dumps(audit, indent=2).encode("utf-8")
        )

    save_audit()

    try:

        if data_fingerprint(csv_path.read_bytes()) != expected_hash:
            raise ValueError(
                "Sales data changed. Review the record again."
            )

        _atomic_write(csv_path, candidate)

    except Exception:

        audit["status"] = "aborted"

        try:
            save_audit()
        except OSError:
            pass

        raise

    audit["status"] = "committed"

    try:
        save_audit()
    except OSError:
        return {
            "status": "saved_audit_pending",
            "audit_id": transaction_id
        }

    return {
        "status": "corrected",
        "audit_id": transaction_id
    }


def correct_sales_record(csv_path, expected_hash, sale_date, store_id, family,
                         new_sales, new_promotions, validator):
    with sales_write_lock(csv_path):
        return _correct_sales_record_unlocked(
            csv_path, expected_hash, sale_date, store_id, family,
            new_sales, new_promotions, validator
        )
