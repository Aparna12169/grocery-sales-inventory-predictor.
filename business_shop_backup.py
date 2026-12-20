"""Export a selected shop's records without exposing accounts, credentials or models."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import io
import json
import sqlite3
import tempfile
import zipfile
from business_sales_corrections import sales_write_lock

MAX_EXPORT_BYTES = 32 * 1024 * 1024


def create_shop_backup(shop_root):
    root = Path(shop_root).resolve(strict=True)
    entries = {}
    total = 0

    def add_file(path, name, allowed_root=root):
        nonlocal total
        if path.is_symlink() or not path.resolve().is_relative_to(allowed_root):
            raise ValueError("Unsafe backup file path.")
        if not path.is_file():
            return
        size = path.stat().st_size
        if total + size > MAX_EXPORT_BYTES:
            raise ValueError("Shop backup exceeds the 32 MB export limit.")
        with path.open("rb") as source:
            content = source.read(MAX_EXPORT_BYTES - total + 1)
        total += len(content)
        if total > MAX_EXPORT_BYTES:
            raise ValueError("Shop backup exceeds the 32 MB export limit.")
        entries[name] = content

    with sales_write_lock(root / "real_shop_sales_data.csv"):
        add_file(root / "real_shop_sales_data.csv", "real_shop_sales_data.csv")
        audit = root / "sales_correction_audit"
        if audit.is_symlink():
            raise ValueError("Unsafe backup file path.")
        if audit.is_dir():
            for path in sorted(audit.glob("*.json")):
                add_file(path, "sales_correction_audit/" + path.name)

    # SQLite's online backup API gives a consistent database snapshot even
    # if another session is writing inventory at the same time.
    inventory = root / "inventory_real_shop.sqlite3"
    if inventory.is_symlink():
        raise ValueError("Unsafe backup file path.")
    if inventory.is_file():
        if inventory.stat().st_size + total > MAX_EXPORT_BYTES:
            raise ValueError("Shop backup exceeds the 32 MB export limit.")
        with tempfile.TemporaryDirectory() as temp_dir:
            snapshot = Path(temp_dir) / inventory.name
            source = sqlite3.connect(inventory.as_uri() + "?mode=ro", uri=True, timeout=10)
            try:
                target = sqlite3.connect(snapshot)
                try:
                    source.backup(target)
                    if target.execute("PRAGMA quick_check").fetchone() != ("ok",):
                        raise ValueError("Inventory backup verification failed.")
                finally:
                    target.close()
            finally:
                source.close()
            add_file(snapshot, inventory.name, Path(temp_dir).resolve())

    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "selected shop",
        "format": "shop records export; not a complete server snapshot",
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in entries.items()},
    }
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
    return output.getvalue(), manifest["created_at_utc"]
