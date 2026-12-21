"""Opt-in encrypted offsite snapshots. Never restore directly over a live volume."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import tempfile
import time
import zipfile
from cryptography.fernet import Fernet

from business_sales_corrections import sales_write_lock

PREFIX = "grocery-backups/v1/"
MAX_SOURCE_BYTES = 128 * 1024 * 1024
MAX_ZIP_BYTES = 64 * 1024 * 1024
MAX_ENCRYPTED_BYTES = 90 * 1024 * 1024
MAX_BUCKET_BYTES = 3 * 1024 * 1024 * 1024
MAX_OBJECTS = 31
ACCOUNT = re.compile(r"[0-9a-f]{64}")
PROFILE = re.compile(r"[0-9a-f]{32}")
# Never include .streamlit secrets, login cookies, temporary uploads or demo files.
SHOP_FILE = re.compile(
    r"(?:real_shop_sales_data\.csv|inventory_real_shop\.sqlite3|"
    r"sales_correction_audit/[0-9a-f]{32}\.json|"
    r"model_version_history/real_shop/[0-9a-f]{12}\.json|"
    r"saved_business_models/real_shop_models\.(?:json|joblib))"
)
REQUIRED_ENV = (
    "GROCERY_R2_ACCOUNT_ID", "GROCERY_R2_BUCKET", "GROCERY_R2_ACCESS_KEY_ID",
    "GROCERY_R2_SECRET_ACCESS_KEY", "GROCERY_R2_ENCRYPTION_KEY"
)


def accepted_member(name):
    path = PurePosixPath(name)
    parts = path.parts
    if path.is_absolute() or str(path) != name or any(p in (".", "..") for p in parts):
        return False
    if len(parts) < 3 or parts[0] != "accounts" or not ACCOUNT.fullmatch(parts[1]):
        return False
    remaining = parts[2:]
    if remaining == ("shop_profiles.sqlite3",):
        return True
    if remaining[0] == "shop_profiles":
        if len(remaining) < 3 or not PROFILE.fullmatch(remaining[1]):
            return False
        remaining = remaining[2:]
    return bool(SHOP_FILE.fullmatch("/".join(remaining)))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def regular_within(path, root):
    """Reject every symlink in the path to avoid crossing account boundaries."""
    path = Path(path)
    root = Path(root)
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise ValueError("Unsafe backup path.") from None
    current = root
    for component in relative.parts:
        current = current / component
        if current.is_symlink():
            raise ValueError("Unsafe backup path.")
    return path.is_file()


def sqlite_snapshot(source, destination):
    deadline = time.monotonic() + 30

    def progress(status, remaining, total):
        if time.monotonic() > deadline:
            raise TimeoutError("SQLite snapshot timed out.")

    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=5)) as origin:
        with closing(sqlite3.connect(destination)) as copy:
            origin.backup(copy, pages=128, progress=progress, sleep=0.05)
            if copy.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("SQLite snapshot integrity check failed.")


def build_snapshot(data_root, encryption_key):
    """Create a bounded authenticated-encrypted ZIP of allowlisted business data."""
    root = Path(data_root).resolve(strict=True)
    cipher = Fernet(encryption_key)
    entries = {}
    total = 0
    model_pairs_skipped = 0

    with tempfile.TemporaryDirectory(prefix="grocery_r2_snapshot_") as tmp:
        scratch = Path(tmp)
        archive_path = scratch / "snapshot.zip"

        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            def read_file(path, limit=None):
                if not regular_within(path, root):
                    return None
                allowance = MAX_SOURCE_BYTES - total
                if limit is not None:
                    allowance = min(allowance, limit)
                if allowance < 0 or path.stat().st_size > allowance:
                    raise ValueError("Backup data size limit reached.")
                with path.open("rb") as file:
                    data = file.read(allowance + 1)
                if len(data) > allowance:
                    raise ValueError("Backup data size limit reached.")
                return data

            def add_bytes(name, data):
                nonlocal total
                if data is None:
                    return
                if not accepted_member(name) or name in entries:
                    raise ValueError("Unsafe or duplicate backup member.")
                total += len(data)
                if total > MAX_SOURCE_BYTES:
                    raise ValueError("Backup data size limit reached.")
                archive.writestr(name, data)
                entries[name] = {"bytes": len(data), "sha256": sha256(data)}

            def add_file(path):
                add_bytes(path.relative_to(root).as_posix(), read_file(path))

            def add_database(path):
                if not regular_within(path, root):
                    return None
                if path.stat().st_size > MAX_SOURCE_BYTES - total:
                    raise ValueError("Backup data size limit reached.")
                dest = scratch / "database_copy.sqlite3"
                dest.unlink(missing_ok=True)
                sqlite_snapshot(path, dest)
                # Online snapshot never copies a live SQLite file or WAL directly.
                with dest.open("rb") as file:
                    data = file.read(MAX_SOURCE_BYTES - total + 1)
                add_bytes(path.relative_to(root).as_posix(), data)
                return dest

            def add_json_dir(directory, filename_pattern):
                if directory.is_symlink():
                    raise ValueError("Unsafe backup path.")
                if directory.is_dir():
                    for path in sorted(directory.iterdir()):
                        if filename_pattern.fullmatch(path.name):
                            add_file(path)

            def add_shop(shop):
                nonlocal model_pairs_skipped
                sales = shop / "real_shop_sales_data.csv"
                # Use the same per-shop lock as upload, entry and correction.
                with sales_write_lock(sales):
                    add_file(sales)
                    add_json_dir(shop / "sales_correction_audit", re.compile(r"[0-9a-f]{32}\.json"))
                add_database(shop / "inventory_real_shop.sqlite3")
                add_json_dir(shop / "model_version_history" / "real_shop", re.compile(r"[0-9a-f]{12}\.json"))
                # A concurrently replaced model pair is a cache; recoverable by
                # retraining from the saved sales. Only include a matched pair.
                folder = shop / "saved_business_models"
                model = folder / "real_shop_models.joblib"
                metadata = folder / "real_shop_models.json"
                if model.is_symlink() or metadata.is_symlink() or folder.is_symlink():
                    raise ValueError("Unsafe backup path.")
                if model.is_file() or metadata.is_file():
                    meta = read_file(metadata, limit=1024 * 1024)
                    payload = read_file(model)
                    try:
                        valid = meta is not None and payload is not None and json.loads(meta)["model_checksum"] == sha256(payload)
                    except (ValueError, KeyError, TypeError):
                        valid = False
                    if valid:
                        if total + len(meta) + len(payload) > MAX_SOURCE_BYTES:
                            raise ValueError("Backup data size limit reached.")
                        add_bytes(metadata.relative_to(root).as_posix(), meta)
                        add_bytes(model.relative_to(root).as_posix(), payload)
                    else:
                        model_pairs_skipped += 1

            accounts = root / "accounts"
            if accounts.is_symlink():
                raise ValueError("Unsafe backup path.")
            if accounts.is_dir():
                for account in sorted(accounts.iterdir()):
                    if not ACCOUNT.fullmatch(account.name):
                        continue
                    if account.is_symlink() or not account.is_dir():
                        raise ValueError("Unsafe account storage.")
                    registry = add_database(account / "shop_profiles.sqlite3")
                    profiles = account / "shop_profiles"
                    if profiles.is_symlink():
                        raise ValueError("Unsafe profile storage.")
                    profile_ids = []
                    if registry is not None:
                        with closing(sqlite3.connect(registry)) as conn:
                            profile_ids = [row[0] for row in conn.execute("SELECT profile_id FROM shop_profiles")]
                    add_shop(account)
                    for profile_id in profile_ids:
                        if profile_id == "default":
                            continue
                        if not isinstance(profile_id, str) or not PROFILE.fullmatch(profile_id):
                            raise ValueError("Invalid shop profile in registry.")
                        shop = profiles / profile_id
                        if shop.is_symlink():
                            raise ValueError("Unsafe profile storage.")
                        if shop.is_dir():
                            add_shop(shop)

            manifest = {
                "schema_version": 1,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "files": entries,
                "model_pairs_skipped": model_pairs_skipped,
                "scope": "account profile registries and selected business records; snapshots taken per database/shop",
            }
            archive.writestr("manifest.json", json.dumps(manifest, sort_keys=True))

        if archive_path.stat().st_size > MAX_ZIP_BYTES:
            raise ValueError("Compressed backup exceeds size limit.")
        encrypted = cipher.encrypt(archive_path.read_bytes())
        if len(encrypted) > MAX_ENCRYPTED_BYTES:
            raise ValueError("Encrypted backup exceeds size limit.")
        return encrypted, manifest


def verify_snapshot(encrypted, encryption_key, destination=None):
    """Authenticate, verify SHA256, then optionally extract to a NEW directory."""
    if len(encrypted) > MAX_ENCRYPTED_BYTES:
        raise ValueError("Encrypted backup exceeds size limit.")
    plaintext = Fernet(encryption_key).decrypt(encrypted)
    if len(plaintext) > MAX_ZIP_BYTES:
        raise ValueError("Compressed backup exceeds size limit.")
    with zipfile.ZipFile(io.BytesIO(plaintext)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or "manifest.json" not in names:
            raise ValueError("Invalid backup manifest.")
        if sum(info.file_size for info in archive.infolist()) > MAX_SOURCE_BYTES + 8 * 1024 * 1024:
            raise ValueError("Uncompressed backup exceeds size limit.")
        manifest = json.loads(archive.read("manifest.json"))
        files = manifest["files"]
        if manifest.get("schema_version") != 1 or set(names) != set(files) | {"manifest.json"}:
            raise ValueError("Invalid backup manifest.")
        total = 0
        for name, record in files.items():
            if not accepted_member(name):
                raise ValueError("Unsafe backup member.")
            info = archive.getinfo(name)
            total += info.file_size
            if total > MAX_SOURCE_BYTES or info.file_size != record["bytes"]:
                raise ValueError("Backup size verification failed.")
            if sha256(archive.read(name)) != record["sha256"]:
                raise ValueError("Backup hash verification failed.")
        if destination is not None:
            dest = Path(destination)
            if dest.exists() or dest.is_symlink():
                raise ValueError("Recovery destination must not exist.")
            if not dest.parent.is_dir():
                raise ValueError("Recovery destination parent must exist.")
            with tempfile.TemporaryDirectory(prefix="grocery_restore_", dir=dest.parent) as temp:
                staged = Path(temp) / "data"
                staged.mkdir(mode=0o700)
                for name in files:
                    target = staged / name
                    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                    with target.open("xb") as output:
                        output.write(archive.read(name))
                    target.chmod(0o600)
                    if target.suffix == ".sqlite3":
                        with closing(sqlite3.connect(target.as_uri() + "?mode=ro", uri=True)) as conn:
                            if conn.execute("PRAGMA quick_check").fetchone() != ("ok",):
                                raise ValueError("Recovered database integrity check failed.")
                # Never replace an existing volume or destination.
                if dest.exists() or dest.is_symlink():
                    raise ValueError("Recovery destination must not exist.")
                staged.rename(dest)
        return manifest


def r2_config(environment):
    result = {name: environment.get(name, "").strip() for name in REQUIRED_ENV}
    if not all(result.values()):
        raise ValueError("R2 configuration incomplete.")
    if not re.fullmatch(r"[0-9a-f]{32}", result["GROCERY_R2_ACCOUNT_ID"]):
        raise ValueError("Invalid R2 account ID.")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", result["GROCERY_R2_BUCKET"]):
        raise ValueError("Invalid R2 bucket name.")
    Fernet(result["GROCERY_R2_ENCRYPTION_KEY"].encode("ascii"))
    return result


def r2_client(config):
    import boto3
    from botocore.config import Config
    return boto3.client(
        "s3", region_name="auto",
        endpoint_url=f"https://{config['GROCERY_R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=config["GROCERY_R2_ACCESS_KEY_ID"],
        aws_secret_access_key=config["GROCERY_R2_SECRET_ACCESS_KEY"],
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"},
                      connect_timeout=10, read_timeout=60, retries={"max_attempts": 2, "mode": "standard"},
                      request_checksum_calculation="when_required", response_checksum_validation="when_required")
    )


def get_verified_object(client, bucket, key, encryption_key, destination=None):
    response = client.get_object(Bucket=bucket, Key=key)
    body = response["Body"]
    try:
        encrypted = body.read(MAX_ENCRYPTED_BYTES + 1)
    finally:
        body.close()
    if len(encrypted) != response.get("ContentLength") or sha256(encrypted) != response.get("Metadata", {}).get("sha256"):
        raise ValueError("Remote backup checksum mismatch.")
    return encrypted, verify_snapshot(encrypted, encryption_key, destination)


def verify_remote_recovery(client, bucket, key, encryption_key):
    # Recover outside the live volume, verify databases, and remove the drill.
    with tempfile.TemporaryDirectory(prefix="grocery_r2_recovery_drill_") as folder:
        return get_verified_object(client, bucket, key, encryption_key, Path(folder) / "recovered")


def backup_once(client, bucket, data_root, encryption_key, day=None):
    day = day or datetime.now(timezone.utc).date().isoformat()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
        raise ValueError("Invalid snapshot date.")
    key = PREFIX + day + ".fernet"
    # The dedicated private bucket should contain backups only. Check ALL
    # objects, not merely our prefix, before uploading a bounded snapshot.
    objects = []
    token = None
    while True:
        args = {"Bucket": bucket, "MaxKeys": 1000}
        if token:
            args["ContinuationToken"] = token
        page = client.list_objects_v2(**args)
        objects.extend(page.get("Contents", []))
        if len(objects) > MAX_OBJECTS:
            raise ValueError("Backup bucket object limit reached; review its lifecycle.")
        if not page.get("IsTruncated"):
            break
        token = page["NextContinuationToken"]
    if any(obj["Key"] == key for obj in objects):
        _, manifest = verify_remote_recovery(client, bucket, key, encryption_key)
        return "already_verified", manifest
    if len(objects) >= MAX_OBJECTS:
        raise ValueError("Backup bucket object limit reached; review its lifecycle.")
    occupied = sum(obj["Size"] for obj in objects)
    encrypted, manifest = build_snapshot(data_root, encryption_key)
    if occupied + len(encrypted) > MAX_BUCKET_BYTES:
        raise ValueError("Backup bucket storage guard reached; review its lifecycle.")
    client.put_object(Bucket=bucket, Key=key, Body=encrypted,
                      ContentType="application/octet-stream",
                      Metadata={"sha256": sha256(encrypted), "format": "grocery-backup-v1"},
                      IfNoneMatch="*")
    downloaded, checked = verify_remote_recovery(client, bucket, key, encryption_key)
    if downloaded != encrypted or checked != manifest:
        raise ValueError("Remote backup verification failed.")
    return "uploaded_verified", manifest


def backup_status(message):
    # No customer data, file paths, credentials, or exception values in logs.
    print("R2 backup: " + message, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["worker", "once", "recover"])
    parser.add_argument("--date", help="UTC backup date YYYY-MM-DD (recover only)")
    parser.add_argument("--destination", help="New isolated recovery directory (recover only)")
    args = parser.parse_args()
    if os.getenv("GROCERY_R2_BACKUP_ENABLED") != "1":
        backup_status("disabled")
        return
    try:
        config = r2_config(os.environ)
        root = Path(os.environ["GROCERY_PRIVATE_DATA_ROOT"]).resolve(strict=True)
        bucket = config["GROCERY_R2_BUCKET"]
        key = config["GROCERY_R2_ENCRYPTION_KEY"].encode("ascii")
        if not re.fullmatch(r"[0-9a-fA-F]{32}", config["GROCERY_R2_ACCESS_KEY_ID"]):
            backup_status("invalid S3 Access Key ID format; use the 32-character R2 Access Key ID, not API Token")
            raise SystemExit(1)
        if not re.fullmatch(r"[0-9a-fA-F]{64}", config["GROCERY_R2_SECRET_ACCESS_KEY"]):
            backup_status("invalid S3 Secret Access Key format; use the matching 64-character R2 Secret Access Key")
            raise SystemExit(1)
        client = r2_client(config)
    except Exception:
        backup_status("configuration unavailable; check variables and SDK")
        raise SystemExit(1) from None
    if args.mode == "recover":
        if not args.date or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args.date) or not args.destination:
            parser.error("recover requires --date and --destination")
        destination = Path(args.destination).resolve()
        if destination.is_relative_to(root) or root.is_relative_to(destination) or destination.exists():
            parser.error("recovery must use a new directory outside the live data volume")
        encrypted, _ = get_verified_object(client, bucket, PREFIX + args.date + ".fernet", key)
        verify_snapshot(encrypted, key, destination)
        backup_status("isolated recovery verified")
        return
    last_verified_day = None
    while True:
        day = datetime.now(timezone.utc).date().isoformat()
        if last_verified_day != day:
            try:
                result, manifest = backup_once(client, bucket, root, key, day)
                backup_status(result)
                backup_status("isolated recovery verified")
                if manifest["model_pairs_skipped"]:
                    backup_status("some retrainable model caches were skipped")
                last_verified_day = day
            except Exception as error:
                # Emit only allowlisted SDK error codes and operation names, never raw messages or request data.
                from botocore.exceptions import ClientError
                detail = type(error).__name__
                if isinstance(error, ClientError):
                    known_codes = {"AccessDenied", "InvalidAccessKeyId", "SignatureDoesNotMatch",
                                   "NoSuchBucket", "NoSuchKey", "InvalidArgument", "InvalidRequest",
                                   "NotImplemented", "MethodNotAllowed", "PreconditionFailed",
                                   "AuthorizationHeaderMalformed", "ExpiredToken", "InvalidToken",
                                   "RequestTimeTooSkewed", "SlowDown", "ServiceUnavailable",
                                   "400", "401", "403", "404", "405", "412", "429", "500", "503"}
                    code = error.response.get("Error", {}).get("Code")
                    operation = error.operation_name
                    detail += ": " + (code if code in known_codes else "other S3 error")
                    message = str(error.response.get("Error", {}).get("Message", "")).lower()
                    if "credential access key" in message and "length" in message:
                        detail += "; Access Key ID format rejected"
                    elif "signature" in message:
                        detail += "; credential signature rejected"
                    elif "bucket" in message and ("invalid" in message or "not exist" in message):
                        detail += "; bucket configuration rejected"
                    if operation in {"ListObjectsV2", "PutObject", "GetObject"}:
                        detail += " during " + operation
                backup_status("FAILED (" + detail + "); review configuration, quota and logs")
                if args.mode == "once":
                    raise SystemExit(1) from None
        if args.mode == "once":
            break
        time.sleep(3600)


if __name__ == "__main__":
    main()
