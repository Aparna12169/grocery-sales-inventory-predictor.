
import sqlite3
import uuid
import re
import unicodedata

from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager

import pandas as pd


@contextmanager
def profile_connection(root):

    root = Path(root)

    root.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(
        str(root / "shop_profiles.sqlite3"),
        timeout=10
    )

    try:

        with conn:
            yield conn

    finally:

        conn.close()


def normalize_shop_name(name):

    if name is None:
        raise ValueError("Enter a shop name.")

    name = unicodedata.normalize(
        "NFKC", str(name)
    ).strip()

    if not name or len(name) > 80:

        raise ValueError(
            "Shop name must contain 1 to 80 characters."
        )

    return name, name.casefold()


def initialize_shop_profiles(root):

    with profile_connection(root) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS shop_profiles (
                profile_id TEXT PRIMARY KEY,
                shop_name TEXT NOT NULL,
                name_key TEXT NOT NULL UNIQUE,
                created_at_utc TEXT NOT NULL
            )
        """)

        conn.execute("""
            INSERT OR IGNORE INTO shop_profiles
            (
                profile_id,
                shop_name,
                name_key,
                created_at_utc
            )
            VALUES (?, ?, ?, ?)
        """, (
            "default",
            "My shop",
            "my shop",
            datetime.now(timezone.utc).isoformat()
        ))


def create_shop_profile(root, shop_name):

    name, name_key = normalize_shop_name(shop_name)

    initialize_shop_profiles(root)

    profile_id = uuid.uuid4().hex

    try:

        with profile_connection(root) as conn:

            conn.execute("""
                INSERT INTO shop_profiles
                (
                    profile_id,
                    shop_name,
                    name_key,
                    created_at_utc
                )
                VALUES (?, ?, ?, ?)
            """, (
                profile_id,
                name,
                name_key,
                datetime.now(timezone.utc).isoformat()
            ))

    except sqlite3.IntegrityError as error:

        raise ValueError(
            "A shop with this name already exists."
        ) from error

    return profile_id


def list_shop_profiles(root):

    initialize_shop_profiles(root)

    with profile_connection(root) as conn:

        return pd.read_sql_query("""
            SELECT
                profile_id,
                shop_name,
                created_at_utc
            FROM shop_profiles

            ORDER BY
                CASE WHEN profile_id = 'default'
                    THEN 0 ELSE 1 END,
                created_at_utc,
                shop_name
        """, conn)


def shop_storage_root(root, profile_id):

    root = Path(root)

    initialize_shop_profiles(root)

    with profile_connection(root) as conn:

        exists = conn.execute("""
            SELECT 1
            FROM shop_profiles
            WHERE profile_id = ?
        """, (profile_id,)).fetchone()

    if not exists:

        raise ValueError("Shop profile not found.")

    if profile_id == "default":

        return root

    if not re.fullmatch(
        r"[0-9a-f]{32}", profile_id
    ):

        raise ValueError("Invalid shop profile ID.")

    root = root.resolve()
    profiles = root / "shop_profiles"
    directory = profiles / profile_id

    if profiles.is_symlink() or directory.is_symlink() or directory.resolve() != directory:
        raise ValueError("Invalid shop storage path.")

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    return directory
