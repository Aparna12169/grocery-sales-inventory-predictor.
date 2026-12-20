
import hashlib
import math
import shutil
import tempfile
import time

from pathlib import Path


def verified_account_key(claims):

    # Accept claims only from the application's
    # verified Google OIDC session.

    issuer = claims.get("iss")

    subject = claims.get("sub")

    if issuer not in [
        "accounts.google.com",
        "https://accounts.google.com"
    ]:

        raise PermissionError("Unrecognized identity provider.")

    if (
        not isinstance(subject, str)
        or not subject
        or len(subject) > 255
        or not subject.isascii()
        or not subject.isprintable()
    ):

        raise PermissionError("Invalid account identity.")

    try:

        expires = float(claims["exp"])

    except (KeyError, TypeError, ValueError):

        raise PermissionError("Invalid sign-in session.")

    if not math.isfinite(expires) or expires <= time.time():

        raise PermissionError("Sign-in session expired.")

    identity = (
        "https://accounts.google.com"
        + "\0"
        + subject
    )

    return hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()


def account_storage_root(data_root, claims):

    account_key = verified_account_key(claims)

    root = Path(data_root).resolve()

    accounts = root / "accounts"
    directory = accounts / account_key

    # A storage alias must never redirect one account to another account.
    if accounts.is_symlink() or directory.is_symlink() or directory.resolve() != directory:

        raise PermissionError("Invalid account storage path.")

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    return directory


def create_demo_workspace(app_root):

    root = Path(
        tempfile.mkdtemp(prefix="grocery_demo_")
    )

    # Copy only the explicitly approved demo dataset.
    # Never copy existing real shop records or models.

    source = Path(app_root) / "demo_sales_sample.csv"

    if source.is_file():

        shutil.copy2(
            source,
            root / "saved_sales_data.csv"
        )

        from business_demo_data import seed_demo_inventory

        seed_demo_inventory(root)


    return root
