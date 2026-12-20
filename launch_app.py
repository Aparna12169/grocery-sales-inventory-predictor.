
import os
import sys
import json
import subprocess

from pathlib import Path
from urllib.parse import urlsplit


def prepare_auth_config(root, environment):

    path = root / ".streamlit" / "secrets.toml"

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    values = {
        key: environment.get(key, "").strip()
        for key in [
            "GROCERY_PUBLIC_URL",
            "GOOGLE_CLIENT_ID",
            "GOOGLE_CLIENT_SECRET",
            "GROCERY_COOKIE_SECRET"
        ]
    }

    if not all(values.values()):

        path.unlink(missing_ok=True)

        return False

    url = values["GROCERY_PUBLIC_URL"].rstrip("/")

    parsed = urlsplit(url)

    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.path
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
    ):

        raise ValueError("Invalid public HTTPS URL.")

    if len(values["GROCERY_COOKIE_SECRET"]) < 32:

        raise ValueError(
            "Cookie secret must contain at least 32 characters."
        )

    lines = [
        "[auth]",
        "redirect_uri = " + json.dumps(
            url + "/oauth2callback"
        ),
        "cookie_secret = " + json.dumps(
            values["GROCERY_COOKIE_SECRET"]
        ),
        "expose_tokens = []",
        "",
        "[auth.google]",
        "client_id = " + json.dumps(
            values["GOOGLE_CLIENT_ID"]
        ),
        "client_secret = " + json.dumps(
            values["GOOGLE_CLIENT_SECRET"]
        ),
        'server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"'
    ]

    fd = os.open(
        str(path),
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        0o600
    )

    with os.fdopen(fd, "w", encoding="utf-8") as file:

        file.write("\n".join(lines) + "\n")

    path.chmod(0o600)

    return True


def main():

    root = Path(__file__).resolve().parent

    os.chdir(root)

    # Never enable the private local bypass in Railway.

    os.environ.pop("GROCERY_TRUSTED_LOCAL", None)

    os.environ.pop(
        "GROCERY_PRIVATE_DATA_ROOT", None
    )

    mount = os.environ.get(
        "RAILWAY_VOLUME_MOUNT_PATH", ""
    )

    if mount:

        directory = Path(mount)

        if directory.is_absolute() and directory.is_dir():

            os.environ[
                "GROCERY_PRIVATE_DATA_ROOT"
            ] = str(directory.resolve())

            print("Persistent volume available.")

    configured = prepare_auth_config(
        root, os.environ
    )

    if not configured:

        print(
            "Authentication not configured. "
            "Public demo remains available."
        )

    # Offsite backups are opt-in. No R2 requests or new recurring services
    # are started with the default environment. The worker is independent
    # of the Streamlit request path and cannot make an app request fail.
    if (
        configured
        and os.environ.get("GROCERY_PRIVATE_DATA_ROOT")
        and os.environ.get("GROCERY_R2_BACKUP_ENABLED") == "1"
    ):
        try:
            worker_env = {
                name: value for name, value in os.environ.items()
                if name.startswith("GROCERY_R2_")
                or name in ("GROCERY_PRIVATE_DATA_ROOT", "PATH", "HOME",
                            "SSL_CERT_FILE", "SSL_CERT_DIR", "AWS_CA_BUNDLE",
                            "PYTHONUNBUFFERED")
            }
            subprocess.Popen(
                [sys.executable, str(root / "business_r2_backup.py"), "worker"],
                env=worker_env,
                cwd=root,
                close_fds=True,
            )
            print("Optional encrypted R2 backup worker started.", flush=True)
        except OSError:
            print("R2 backup worker could not start; app remains available.", flush=True)

    port = os.environ.get("PORT", "8501")

    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "business_upload_app.py",
            "--server.address=0.0.0.0",
            "--server.port=" + port,
            "--server.headless=true",
            "--server.maxUploadSize=20"
        ]
    )


if __name__ == "__main__":

    main()
