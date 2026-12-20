# Optional Cloudflare R2 backups

This feature does not move the live SQLite databases away from the Railway volume, and does not start until explicitly enabled. It creates one encrypted offsite snapshot per UTC day while the service is running. Existing manual shop ZIP exports are unchanged.

## Setup (owner/admin)

1. Sign up or sign in at https://dash.cloudflare.com/sign-up. Open **Storage & databases > R2 > Overview**. Review the R2 subscription checkout and metered billing terms. Standard storage includes 10 GB-month free monthly usage; overages and other bucket usage may be billed. Do not complete checkout if you do not accept those terms.
2. Create a dedicated Standard-storage bucket, for example `grocery-private-backups`. Keep public access/r2.dev and custom-domain access disabled. Do not share bucket links. Do not store other application files in this bucket.
3. Set a lifecycle expiry rule for the `grocery-backups/v1/` prefix after 30 days. Do not enable Infrequent Access. Verify the lifecycle rule. Lifecycle deletion is irreversible.
4. In R2's Manage API Tokens, create an **Object Read & Write** S3 credential scoped only to that dedicated bucket. Record the Account ID, Access Key ID and Secret Access Key. Store keys in a password manager and never send them in chat or commit them.
5. Generate a unique 32-byte encryption key locally with the Python standard library:
   `python -c "import secrets,base64; print(base64.urlsafe_b64encode(secrets.token_bytes(32)).decode())"`
   Preserve a separate secure offline/password-manager copy. Losing this key makes existing encrypted backups unrecoverable. Never reset it without a key-rotation/recovery plan.
6. Open the existing Grocery Predictor service on Railway, then Variables. Set the following in the service, preferably sealed/sensitive. Enter credentials directly in Railway; do not paste them into chat or source code.

| Variable | Value |
| --- | --- |
| GROCERY_R2_ACCOUNT_ID | Cloudflare Account ID |
| GROCERY_R2_BUCKET | Name of the private Standard bucket |
| GROCERY_R2_ACCESS_KEY_ID | R2 S3 Access Key ID |
| GROCERY_R2_SECRET_ACCESS_KEY | R2 S3 Secret Access Key |
| GROCERY_R2_ENCRYPTION_KEY | Generated encryption key |
| GROCERY_R2_BACKUP_ENABLED | Initially 0, enable with 1 only after reviewing the setup |

The default endpoint is `https://ACCOUNT_ID.r2.cloudflarestorage.com` (no jurisdiction-specific endpoint). 

7. For the first live check, use a dedicated synthetic QA fixture on a separate test deployment/volume, or explicitly approve encrypting all existing accounts on the current volume into the private configured bucket. This worker is volume-wide, not just a selected shop. After that approval, set ENABLED to 1 and deploy. Check Railway logs for `R2 backup: uploaded_verified` and verify the dated object exists in R2. A same-day restart verifies the existing object instead of overwriting it.
8. Run a real R2 recovery drill using authorized access in an isolated environment before relying on this for paying customers. The recovery command never restores in place:
   `python business_r2_backup.py recover --date YYYY-MM-DD --destination /path/to/new-recovery-dir`
   The same environment variables and key must be available. Use a new directory outside the live volume. Test the restored sales CSVs and SQLite database integrity; the script checks hashes and SQLite consistency before publishing the recovered directory. Do not overwrite production data without a separate administrator-approved recovery plan.

## Scope and safeguards

- Includes account shop registries, saved sales, SQLite inventory/SKU history, correction records, model-version metadata and matched saved-model pairs. It excludes credentials, demo data, temporary files and unrecognized files. Model caches that are being replaced or have invalid checksums are skipped; they can be retrained from sales history.
- Authenticated encryption (Fernet) occurs before any upload. Encrypted ZIP objects use a date-based name, not a shop name. S3 requests use TLS; uploads are conditional and verified by downloading the encrypted object and checking its integrity.
- Each SQLite database is captured using its online backup API. Sales files and audit entries use per-shop write locks. This is not a globally atomic multi-shop database transaction.
- Limits: 128 MiB source data, 64 MiB compressed ZIP, 90 MiB encrypted object, at most 31 objects and 3 GiB in the dedicated bucket. Backups that exceed those limits fail visibly in the logs. These limits reduce accidental usage; they do not cap Cloudflare account-wide charges or Railway network usage. The worker does not delete older backups; the owner's lifecycle rule controls expiry.
- One time per UTC day, at startup and then checked hourly while running. A sleeping/free-tier Railway service cannot guarantee a daily backup; verify freshness, and continue downloading manual backups until a dependable scheduling/monitoring method is in place.
- This provides offsite recovery, not expanded live database capacity, automated live failover or a paid-service SLA. A larger volume or database migration is a separate issue.
- No R2 credentials, bucket, subscription, payments, or live transfer are configured by the code installation itself.

## References

- https://developers.cloudflare.com/r2/get-started/
- https://developers.cloudflare.com/r2/pricing/
- https://developers.cloudflare.com/r2/api/tokens/
- https://developers.cloudflare.com/r2/buckets/object-lifecycles/
