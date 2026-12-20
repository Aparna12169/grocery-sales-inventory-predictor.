"""Local offline R2 protocol simulation; no cloud accounts or customer data."""
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile
from cryptography.fernet import Fernet, InvalidToken

import business_r2_backup as r2
from business_account_access import account_storage_root
from business_shop_profiles import create_shop_profile, shop_storage_root, list_shop_profiles
import business_inventory as inventory


class FakeS3:
    def __init__(self):
        self.objects = {}
        self.put_count = 0
    def list_objects_v2(self, **kwargs):
        return {"Contents": [{"Key": k, "Size": len(v[0])} for k, v in self.objects.items()], "IsTruncated": False}
    def put_object(self, **kwargs):
        key = kwargs["Key"]
        assert kwargs["IfNoneMatch"] == "*"
        assert key not in self.objects
        self.objects[key] = (kwargs["Body"], kwargs["Metadata"])
        self.put_count += 1
    def get_object(self, **kwargs):
        body, meta = self.objects[kwargs["Key"]]
        return {"Body": io.BytesIO(body), "ContentLength": len(body), "Metadata": meta}


class R2BackupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.volume = Path(self.tmp.name) / "volume"
        self.volume.mkdir()
        self.a = account_storage_root(self.volume, {"iss":"https://accounts.google.com","sub":"synthetic-1","exp":time.time()+600})
        self.b = account_storage_root(self.volume, {"iss":"https://accounts.google.com","sub":"synthetic-2","exp":time.time()+600})
        self.profile_id = create_shop_profile(self.a, "Synthetic second shop")
        self.shop = shop_storage_root(self.a, self.profile_id)
        list_shop_profiles(self.b)
        self.key = Fernet.generate_key()
        self.s3 = FakeS3()
        self.sales = b"date,store_nbr,family,sales,onpromotion\n2026-01-01,1,DAIRY,8,0\n"
        (self.shop / "real_shop_sales_data.csv").write_bytes(self.sales)
        (self.b / "real_shop_sales_data.csv").write_bytes(b"shop B synthetic")
        db = inventory.inventory_database_path(self.shop, "Real Shop Mode")
        inventory.initialize_inventory(db)
        with sqlite3.connect(db) as conn:
            conn.execute("INSERT INTO inventory_products VALUES (1,'MILK','Milk','DAIRY','packet',1000)")
        (self.volume / "secrets.toml").write_text("Never include this")
        (self.a / "secrets.toml").write_text("Never include this")
        (self.shop / "saved_business_models").mkdir()
        model = b"synthetic model cache (never deserialized)"
        (self.shop / "saved_business_models/real_shop_models.joblib").write_bytes(model)
        (self.shop / "saved_business_models/real_shop_models.json").write_text(json.dumps({"model_checksum": hashlib.sha256(model).hexdigest()}))

    def test_encrypted_upload_and_recovery(self):
        state, manifest = r2.backup_once(self.s3, "private-bucket", self.volume, self.key, "2026-12-20")
        self.assertEqual(state, "uploaded_verified")
        self.assertEqual(self.s3.put_count, 1)
        key = r2.PREFIX + "2026-12-20.fernet"
        encrypted, meta = self.s3.objects[key]
        self.assertNotIn(self.sales, encrypted)
        self.assertEqual(meta["sha256"], hashlib.sha256(encrypted).hexdigest())
        dest = Path(self.tmp.name) / "recovery"
        r2.verify_snapshot(encrypted, self.key, dest)
        restored_shop = dest / self.shop.relative_to(self.volume)
        self.assertEqual((restored_shop / "real_shop_sales_data.csv").read_bytes(), self.sales)
        self.assertTrue((restored_shop / "saved_business_models/real_shop_models.joblib").is_file())
        self.assertEqual((dest / self.b.relative_to(self.volume) / "real_shop_sales_data.csv").read_bytes(), b"shop B synthetic")
        with sqlite3.connect(restored_shop / "inventory_real_shop.sqlite3") as conn:
            self.assertEqual(conn.execute("PRAGMA quick_check").fetchone(), ("ok",))
            self.assertEqual(conn.execute("SELECT sku FROM inventory_products").fetchall(), [("MILK",)])
        with sqlite3.connect(dest / self.a.relative_to(self.volume) / "shop_profiles.sqlite3") as conn:
            self.assertIn(self.profile_id, [x[0] for x in conn.execute("SELECT profile_id FROM shop_profiles")])
        self.assertFalse(any("secrets" in name for name in manifest["files"]))
        self.assertFalse(any(name.endswith(".lock") for name in manifest["files"]))
        self.assertEqual((self.shop / "real_shop_sales_data.csv").read_bytes(), self.sales)

    def test_daily_idempotence(self):
        for _ in range(2):
            status, _ = r2.backup_once(self.s3, "private-bucket", self.volume, self.key, "2026-12-20")
        self.assertEqual(status, "already_verified")
        self.assertEqual(self.s3.put_count, 1)

    def test_wrong_key_and_corrupt_ciphertext(self):
        encrypted, _ = r2.build_snapshot(self.volume, self.key)
        with self.assertRaises(InvalidToken):
            r2.verify_snapshot(encrypted, Fernet.generate_key())
        with self.assertRaises(InvalidToken):
            r2.verify_snapshot(encrypted[:-8] + b"00000000", self.key)

    def test_remote_corruption_rejected(self):
        r2.backup_once(self.s3, "private-bucket", self.volume, self.key, "2026-12-20")
        key = r2.PREFIX + "2026-12-20.fernet"
        payload, meta = self.s3.objects[key]
        self.s3.objects[key] = (payload + b"corruption", meta)
        with self.assertRaisesRegex(ValueError, "checksum"):
            r2.backup_once(self.s3, "private-bucket", self.volume, self.key, "2026-12-20")

    def test_never_overwrites_existing_destination(self):
        encrypted, _ = r2.build_snapshot(self.volume, self.key)
        with self.assertRaises(ValueError):
            r2.verify_snapshot(encrypted, self.key, self.volume)
        self.assertEqual((self.shop / "real_shop_sales_data.csv").read_bytes(), self.sales)

    def test_symlink_rejected(self):
        (self.shop / "real_shop_sales_data.csv").unlink()
        (self.shop / "real_shop_sales_data.csv").symlink_to(self.b / "real_shop_sales_data.csv")
        with self.assertRaises(ValueError):
            r2.build_snapshot(self.volume, self.key)

    def test_unauthorised_archive_path_rejected(self):
        bad = "../escape.txt"
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(bad, b"x")
            archive.writestr("manifest.json",json.dumps({"schema_version":1,"files":{bad:{"bytes":1,"sha256":r2.sha256(b"x")}}}))
        with self.assertRaisesRegex(ValueError,"Unsafe"):
            r2.verify_snapshot(Fernet(self.key).encrypt(buffer.getvalue()), self.key)

    def test_mismatched_model_is_skipped(self):
        (self.shop / "saved_business_models/real_shop_models.json").write_text('{"model_checksum":"bad"}')
        encrypted, manifest = r2.build_snapshot(self.volume, self.key)
        self.assertEqual(manifest["model_pairs_skipped"], 1)
        self.assertFalse(any("saved_business_models" in n for n in manifest["files"]))
        r2.verify_snapshot(encrypted,self.key)

    def test_source_guard_and_remote_byte_guard(self):
        with patch("business_r2_backup.MAX_SOURCE_BYTES", 10), self.assertRaises(ValueError):
            r2.build_snapshot(self.volume,self.key)
        with patch("business_r2_backup.MAX_BUCKET_BYTES", 1), self.assertRaises(ValueError):
            r2.backup_once(self.s3,"private-bucket",self.volume,self.key,"2026-12-20")
        self.assertEqual(self.s3.put_count, 0)

    def test_remote_object_guard(self):
        self.s3.objects["unrelated"] = (b"x", {})
        with patch("business_r2_backup.MAX_OBJECTS", 1), self.assertRaises(ValueError):
            r2.backup_once(self.s3,"private-bucket",self.volume,self.key,"2026-12-20")
        self.assertEqual(self.s3.put_count, 0)

    def test_config_fail_closed(self):
        with self.assertRaises(ValueError):
            r2.r2_config({})
        env = dict(zip(r2.REQUIRED_ENV, ["a"*32,"grocery-backups", "test", "test", self.key.decode()]))
        self.assertEqual(r2.r2_config(env)["GROCERY_R2_BUCKET"],"grocery-backups")
        env["GROCERY_R2_ACCOUNT_ID"] = "https://untrusted.example"
        with self.assertRaises(ValueError):
            r2.r2_config(env)


if __name__ == "__main__":
    unittest.main()
