"""Synthetic account-isolation, backup, and recovery checks. No production access."""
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
from concurrent.futures import ThreadPoolExecutor
from business_sales_corrections import sales_write_lock, save_sales_bytes, data_fingerprint, correct_sales_record

from business_account_access import account_storage_root, verified_account_key, create_demo_workspace
from business_shop_profiles import create_shop_profile, shop_storage_root, list_shop_profiles
from business_shop_backup import create_shop_backup
import business_inventory as inv
from business_ui_locale import OVERRIDES

def claims(subject="synthetic-user-a"):
    return {"iss": "https://accounts.google.com", "sub": subject, "exp": time.time()+3600}

class CommercialStorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.a = account_storage_root(self.root, claims())
        self.b = account_storage_root(self.root, claims("synthetic-user-b"))

    def test_account_isolation_and_returning_user(self):
        self.assertNotEqual(self.a, self.b)
        self.assertEqual(self.a, account_storage_root(self.root, claims()))
        first = claims(); first["iss"] = "accounts.google.com"
        self.assertEqual(self.a, account_storage_root(self.root, first))
        (self.a / "real_shop_sales_data.csv").write_text("private A")
        self.assertFalse((self.b / "real_shop_sales_data.csv").exists())

    def test_invalid_identity(self):
        for invalid in ({**claims(), "iss":"unknown"}, {**claims(),"sub":""}, {**claims(),"exp":time.time()-1}, {**claims(),"exp":float("nan")}, {**claims(),"exp":None}):
            with self.subTest(invalid=invalid), self.assertRaises(PermissionError):
                verified_account_key(invalid)

    def test_account_alias_rejected(self):
        self.b.rmdir()
        self.b.symlink_to(self.a, target_is_directory=True)
        with self.assertRaises(PermissionError):
            account_storage_root(self.root, claims("synthetic-user-b"))

    def test_shop_registry_isolation(self):
        profile = create_shop_profile(self.a, "Shop one")
        p = shop_storage_root(self.a, profile)
        self.assertNotEqual(self.a, p)
        self.assertNotIn(profile, list_shop_profiles(self.b)["profile_id"].tolist())
        with self.assertRaises(ValueError):
            shop_storage_root(self.b, profile)
        self.assertEqual(p, shop_storage_root(self.a, profile))

    def test_shop_alias_rejected(self):
        profile = create_shop_profile(self.a, "Shop one")
        p = shop_storage_root(self.a, profile)
        p.rmdir()
        p.symlink_to(self.b, target_is_directory=True)
        with self.assertRaises(ValueError):
            shop_storage_root(self.a, profile)

    def test_demo_is_separate(self):
        app_root = Path(__file__).resolve().parents[1]
        a = create_demo_workspace(app_root)
        b = create_demo_workspace(app_root)
        import shutil
        self.addCleanup(shutil.rmtree, a, True)
        self.addCleanup(shutil.rmtree, b, True)
        (a / "test.txt").write_text("demo A")
        self.assertNotEqual(a, b)
        self.assertFalse((b / "test.txt").exists())
        self.assertFalse((a / "real_shop_sales_data.csv").exists())

    def test_backup_export_and_recovery(self):
        contents = b"date,store_nbr,family,sales,onpromotion\n2026-01-01,1,DAIRY,7,0\n"
        (self.a / "real_shop_sales_data.csv").write_bytes(contents)
        db = inv.inventory_database_path(self.a, "Real Shop Mode")
        inv.initialize_inventory(db)
        with sqlite3.connect(db) as conn:
            conn.execute("INSERT INTO inventory_products VALUES (1,'MILK','Milk','DAIRY','packet',1000)")
        audit = self.a / "sales_correction_audit"; audit.mkdir()
        (audit / "sample.json").write_text('{"status":"corrected"}')
        profile = create_shop_profile(self.a,"Other shop")
        (shop_storage_root(self.a,profile) / "real_shop_sales_data.csv").write_text("OTHER SHOP")
        (self.b / "real_shop_sales_data.csv").write_text("OTHER ACCOUNT")
        (self.a / "secret.toml").write_text("secret")
        (self.a / "saved_business_models").mkdir()
        payload, timestamp = create_shop_backup(self.a)
        self.assertTrue(timestamp)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            self.assertEqual(set(archive.namelist()), {"real_shop_sales_data.csv", "inventory_real_shop.sqlite3", "sales_correction_audit/sample.json", "manifest.json"})
            manifest = json.loads(archive.read("manifest.json"))
            for n, digest in manifest["sha256"].items():
                self.assertEqual(hashlib.sha256(archive.read(n)).hexdigest(),digest)
            # Recovery drill into an isolated directory, never overwriting production.
            restore = self.root / "restored"; restore.mkdir()
            for n in manifest["sha256"]:
                destination = restore / n
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.read(n))
            self.assertEqual((restore / "real_shop_sales_data.csv").read_bytes(),contents)
            with sqlite3.connect(restore / db.name) as conn:
                self.assertEqual(conn.execute("PRAGMA quick_check").fetchone(),("ok",))
                self.assertEqual(conn.execute("SELECT sku,product_name FROM inventory_products").fetchall(),[("MILK","Milk")])
            self.assertEqual(json.loads((restore / "sales_correction_audit/sample.json").read_text())["status"],"corrected")
        self.assertEqual((self.a / "real_shop_sales_data.csv").read_bytes(),contents)

    def test_backup_rejects_unsafe_symlink(self):
        (self.b / "real_shop_sales_data.csv").write_text("private B")
        (self.a / "real_shop_sales_data.csv").symlink_to(self.b / "real_shop_sales_data.csv")
        with self.assertRaises(ValueError):
            create_shop_backup(self.a)

    def test_backup_size_limit(self):
        (self.a / "real_shop_sales_data.csv").write_text("123456")
        with patch("business_shop_backup.MAX_EXPORT_BYTES", 5), self.assertRaises(ValueError):
            create_shop_backup(self.a)

    def test_backup_empty_shop(self):
        payload, _ = create_shop_backup(self.a)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            self.assertEqual(json.loads(archive.read("manifest.json"))["sha256"],{})

    def test_concurrent_sales_writes(self):
        csv = self.a / "real_shop_sales_data.csv"
        csv.write_bytes(b"header\n")
        def append(index):
            with sales_write_lock(csv):
                content = csv.read_bytes()
                time.sleep(0.01)
                save_sales_bytes(csv, content + f"{index}\n".encode())
        with ThreadPoolExecutor(max_workers=6) as executor:
            list(executor.map(append, range(12)))
        self.assertEqual(set(csv.read_text().splitlines()[1:]), {str(i) for i in range(12)})
        self.assertEqual(len(csv.read_text().splitlines()),13)

    def test_stale_correction_rejected(self):
        csv = self.a / "real_shop_sales_data.csv"
        original = b"date,store_nbr,family,sales,onpromotion\n2026-01-01,1,DAIRY,7,0\n"
        csv.write_bytes(original)
        before = data_fingerprint(original)
        csv.write_bytes(original.replace(b",7,0",b",8,0"))
        with self.assertRaisesRegex(ValueError,"Sales data changed"):
            correct_sales_record(csv,before,"2026-01-01",1,"DAIRY",9,0,lambda value: (None,[],None))
        self.assertIn(b",8,0",csv.read_bytes())

    def test_translation_placeholders(self):
        from string import Formatter
        def fields(text):
            return sorted(f for _,f,_,_ in Formatter().parse(text) if f is not None)
        for key, values in OVERRIDES.items():
            self.assertEqual(len(values),3,key)
            for value in values:
                self.assertEqual(fields(key),fields(value),key)

if __name__ == "__main__":
    unittest.main()
