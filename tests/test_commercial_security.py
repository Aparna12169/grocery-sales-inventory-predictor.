"""Synthetic checks only: no real customer data, Google sessions or cloud requests."""
import ast
import io
from pathlib import Path
import tempfile
import time
import unittest
import zipfile
import pandas as pd
import numpy as np
from business_account_access import account_storage_root, verified_account_key
from business_shop_profiles import create_shop_profile, shop_storage_root
from business_shop_backup import create_shop_backup
from business_validation import (
    validate_upload_structure, validate_sales_values, validate_promotions,
    validate_duplicates, validate_store_and_family,
)
SOURCE = Path(__file__).resolve().parents[1] / "business_upload_app.py"
APP = ast.parse(SOURCE.read_text())
def function(name):
    node = next(n for n in APP.body if isinstance(n, ast.FunctionDef) and n.name == name)
    env = dict(pd=pd, np=np, io=io, validate_upload_structure=validate_upload_structure,
               validate_sales_values=validate_sales_values, validate_promotions=validate_promotions,
               validate_duplicates=validate_duplicates, validate_store_and_family=validate_store_and_family)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), env)
    return env[name]

class CommercialSecurityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.claims = {"iss": "https://accounts.google.com", "sub": "synthetic-A", "exp": time.time()+600}
        self.a = account_storage_root(self.root, self.claims)
        self.b = account_storage_root(self.root, {**self.claims, "sub": "synthetic-B"})

    def test_distinct_accounts_and_stable_identity(self):
        self.assertNotEqual(self.a, self.b)
        self.assertEqual(self.a, account_storage_root(self.root, {**self.claims, "iss":"accounts.google.com"}))

    def test_invalid_or_expired_identity_fails_closed(self):
        for change in [{"iss":"https://evil.invalid"}, {"sub":""}, {"sub": "../\n"}, {"exp":0}, {"exp":float("inf")}]:
            with self.subTest(change=change), self.assertRaises(PermissionError):
                verified_account_key({**self.claims, **change})

    def test_cross_account_profile_and_traversal_rejected(self):
        profile = create_shop_profile(self.a, "A private test shop")
        dest = shop_storage_root(self.a, profile)
        self.assertTrue(dest.is_relative_to(self.a))
        for invalid in (profile, "../" + self.a.name, "/etc"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                shop_storage_root(self.b, invalid)

    def test_symlink_account_alias_rejected(self):
        key = verified_account_key({**self.claims,"sub":"synthetic-C"})
        (self.root / "accounts" / key).symlink_to(self.a, target_is_directory=True)
        with self.assertRaises(PermissionError):
            account_storage_root(self.root, {**self.claims,"sub":"synthetic-C"})

    def test_export_only_selected_account(self):
        (self.a / "real_shop_sales_data.csv").write_bytes(b"synthetic-A")
        (self.b / "real_shop_sales_data.csv").write_bytes(b"synthetic-B")
        export, _ = create_shop_backup(self.a)
        with zipfile.ZipFile(io.BytesIO(export)) as z:
            self.assertEqual(z.read("real_shop_sales_data.csv"), b"synthetic-A")
            self.assertNotIn(b"synthetic-B", b"".join(z.read(n) for n in z.namelist()))
            self.assertNotIn("shop_profiles.sqlite3", z.namelist())

    def test_export_symlink_rejected(self):
        (self.b / "real_shop_sales_data.csv").write_bytes(b"synthetic-B")
        (self.a / "real_shop_sales_data.csv").symlink_to(self.b / "real_shop_sales_data.csv")
        with self.assertRaises(ValueError):
            create_shop_backup(self.a)

    def test_csv_formula_neutralized_only_in_text(self):
        safe = function("safe_csv_download")
        frame = pd.DataFrame({"family":["=1+1", " +1", "@SUM(1)", "DAIRY", "\t=1"], "sales":[1,2,3,-4,5]})
        out = pd.read_csv(io.BytesIO(safe(frame)))
        self.assertEqual(out.family.tolist(), ["'=1+1", "' +1", "'@SUM(1)", "DAIRY", "'\t=1"])
        self.assertEqual(out.sales.tolist(), [1,2,3,-4,5])

    def test_invalid_uploads_rejected(self):
        read = function("read_and_validate_csv")
        valid = b"date,store_nbr,family,sales,onpromotion\n2026-01-01,1,DAIRY,2,0\n"
        self.assertIsNone(read(valid)[2])
        for invalid in (b"garbage", valid.replace(b",2,0", b",-2,0"), valid.replace(b",2,0", b",inf,0"), valid + valid.splitlines()[1] + b"\n"):
            with self.subTest(invalid=invalid):
                self.assertIsNotNone(read(invalid)[2])

    def test_no_server_wide_csv_cache_and_logout_clears_state(self):
        node = next(n for n in APP.body if isinstance(n, ast.FunctionDef) and n.name == "read_and_validate_csv")
        self.assertEqual(node.decorator_list, [])
        self.assertIn('st.session_state.clear()\n            st.logout()', SOURCE.read_text())

    def test_all_four_languages_and_public_help(self):
        node = next(n for n in APP.body if isinstance(n, ast.Assign) and any(isinstance(t,ast.Name) and t.id=="CUSTOMER_HELP" for t in n.targets))
        data = ast.literal_eval(node.value)
        self.assertEqual(set(data), {"English","മലയാളം","தமிழ்","हिन्दी"})
        self.assertTrue(all(len(v)==7 for v in data.values()))
        self.assertLess(SOURCE.read_text().index("render_customer_help(app_language)"), SOURCE.read_text().index("st.stop()"))

if __name__ == "__main__":
    unittest.main()
