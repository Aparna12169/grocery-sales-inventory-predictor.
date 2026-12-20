"""Local application tests against synthetic data, never a live shop."""
import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from streamlit.testing.v1 import AppTest
import business_inventory as inv

APP = Path(__file__).resolve().parents[1] / "business_upload_app.py"

class UIRegression(unittest.TestCase):
    def setUp(self):
        self.at = AppTest.from_file(str(APP), default_timeout=90).run()
        self.assert_clean()

    def assert_clean(self):
        self.assertEqual([e.message for e in self.at.exception], [])

    def button(self, label):
        return next(b for b in self.at.button if b.label == label)

    def radio(self, key, value):
        self.at.radio(key=key + "__locale_" + self.at.session_state["app_language"]).set_value(value).run()
        self.assert_clean()

    def select(self, key, value):
        self.at.selectbox(key=key + "__locale_" + self.at.session_state["app_language"]).set_value(value).run()
        self.assert_clean()

    def demo(self):
        self.assertNotIn("public_demo_workspace", self.at.session_state)
        self.at.button(key="welcome_demo").click().run()
        self.assert_clean()
        self.root = Path(self.at.session_state["public_demo_workspace"])
        self.addCleanup(shutil.rmtree, self.root, True)
        self.db = inv.inventory_database_path(self.root, "Demo Mode")
        self.assertEqual(len(inv.list_products(self.db)), 2)

    def test_welcome_and_guest_gate(self):
        self.assertNotIn("public_demo_workspace", self.at.session_state)
        self.button("Open my shop").click().run()
        self.assert_clean()
        self.assertIn("Real Shop Mode requires sign-in.", [x.value for x in self.at.info])
        self.assertNotIn("public_demo_workspace", self.at.session_state)

    def test_language_and_forecasts(self):
        self.demo()
        self.radio("application_section", "Sales forecasting")
        self.select("quick_forecast_horizon", 14)
        self.select("quick_forecast_store", 2)
        self.assertFalse(any(m.label == "Estimated additional stock needed (units)" for m in self.at.metric))
        for lang in ["മലയാളം", "தமிழ்", "हिन्दी", "English"]:
            self.at.selectbox(key="app_language").set_value(lang).run()
            self.assert_clean()
            self.assertEqual(self.at.session_state["application_section"], "Sales forecasting")
            self.assertEqual(self.at.selectbox(key="quick_forecast_horizon__locale_"+lang).value, 14)
            self.assertEqual(self.at.selectbox(key="quick_forecast_store__locale_"+lang).value, 2)
            self.assertEqual(self.at.radio(key="forecast_view_mode_Demo Mode__locale_"+lang).value, "Quick forecast (limited history)")
        self.at.number_input(key="quick_stock_BEVERAGES_2").set_value(0).run()
        self.assert_clean()
        self.assertTrue(any(m.label == "Estimated additional stock needed (units)" for m in self.at.metric))
        self.button("Prepare sales forecast").click().run(timeout=90)
        self.assert_clean()
        self.assertIn("BEVERAGES", self.at.session_state["trained_packages"])
        self.radio("forecast_view_mode_Demo Mode", "One category (main selection)")
        self.select("individual_forecast_horizon", 7)
        self.assertFalse(any(m.label == "Estimated additional stock needed (units)" for m in self.at.metric))
        self.radio("interface_view", "Advanced View")
        self.assertTrue(any(b.key == "batch_train_button" for b in self.at.button))
        self.radio("forecast_view_mode_Demo Mode", "All trained categories")
        self.select("combined_forecast_horizon", 30)
        self.assert_clean()

    def test_inventory_workflow(self):
        self.demo()
        self.radio("application_section", "Product inventory")
        k="inventory_Demo Mode"
        self.radio(k+"_action", "Register product")
        self.button("Save product").click().run()
        self.assert_clean()
        self.assertTrue(any("Please enter: Product SKU" in x.value for x in self.at.error))
        for label,value in [("Product SKU","UIQA001"),("Product name","Test sugar"),("Product category","GRAINS"),("Stock unit","kg")]:
            next(x for x in self.at.text_input if x.label==label).set_value(value)
        next(x for x in self.at.number_input if x.label=="Reorder threshold").set_value(10.0)
        self.button("Save product").click().run()
        self.assert_clean()
        self.assertEqual(len(inv.list_products(self.db)),3)
        self.radio(k+"_action","Receive stock")
        self.select(k+"_product",(1,"UIQA001"))
        self.assertFalse(any(x.label=="Expiry date" for x in self.at.date_input))
        self.at.checkbox(key=k+"_has_expiry").check().run()
        self.assert_clean()
        self.assertTrue(any(x.label=="Expiry date" for x in self.at.date_input))
        self.at.checkbox(key=k+"_has_expiry").uncheck().run()
        next(x for x in self.at.number_input if x.label=="Quantity").set_value(12.5)
        self.button("Save stock movement").click().run()
        self.assert_clean()
        self.radio(k+"_action","Record stock sale")
        self.select(k+"_product",(1,"UIQA001"))
        next(x for x in self.at.number_input if x.label=="Quantity").set_value(15.0)
        self.button("Save stock movement").click().run()
        self.assert_clean()
        self.assertTrue(any("Insufficient available stock" in x.value for x in self.at.error))
        next(x for x in self.at.number_input if x.label=="Quantity").set_value(3.5)
        self.button("Save stock movement").click().run()
        self.assert_clean()
        self.radio(k+"_action","Dispose stock")
        batch=inv.list_inventory_batches(self.db).query("sku == 'UIQA001'").iloc[0].batch_id
        self.select(k+"_disposal_batch",batch)
        next(x for x in self.at.number_input if x.label=="Disposal quantity").set_value(1.0)
        next(x for x in self.at.text_input if x.label=="Disposal reason").set_value("Test removal")
        self.button("Save disposal").click().run()
        self.assertTrue(any("Confirm the stock removal first." in x.value for x in self.at.warning))
        next(x for x in self.at.checkbox if x.label=="Confirm stock removal").check()
        self.button("Save disposal").click().run()
        self.assert_clean()
        row=inv.inventory_summary(self.db).query("sku == 'UIQA001'").iloc[0]
        self.assertEqual(row.physical_stock,8)
        self.assertTrue(row.low_stock)
        self.radio(k+"_action","Product forecasts")
        self.select(k+"_sku_forecast_product",(1,"DEMO002"))
        self.select(k+"_sku_horizon",30)
        for lang in ["தமிழ்","हिन्दी","മലയാളം","English"]:
            self.at.selectbox(key="app_language").set_value(lang).run()
            self.assert_clean()
            self.assertEqual(self.at.selectbox(key=k+"_sku_forecast_product__locale_"+lang).value,(1,"DEMO002"))
            self.assertEqual(self.at.selectbox(key=k+"_sku_horizon__locale_"+lang).value,30)
        self.select(k+"_sku_forecast_product",(1,"UIQA001"))
        self.assertTrue(any("seven consecutive" in x.value for x in self.at.info))

if __name__ == "__main__":
    unittest.main()
