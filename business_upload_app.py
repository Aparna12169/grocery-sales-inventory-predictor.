"""Grocery Sales Predictor — experimental multi-category Streamlit application.

Requires business_validation.py and business_training.py from the user's Colab
Grocery_Sales_Project directory. Only load trusted, validated CSV files.
"""
import hashlib
import io
import math

import numpy as np
import pandas as pd
import streamlit as st

from business_validation import (
    validate_upload_structure,
    validate_sales_values,
    validate_promotions,
    validate_duplicates,
    validate_store_and_family,
    find_missing_sales_dates,
    check_forecast_history,
)
from business_training import (
    check_business_training_history,
    align_business_daily_calendar,
    prepare_business_training_data,
    create_business_model_inputs,
    split_business_data_by_date,
    train_business_random_forest,
    evaluate_business_model,
    evaluate_business_model_by_store,
)

st.set_page_config(page_title="Grocery Sales Predictor", page_icon="🛒", layout="wide")


# Do not retain parsed customer CSV data in a server-wide cache.
def read_and_validate_csv(content: bytes):
    """Return (validated DataFrame, validation messages, error)."""
    try:
        raw = pd.read_csv(io.BytesIO(content))
    except Exception as error:
        return None, [], f"Unable to read CSV: {error}"

    checks = [
        (validate_upload_structure, "Structure Valid:"),
        (validate_sales_values, "Dates and Sales Values Valid!"),
        (validate_promotions, "Promotion Values Valid!"),
        (validate_duplicates, "No Duplicate Daily Records!"),
        (validate_store_and_family, "Store IDs and Categories Valid!"),
    ]
    messages = []
    for check, expected in checks:
        try:
            answer = str(check(raw.copy()))
        except Exception as error:
            return None, messages, f"{check.__name__}: {error}"
        passed = answer.startswith(expected) if check == validate_upload_structure else answer == expected
        if not passed:
            return None, messages, answer
        messages.append(answer)

    try:
        df = raw.copy()
        df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="raise").dt.normalize()
        df["store_nbr"] = pd.to_numeric(df["store_nbr"], errors="raise").astype(int)
        df["family"] = df["family"].astype(str).str.strip().str.upper()
        df["sales"] = pd.to_numeric(df["sales"], errors="raise")
        df["onpromotion"] = pd.to_numeric(df["onpromotion"], errors="raise")
        if not np.isfinite(df[["sales", "onpromotion"]].to_numpy(dtype=float)).all():
            raise ValueError("Sales and promotions must be finite numbers.")
        if df.duplicated(["date", "store_nbr", "family"]).any():
            raise ValueError("Duplicate store/category/date records after normalisation.")
    except Exception as error:
        return None, messages, f"Invalid or inconsistent CSV values: {error}"
    return df, messages, None



def forecast_following_day(
    model_package,
    family_data,
    planned_promotions,
    horizon=1
):
    if horizon not in [1, 7, 14, 30]:
        raise ValueError("Choose 1, 7, 14 or 30 days.")

    aligned = align_business_daily_calendar(family_data)

    forecasts = []
    skipped = []

    for store, group in aligned.groupby("store_nbr"):

        group = group.sort_values("date")
        recent = group.tail(14)

        if len(recent) != 14 or recent["sales"].isna().any():

            skipped.append(
                f"Store {store}: requires 14 consecutive sales days"
            )
            continue

        last_date = pd.to_datetime(recent["date"].iloc[-1])

        sales = recent["sales"].to_numpy(dtype=float).tolist()

        if not np.isfinite(sales).all():
            skipped.append(f"Store {store}: invalid sales history")
            continue

        store_forecasts = []

        for day in range(1, horizon + 1):

            forecast_date = last_date + pd.Timedelta(days=day)

            row = {
                "sales_lag_1": float(sales[-1]),
                "sales_lag_7": float(sales[-7]),
                "sales_rolling_7": float(np.mean(sales[-7:])),
                "day_of_week": int(forecast_date.dayofweek),
                "month": int(forecast_date.month),
                "onpromotion": int(planned_promotions),
                "sales_lag_14": float(sales[-14])
            }

            for train_store in model_package["store_numbers"]:
                row[f"store_{train_store}"] = int(
                    int(store) == int(train_store)
                )

            features = pd.DataFrame([row])[model_package["features"]]

            predicted_change = float(
                model_package["model"].predict(features)[0]
            )

            if not np.isfinite(predicted_change):
                skipped.append(f"Store {store}: invalid prediction")
                break

            predicted_sales = max(
                0.0,
                row["sales_lag_7"] + predicted_change
            )

            store_forecasts.append({
                "store_nbr": int(store),
                "family": model_package["family"],
                "latest_recorded_date": last_date.date().isoformat(),
                "forecast_date": forecast_date.date().isoformat(),
                "weekly_baseline": round(row["sales_lag_7"], 2),
                "rf_predicted_sales": round(predicted_sales, 2),
                "planned_promotions": int(planned_promotions)
            })

            sales.append(predicted_sales)

        if len(store_forecasts) == horizon:
            forecasts.extend(store_forecasts)

    return pd.DataFrame(forecasts), skipped



from grocery_ui_translations import TRANSLATIONS
from business_ui_locale import OVERRIDES, localize_validation_message
import business_ui as ui
ui.apply_theme()


app_language = st.selectbox(
    "Language / ഭാഷ / மொழி / भाषा",
    ["English", "മലയാളം", "தமிழ்", "हिन्दी"],
    key="app_language"
)

def t(text):
    index = {
        "മലയാളം": 0,
        "தமிழ்": 1,
        "हिन्दी": 2
    }.get(app_language)

    values = OVERRIDES.get(text, TRANSLATIONS.get(text, ()))

    if index is None or index >= len(values):
        return text

    return values[index]


def demo_label(value):
    return t(value) if shop_mode == "Demo Mode" and value in (
        "BEVERAGES", "DAIRY", "GRAINS", "Rice", "UHT milk 1 L", "packet", "kg"
    ) else value


def localized_table(value):

    if not isinstance(value, pd.DataFrame):
        return value

    result = value.copy()
    if shop_mode == "Demo Mode":
        for column in ("family", "Product category", "Product family"):
            if column in result.columns:
                result[column] = result[column].map(demo_label)
    if result.index.name:
        result.index.name = t(result.index.name)

    if "AI worked better?" in result.columns:
        result["AI worked better?"] = result["AI worked better?"].map(t)

    translated_columns = [t(name) for name in result.columns]

    if len(set(translated_columns)) == len(translated_columns):
        result.columns = translated_columns

    return result


# Public customer information is available before login in every supported language.
CUSTOMER_SUPPORT_EMAIL = "aparnaaks7@gmail.com"
CUSTOMER_HELP = {
    "English": (
        "Privacy, terms and support", "Privacy notice",
        "This service uses Google sign-in to identify your account. It stores the shop names, sales, promotions, inventory, expiry records, corrections, saved models and forecasts you enter or generate. These records are used to operate your shop workspace and recover it if data is lost. Google provides sign-in, Railway hosts the app and private storage, and Cloudflare R2 holds encrypted backups. Hosting and sign-in services may process connection and diagnostic information. Do not enter customer names, phone numbers, payment details or other unnecessary personal information. Demo data is temporary; never upload confidential records in demo mode. Saved shop records remain until removed; backup copies may remain until their configured expiry or removal.",
        "Terms of use",
        "Use only records you own or have permission to upload. Do not attempt to access another account, misuse the service, or share login credentials. Forecasts and stock suggestions are estimates, not guarantees; verify stock, expiry and purchase decisions yourself. Availability and recovery are not guaranteed. This service does not process subscription payments.",
        "Contact, privacy requests and data deletion",
        "Email support for a problem, a copy or correction of your records, or a request to delete a shop or your account data. Describe the request and use the email associated with your account when possible. We will verify account ownership before any disclosure or deletion. Requests are handled manually; sending an email does not automatically erase data. Do not include passwords, access keys, or customer records in your email.",
    ),
    "മലയാളം": (
        "സ്വകാര്യത, ഉപയോഗ നിബന്ധനകൾ, സഹായം", "സ്വകാര്യതാ അറിയിപ്പ്",
        "നിങ്ങളുടെ അക്കൗണ്ട് തിരിച്ചറിയാൻ Google സൈൻ ഇൻ ഉപയോഗിക്കുന്നു. നിങ്ങൾ നൽകുന്ന കടയുടെ പേര്, വിൽപ്പന, ഓഫറുകൾ, സ്റ്റോക്ക്, കാലാവധി, തിരുത്തലുകൾ, സേവ് ചെയ്ത മോഡലുകൾ, പ്രവചനങ്ങൾ എന്നിവ കടയുടെ പ്രവർത്തനത്തിനും ഡാറ്റ വീണ്ടെടുക്കുന്നതിനുമായി സൂക്ഷിക്കുന്നു. Google സൈൻ ഇൻ നൽകുന്നു; Railway ആപ്പും സ്വകാര്യ സ്റ്റോറേജും ഹോസ്റ്റ് ചെയ്യുന്നു; Cloudflare R2 എൻക്രിപ്റ്റ് ചെയ്ത ബാക്കപ്പുകൾ സൂക്ഷിക്കുന്നു. ഈ സേവനങ്ങൾ കണക്ഷൻ വിവരങ്ങളും സാങ്കേതിക വിവരങ്ങളും കൈകാര്യം ചെയ്തേക്കാം. ഉപഭോക്താവിന്റെ പേര്, ഫോൺ നമ്പർ, പേയ്‌മെന്റ് വിവരങ്ങൾ തുടങ്ങിയ ആവശ്യമില്ലാത്ത വ്യക്തിഗത വിവരങ്ങൾ നൽകരുത്. ഡെമോ താൽക്കാലികമാണ്; രഹസ്യ വിവരങ്ങൾ അപ്‌ലോഡ് ചെയ്യരുത്. കടയുടെ വിവരങ്ങൾ നീക്കം ചെയ്യുന്നതുവരെ സൂക്ഷിക്കും; ബാക്കപ്പുകൾ കാലാവധി കഴിയുന്നതുവരെയോ നീക്കം ചെയ്യുന്നതുവരെയോ നിലനിന്നേക്കാം.",
        "ഉപയോഗ നിബന്ധനകൾ",
        "നിങ്ങൾക്ക് അവകാശമോ അനുമതിയോ ഉള്ള വിവരങ്ങൾ മാത്രം ഉപയോഗിക്കുക. മറ്റൊരാളുടെ അക്കൗണ്ട് തുറക്കാനോ സേവനം ദുരുപയോഗം ചെയ്യാനോ ശ്രമിക്കരുത്; ലോഗിൻ വിവരങ്ങൾ പങ്കിടരുത്. വിൽപ്പന പ്രവചനങ്ങളും സ്റ്റോക്ക് നിർദേശങ്ങളും ഏകദേശ കണക്കുകളാണ്, ഉറപ്പല്ല. സ്റ്റോക്കും കാലാവധിയും വാങ്ങൽ തീരുമാനങ്ങളും സ്വയം പരിശോധിക്കുക. സേവന ലഭ്യതയ്ക്കോ ഡാറ്റ വീണ്ടെടുക്കലിനോ ഉറപ്പില്ല. സബ്‌സ്‌ക്രിപ്‌ഷൻ പേയ്‌മെന്റുകൾ ഈ സേവനം സ്വീകരിക്കുന്നില്ല.",
        "സഹായം, സ്വകാര്യതാ അഭ്യർത്ഥനകൾ, ഡാറ്റ നീക്കം ചെയ്യൽ",
        "പ്രശ്നങ്ങൾ, വിവരങ്ങളുടെ പകർപ്പ് അല്ലെങ്കിൽ തിരുത്തൽ, കടയുടെയോ അക്കൗണ്ടിന്റെയോ ഡാറ്റ നീക്കം ചെയ്യൽ എന്നിവയ്ക്ക് ഇമെയിൽ അയയ്ക്കുക. കഴിയുമെങ്കിൽ അക്കൗണ്ടുമായി ബന്ധമുള്ള ഇമെയിൽ ഉപയോഗിച്ച് ആവശ്യം വ്യക്തമാക്കുക. വിവരങ്ങൾ നൽകുന്നതിനോ നീക്കുന്നതിനോ മുമ്പ് അക്കൗണ്ടിന്റെ ഉടമസ്ഥത പരിശോധിക്കും. അഭ്യർത്ഥനകൾ നേരിട്ട് കൈകാര്യം ചെയ്യും; ഇമെയിൽ അയച്ചാൽ മാത്രം ഡാറ്റ സ്വയം നീക്കം ചെയ്യില്ല. പാസ്‌വേഡോ ആക്‌സസ് കീകളോ ഉപഭോക്തൃ രേഖകളോ അയയ്ക്കരുത്.",
    ),
    "தமிழ்": (
        "தனியுரிமை, பயன்பாட்டு விதிகள் மற்றும் உதவி", "தனியுரிமை அறிவிப்பு",
        "உங்கள் கணக்கை அடையாளம் காண Google உள்நுழைவு பயன்படுத்தப்படுகிறது. நீங்கள் சேர்க்கும் கடைப் பெயர், விற்பனை, சலுகை, இருப்பு, காலாவதி, திருத்தங்கள், சேமித்த மாதிரிகள் மற்றும் கணிப்புகள் கடை சேவைக்காகவும் தரவு மீட்புக்காகவும் சேமிக்கப்படுகின்றன. Google உள்நுழைவை வழங்குகிறது; Railway செயலியையும் தனிப்பட்ட சேமிப்பையும் இயக்குகிறது; Cloudflare R2 குறியாக்கப்பட்ட காப்புப்பிரதிகளை வைத்துள்ளது. இச்சேவைகள் இணைப்பு மற்றும் தொழில்நுட்பத் தகவல்களைக் கையாளலாம். வாடிக்கையாளர் பெயர், தொலைபேசி எண், பணப்பரிவர்த்தனை விவரங்கள் போன்ற தேவையற்ற தனிப்பட்ட தகவல்களை உள்ளிட வேண்டாம். மாதிரி பயன்பாடு தற்காலிகமானது; ரகசியத் தரவைப் பதிவேற்ற வேண்டாம். கடைத் தரவு நீக்கப்படும் வரை இருக்கும்; காப்புப்பிரதிகள் காலாவதியாகும் அல்லது நீக்கப்படும் வரை இருக்கலாம்.",
        "பயன்பாட்டு விதிகள்",
        "உரிமை அல்லது அனுமதி உள்ள பதிவுகளை மட்டுமே பயன்படுத்துங்கள். மற்றவர் கணக்கை அணுகவோ சேவையைத் தவறாகப் பயன்படுத்தவோ முயலாதீர்கள்; உள்நுழைவு விவரங்களைப் பகிராதீர்கள். விற்பனைக் கணிப்புகளும் இருப்புப் பரிந்துரைகளும் மதிப்பீடுகள் மட்டுமே, உத்தரவாதம் அல்ல. இருப்பு, காலாவதி மற்றும் கொள்முதல் முடிவுகளை நீங்களே சரிபார்க்கவும். சேவை கிடைப்பதற்கோ தரவு மீட்புக்கோ உத்தரவாதம் இல்லை. சந்தா கட்டணங்களை இச்சேவை செயலாக்குவதில்லை.",
        "உதவி, தனியுரிமைக் கோரிக்கைகள் மற்றும் தரவு நீக்கம்",
        "சிக்கல், பதிவுகளின் நகல், திருத்தம் அல்லது கடை/கணக்குத் தரவு நீக்கம் ஆகியவற்றுக்கு மின்னஞ்சல் அனுப்புங்கள். இயன்றால் கணக்குடன் தொடர்புடைய மின்னஞ்சலைப் பயன்படுத்தி கோரிக்கையை விளக்குங்கள். தரவு வழங்குவதற்கோ நீக்குவதற்கோ முன் கணக்கு உரிமை சரிபார்க்கப்படும். கோரிக்கைகள் நேரடியாகக் கையாளப்படும்; மின்னஞ்சல் அனுப்புவது தானாகத் தரவை நீக்காது. கடவுச்சொல், அணுகல் விசை அல்லது வாடிக்கையாளர் பதிவுகளை அனுப்பாதீர்கள்.",
    ),
    "हिन्दी": (
        "गोपनीयता, उपयोग की शर्तें और सहायता", "गोपनीयता सूचना",
        "आपके खाते की पहचान के लिए Google साइन-इन का उपयोग होता है। दुकान का नाम, बिक्री, प्रचार, स्टॉक, समाप्ति की तारीखें, संशोधन, सहेजे गए मॉडल और अनुमान दुकान की सेवा और डेटा पुनर्प्राप्ति के लिए रखे जाते हैं। Google साइन-इन उपलब्ध कराता है, Railway ऐप व निजी स्टोरेज चलाता है और Cloudflare R2 एन्क्रिप्ट किए गए बैकअप रखता है। ये सेवाएँ कनेक्शन और तकनीकी जानकारी संसाधित कर सकती हैं। ग्राहक के नाम, फ़ोन नंबर, भुगतान विवरण या अन्य अनावश्यक व्यक्तिगत जानकारी दर्ज न करें। डेमो अस्थायी है; उसमें गोपनीय डेटा अपलोड न करें। दुकान के रिकॉर्ड हटाए जाने तक रखे जाते हैं; बैकअप अपनी निर्धारित समाप्ति या हटाए जाने तक रह सकते हैं।",
        "उपयोग की शर्तें",
        "केवल वही रिकॉर्ड उपयोग करें जिन्हें रखने या अपलोड करने की अनुमति है। दूसरे खाते तक पहुँचने या सेवा का दुरुपयोग करने का प्रयास न करें; लॉगिन जानकारी साझा न करें। बिक्री अनुमान और स्टॉक सुझाव केवल अनुमान हैं, गारंटी नहीं। स्टॉक, समाप्ति और खरीद निर्णय स्वयं जाँचें। सेवा की उपलब्धता या डेटा वापस मिलने की गारंटी नहीं है। यह सेवा सदस्यता भुगतान नहीं लेती है।",
        "सहायता, गोपनीयता अनुरोध और डेटा हटाना",
        "समस्या, रिकॉर्ड की प्रति या सुधार, दुकान अथवा खाते का डेटा हटाने के लिए ईमेल करें। संभव हो तो खाते से जुड़े ईमेल का उपयोग करें और अनुरोध समझाएँ। जानकारी देने या मिटाने से पहले खाते के स्वामित्व की पुष्टि की जाएगी। अनुरोध मैन्युअल तरीके से संभाले जाते हैं; ईमेल करने से डेटा अपने आप नहीं मिटता। पासवर्ड, एक्सेस कुंजी या ग्राहक रिकॉर्ड न भेजें।",
    ),
}


def render_customer_help(language):
    title, privacy_title, privacy, terms_title, terms, support_title, support = CUSTOMER_HELP.get(language, CUSTOMER_HELP["English"])
    with st.expander(title):
        st.markdown("**" + privacy_title + "**")
        st.write(privacy)
        st.markdown("**" + terms_title + "**")
        st.write(terms)
        st.markdown("**" + support_title + "**")
        st.write(support)
        st.markdown(f"[{CUSTOMER_SUPPORT_EMAIL}](mailto:{CUSTOMER_SUPPORT_EMAIL})")


def safe_csv_download(frame, **kwargs):
    """Neutralize spreadsheet formula injection in exported text fields only."""
    output = frame.copy()
    for column in output.select_dtypes(include=["object", "string", "category"]).columns:
        def neutralize(value):
            if isinstance(value, str) and (value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@"))):
                return "'" + value
            return value
        output[column] = output[column].astype(object).map(neutralize)
    return output.to_csv(index=False, **kwargs).encode("utf-8")


st.title(t("🛒 Grocery Sales & Stock Predictor"))
render_customer_help(app_language)
# Welcome page: a guest must explicitly choose sample or real data.
from pathlib import Path as _SavedDataPath
import os

trusted_local = os.environ.get("GROCERY_TRUSTED_LOCAL") == "1"
logged_in = not trusted_local and st.user.to_dict().get("is_logged_in", False)
if "shop_mode" not in st.session_state:
    st.session_state["shop_mode"] = "Real Shop Mode" if logged_in else None

if st.session_state["shop_mode"] is None:
    st.caption(t("Sales forecasting and inventory management"))
    st.header(t("Welcome!"))
    st.write(t("Choose how you would like to use the application."))
    real, demo = st.columns(2)
    with real:
        with st.container(border=True):
            st.subheader(t("Manage my shop"))
            st.write(t("Private sales records, stock management and forecasts."))
            st.button(t("Open my shop"), type="primary", width="stretch",
                      on_click=ui.set_choice, args=("shop_mode", "Real Shop Mode"))
    with demo:
        with st.container(border=True):
            st.subheader(t("Try demo"))
            st.write(t("Explore the application with sample sales and inventory."))
            st.button(t("Try demo"), width="stretch", key="welcome_demo",
                      on_click=ui.set_choice, args=("shop_mode", "Demo Mode"))
    st.stop()

shop_mode = st.session_state["shop_mode"]
with st.sidebar:
    st.subheader(t("Settings"))
    st.write(t(shop_mode))
    st.button(t("Change mode"), width="stretch",
              on_click=ui.set_choice, args=("shop_mode", None))
    interface_view = ui.radio(
        t("Choose interface view"), ["Shop View", "Advanced View"],
        format_func=t, key="interface_view"
    )
advanced_view = interface_view == "Advanced View"
if advanced_view:
    st.caption(t("Sales forecasting, model evaluation and simple stock planning — experimental prototype"))

# AUTO_SAVED_CSV_START
# SHOP_PROFILE_START

from business_shop_profiles import (
    create_shop_profile,
    list_shop_profiles,
    shop_storage_root
)

# ACCOUNT_ACCESS_START

import os

from business_account_access import (
    account_storage_root,
    create_demo_workspace
)

_app_root = _SavedDataPath(__file__).resolve().parent

_project_dir = _app_root

_profile_registry_root = _app_root

trusted_local = (
    os.environ.get("GROCERY_TRUSTED_LOCAL") == "1"
)

if not trusted_local:

    if shop_mode == "Demo Mode":

        workspace = st.session_state.get(
            "public_demo_workspace"
        )

        if (
            not workspace
            or not _SavedDataPath(workspace).is_dir()
        ):

            workspace = str(
                create_demo_workspace(_app_root)
            )

            st.session_state[
                "public_demo_workspace"
            ] = workspace

        _project_dir = _SavedDataPath(workspace)

        st.caption(
            t("Public demo uses temporary storage. Do not upload confidential data.")
        )

    else:

        if not st.user.to_dict().get("is_logged_in", False):

            st.info(
                t("Real Shop Mode requires sign-in.")
            )
            st.caption(t("Use the same Google account each time to find your saved shop records."))
            st.link_button(t("Recover Google account"), "https://accounts.google.com/signin/recovery")

            if st.button(t("Sign in with Google")):

                try:

                    st.login("google")

                except Exception:

                    st.error(
                        t("Sign-in is not configured. Contact the application administrator.")
                    )

            st.stop()

        if st.sidebar.button(t("Sign out"), width="stretch"):

            st.session_state.clear()
            st.logout()

            st.stop()

        claims = {
            "iss": st.user.get("iss"),
            "sub": st.user.get("sub"),
            "exp": st.user.get("exp")
        }

        private_root = os.environ.get(
            "GROCERY_PRIVATE_DATA_ROOT", ""
        ).strip()

        if (
            not private_root
            or not _SavedDataPath(private_root).is_absolute()
        ):

            st.error(
                t("Private shop storage is not configured.")
            )

            st.stop()

        try:

            _profile_registry_root = account_storage_root(
                private_root,
                claims
            )

            _project_dir = _profile_registry_root

        except PermissionError as error:

            st.error(t(str(error)))
            if st.button(t("Sign in again"), key="reauthenticate"):
                st.session_state.clear()
                st.logout()
            st.stop()

        except Exception:

            st.error(
                t("Unable to open private shop storage.")
            )

            st.stop()

# ACCOUNT_ACCESS_END

active_shop_profile_id = "demo"

if shop_mode == "Real Shop Mode":

    with st.sidebar.expander(t("Manage shop profiles")):

        with st.form(
            "create_shop_profile_form",
            clear_on_submit=True
        ):

            new_name = st.text_input(
                t("New shop name"),
                max_chars=80,
                key="new_shop_name"
            )

            create_shop = st.form_submit_button(
                t("Create shop")
            )

        if create_shop:

            try:

                created_id = create_shop_profile(
                    _profile_registry_root, new_name
                )

                st.session_state["shop_profile_id"] = created_id

                st.success(t("Shop profile created successfully."))

            except ValueError as error:

                st.error(t(str(error)))

    shop_report = list_shop_profiles(_profile_registry_root)

    shop_names = dict(zip(
        shop_report["profile_id"],
        shop_report["shop_name"]
    ))

    if st.session_state.get("shop_profile_id") not in shop_names:

        previous = st.session_state.get(
            "last_real_shop_profile", "default"
        )

        st.session_state["shop_profile_id"] = (
            previous if previous in shop_names else "default"
        )

    active_shop_profile_id = ui.selectbox(
        t("Choose shop"),
        list(shop_names),
        format_func=lambda profile_id: (
            t("My shop")
            if profile_id == "default"
            else shop_names[profile_id]
        ),
        key="shop_profile_id"
    )

    st.session_state["last_real_shop_profile"] = (
        active_shop_profile_id
    )

    _project_dir = shop_storage_root(
        _profile_registry_root,
        active_shop_profile_id
    )

shop_scope = (
    shop_mode,
    active_shop_profile_id,
    str(_project_dir)
)

if st.session_state.get("active_shop_scope") != shop_scope:

    reset_keys = {
        "trained_packages",
        "trained_package",
        "trained_file_hash",
        "active_file_hash",
        "active_model_context",
        "horizon_backtest_results",
        "persisted_model_signature",
        "model_freshness",
        "model_storage_status",
        "main_family_selection",
        "trend_store",
        "run_horizon_backtest",
        "sales_tab"
    }

    reset_prefixes = (
        "correction_",
        "corrected_",
        "confirm_correction_",
        "confirm_upload_replacement_",
        "single_store_selection_dataset_",
        "batch_",
        "stores_",
        "evaluation_store_",
        "select_all_stores_",
        "clear_stores_",
        "use_viewed_",
        "forecast_",
        "quick_",
        "combined_",
        "individual_",
        "stock_",
        "download_",
        "upload_",
        "save_",
        "inventory_"
    )

    for key in list(st.session_state.keys()):

        if str(key).split("__locale_")[0] in reset_keys or str(key).startswith(reset_prefixes):

            st.session_state.pop(key, None)

    st.session_state["active_shop_scope"] = shop_scope

# SHOP_PROFILE_END

if shop_mode == "Demo Mode":
    _saved_csv = _project_dir / "saved_sales_data.csv"
    st.caption(t("Explore the application using sample sales data."))
else:
    _saved_csv = _project_dir / "real_shop_sales_data.csv"
    st.caption(t("Manage your own shop's sales data separately."))

# A shop owner may download their own selected shop records, never another account.
if shop_mode == "Real Shop Mode" and not trusted_local:
    from business_shop_backup import create_shop_backup

    with st.sidebar.expander(t("Shop records backup")):
        st.caption(t("Download a copy of this shop's saved sales, inventory and sales corrections. Keep it somewhere safe."))
        st.caption(t("This export is not an automatic server backup. Contact support to restore records."))
        if st.button(t("Prepare backup"), key="prepare_shop_backup"):
            st.session_state.pop("download_shop_backup", None)
            try:
                st.session_state["download_shop_backup"] = create_shop_backup(_project_dir)
            except ValueError as error:
                if str(error) == "Shop backup exceeds the 32 MB export limit.":
                    st.error(t(str(error)))
                else:
                    st.error(t("Unable to prepare a shop backup. Please try again."))
            except Exception:
                st.error(t("Unable to prepare a shop backup. Please try again."))
        if "download_shop_backup" in st.session_state:
            backup_bytes, backup_time = st.session_state["download_shop_backup"]
            st.caption(t("Backup prepared at {0} (UTC). Prepare a new backup to include later changes.").format(backup_time[:19].replace("T", " ")))
            st.download_button(
                t("Download shop backup (ZIP)"), data=backup_bytes,
                file_name="shop_backup_" + backup_time[:10] + ".zip",
                mime="application/zip", key="download_shop_backup_button", on_click="ignore"
            )

from business_sales_corrections import sales_write_lock, save_sales_bytes

# INVENTORY_NAVIGATION_START

application_section = ui.radio(
    t("Choose application section"),
    ["Overview", "Sales forecasting", "Product inventory"],
    horizontal=True, format_func=t, key="application_section"
)

if application_section == "Overview":
    import business_inventory as inv
    from datetime import date
    db = inv.inventory_database_path(_project_dir, shop_mode)
    inv.initialize_inventory(db)
    report = inv.inventory_summary(db, 7)
    sales = None
    if _saved_csv.is_file():
        sales, _, _ = read_and_validate_csv(_saved_csv.read_bytes())
    st.header(t("Shop overview"))
    cards = st.columns(4)
    cards[0].metric(t("Registered products"), len(report))
    cards[1].metric(t("Low-stock products"), int(report["low_stock"].sum()) if not report.empty else 0)
    cards[2].metric(t("Products approaching expiry"), int((report["expiring_soon_stock"] > 0).sum()) if not report.empty else 0)
    cards[3].metric(t("Uploaded records"), len(sales) if sales is not None else 0)
    st.subheader(t("Quick actions"))
    prefix = "inventory_" + shop_mode
    if active_shop_profile_id not in ("default", "demo"):
        prefix += "_" + active_shop_profile_id
    def go_inventory(action):
        ui.set_choice("application_section", "Product inventory")
        ui.set_choice(prefix + "_action", action)
    def go_sales(tab):
        ui.set_choice("application_section", "Sales forecasting")
        ui.set_choice("sales_tab", tab)
    a, b, c, d = st.columns(4)
    a.button(t("Enter daily sales") if shop_mode == "Real Shop Mode" else t("Sales overview"),
             width="stretch", on_click=go_sales, args=(0,))
    b.button(t("Register product"), width="stretch", on_click=go_inventory, args=("Register product",))
    c.button(t("Receive stock"), width="stretch", on_click=go_inventory, args=("Receive stock",))
    d.button(t("Sales forecasts"), width="stretch", type="primary", on_click=go_sales, args=(3,))
    if report.empty and sales is None:
        st.info(t("Register your first product or add historical sales data to begin."))
    else:
        if not report.empty and report["low_stock"].any():
            st.warning(t("Some products have reached their reorder threshold."))
        if sales is not None:
            st.caption(t("Last recorded date") + ": " + sales["date"].max().date().isoformat())
    st.stop()

if application_section == "Product inventory":

    from business_inventory_ui import render_inventory

    try:

        render_inventory(
            _project_dir,
            shop_mode,
            t,
            advanced_view,
            profile_id=active_shop_profile_id
        )

    except Exception as error:

        st.error(
            t("Inventory operation failed: {0}").format(
                t(str(error))
            )
        )

    st.stop()

# INVENTORY_NAVIGATION_END

with st.expander(t("Add or update sales records"), expanded=not _saved_csv.is_file()):
    st.caption(t("Use Upload to select your CSV file. Keep the column headings unchanged."))
    uploaded = st.file_uploader(
        t("Upload or replace sales CSV"),
        type=["csv"],
        key=f"upload_{shop_mode}_{active_shop_profile_id}"
    )

    if uploaded is not None:
        _candidate = uploaded.getvalue()

        _, _, _upload_error = read_and_validate_csv(_candidate)

        if _upload_error:
            st.error(t('Invalid CSV: {0}').format(localize_validation_message(_upload_error, t)))
        else:
            st.success(t("Uploaded CSV is valid."))

            confirm_replacement = True
            expected_replacement_hash = None
            if shop_mode == "Real Shop Mode" and _saved_csv.is_file():
                expected_replacement_hash = hashlib.sha256(_saved_csv.read_bytes()).hexdigest()
                st.warning(t("Saving this CSV replaces this shop's existing sales records. Download a backup first if needed."))
                confirm_replacement = st.checkbox(
                    t("I confirm the existing sales records should be replaced."),
                    key=f"confirm_upload_replacement_{active_shop_profile_id}_{hashlib.sha256(_candidate).hexdigest()}_{expected_replacement_hash}"
                )
            if st.button(
                t("Save uploaded CSV"),
                key=f"save_{shop_mode}_{active_shop_profile_id}",
                disabled=not confirm_replacement
            ):
                try:
                    with sales_write_lock(_saved_csv):
                        if shop_mode == "Real Shop Mode":
                            current_hash = hashlib.sha256(_saved_csv.read_bytes()).hexdigest() if _saved_csv.is_file() else None
                            if current_hash != expected_replacement_hash:
                                raise ValueError("Sales data changed. Review the record again.")
                        save_sales_bytes(_saved_csv, _candidate)
                    st.success(t("Sales data saved successfully."))
                except (ValueError, OSError) as error:
                    st.error(t('Unable to save: {0}').format(localize_validation_message(error, t)))


    # MANUAL_SALES_ENTRY_START
    class _AlreadySaved(Exception):
        pass


    if shop_mode == "Real Shop Mode":

        st.subheader(t("Enter daily sales"))

        with st.form(f"manual_sales_form_{active_shop_profile_id}"):

            sale_date = st.date_input(t("Sales date"))

            store_id = st.number_input(
                t("Store number"),
                min_value=1,
                value=1,
                step=1
            )

            product_family = st.text_input(
                t("Product category"),
                placeholder=t("Example: DAIRY")
            )

            sales_qty = st.number_input(
                t("Sales quantity"),
                min_value=0.0, value=None,
                step=1.0
            )

            promotion_qty = st.number_input(
                t("Number of products on promotion"),
                min_value=0,
                step=1
            )

            submitted = st.form_submit_button(t("Save daily sales"))

        if submitted:

            try:
                category = product_family.strip().upper()
                if sales_qty is None:
                    raise ValueError(t("Enter the sales quantity, including zero if nothing was sold."))

                if not category:
                    raise ValueError(t("Enter a product category."))

                record_date = pd.Timestamp(sale_date)

                new_record = pd.DataFrame([{
                    "date": record_date,
                    "store_nbr": int(store_id),
                    "family": category,
                    "sales": float(sales_qty),
                    "onpromotion": int(promotion_qty)
                }])

                with sales_write_lock(_saved_csv):
                    if _saved_csv.is_file():

                        existing, _, error = read_and_validate_csv(
                            _saved_csv.read_bytes()
                        )

                        if error:
                            raise ValueError(error)

                        duplicate = (
                            (existing["date"] == record_date) &
                            (existing["store_nbr"] == int(store_id)) &
                            (existing["family"] == category)
                        ).any()

                        if duplicate:
                            matching = existing.loc[
                                (existing["date"] == record_date) &
                                (existing["store_nbr"] == int(store_id)) &
                                (existing["family"] == category)
                            ].iloc[0]

                            if (
                                matching["sales"] == float(sales_qty)
                                and matching["onpromotion"] == int(promotion_qty)
                            ):
                                raise _AlreadySaved(
                                    t("This sales record is already saved. No duplicate added.")
                                )

                            raise ValueError(
                                t("A record with different sales values already exists.")
                            )

                        combined = pd.concat(
                            [existing, new_record],
                            ignore_index=True
                        )

                    else:
                        combined = new_record

                    candidate = combined.to_csv(
                        index=False,
                        date_format="%Y-%m-%d"
                    ).encode("utf-8")

                    _, _, error = read_and_validate_csv(candidate)

                    if error:
                        raise ValueError(error)

                    save_sales_bytes(_saved_csv, candidate)

                st.success(t("Daily sales saved successfully!"))

            except _AlreadySaved as message:
                st.info(str(message))

            except (ValueError, OSError) as error:
                st.error(t('Unable to save: {0}').format(localize_validation_message(error, t)))

    # MANUAL_SALES_ENTRY_END

    # SALES_CORRECTION_UI_START

    if shop_mode == "Real Shop Mode" and _saved_csv.is_file():

        from business_sales_corrections import (
            correct_sales_record,
            data_fingerprint
        )

        with st.expander(t("Correct an existing sales record")):

            original_content = _saved_csv.read_bytes()

            correction_data, _, correction_error = read_and_validate_csv(
                original_content
            )

            if correction_error:

                st.error(
                    t("Unable to load sales for correction: {0}").format(
                        correction_error
                    )
                )

            else:

                correction_store = ui.selectbox(
                    t("Store number"),
                    sorted(correction_data["store_nbr"].unique().tolist()),
                    key="correction_store"
                )

                store_records = correction_data.loc[
                    correction_data["store_nbr"] == correction_store
                ]

                correction_family = ui.selectbox(
                    t("Product category"),
                    sorted(store_records["family"].unique().tolist()),
                    key=f"correction_family_{correction_store}"
                )

                category_records = store_records.loc[
                    store_records["family"] == correction_family
                ]

                available_dates = sorted(
                    category_records["date"].dt.strftime("%Y-%m-%d").unique(),
                    reverse=True
                )

                correction_date = ui.selectbox(
                    t("Sales date"),
                    available_dates,
                    key=f"correction_date_{correction_store}_{correction_family}"
                )

                record = category_records.loc[
                    category_records["date"] == pd.Timestamp(correction_date)
                ].iloc[0]

                expected_hash = data_fingerprint(original_content)

                record_key = hashlib.sha256(
                    f"{correction_store}|{correction_family}|{correction_date}|{expected_hash}".encode()
                ).hexdigest()[:16]

                st.caption(
                    t("Current sales: {0} units; current promotion count: {1}.").format(
                        record["sales"],
                        record["onpromotion"]
                    )
                )

                with st.form(f"correction_form_{active_shop_profile_id}_{record_key}"):

                    corrected_sales = st.number_input(
                        t("Corrected sales quantity"),
                        min_value=0.0,
                        value=float(record["sales"]),
                        step=1.0,
                        key=f"corrected_sales_{record_key}"
                    )

                    corrected_promotions = st.number_input(
                        t("Corrected promotion count"),
                        min_value=0,
                        value=int(record["onpromotion"]),
                        step=1,
                        key=f"corrected_promotions_{record_key}"
                    )

                    confirmation = st.checkbox(
                        t("I confirm that the existing record should be changed."),
                        key=f"confirm_correction_{record_key}"
                    )

                    correction_submitted = st.form_submit_button(
                        t("Save correction")
                    )

                if correction_submitted:

                    if not confirmation:

                        st.warning(
                            t("Confirm the correction before saving.")
                        )

                    else:

                        try:

                            correction_result = correct_sales_record(
                                _saved_csv,
                                expected_hash,
                                correction_date,
                                correction_store,
                                correction_family,
                                corrected_sales,
                                corrected_promotions,
                                read_and_validate_csv
                            )

                            if correction_result["status"] == "corrected":

                                st.success(
                                    t("Sales correction saved successfully.")
                                )

                            elif correction_result["status"] == "unchanged":

                                st.info(t("No values have changed."))

                            else:

                                st.warning(t(
                                    "Sales corrected, but the pending audit must be reviewed."
                                ))

                        except Exception as error:

                            st.error(
                                t("Unable to correct sales record: {0}").format(
                                    t(str(error))
                                )
                            )

                if advanced_view:

                    import json

                    audit_folder = _project_dir / "sales_correction_audit"

                    if audit_folder.exists():

                        audit_records = []

                        recent_audits = sorted(
                            audit_folder.glob("*.json"),
                            key=lambda item: item.stat().st_mtime,
                            reverse=True
                        )[:50]

                        for audit_file in recent_audits:

                            try:

                                audit_records.append(
                                    json.loads(
                                        audit_file.read_text(encoding="utf-8")
                                    )
                                )

                            except (OSError, ValueError):
                                continue

                        if audit_records:

                            st.subheader(t("Sales correction history"))

                            audit_table = pd.DataFrame(audit_records)

                            st.dataframe(
                                localized_table(
                                    audit_table[[
                                        "timestamp_utc",
                                        "date",
                                        "store_nbr",
                                        "family",
                                        "old_sales",
                                        "new_sales",
                                        "old_promotions",
                                        "new_promotions",
                                        "status"
                                    ]]
                                ),
                                width="stretch",
                                hide_index=True
                            )

# SALES_CORRECTION_UI_END


if _saved_csv.is_file():
    content = _saved_csv.read_bytes()
    st.caption(t("Using saved sales data from the selected storage."))
else:
    st.info(t("No sales data available in this mode yet."))
    st.stop()

# AUTO_SAVED_CSV_END

file_hash = hashlib.sha256(content).hexdigest()
data, validation_messages, validation_error = read_and_validate_csv(content)
if validation_error:
    st.error(t('CSV validation failed: {0}').format(localize_validation_message(validation_error, t)))
    st.stop()
st.success(t("CSV successfully passed all five validation checks."))


# MODEL_PERSISTENCE_START

from business_model_storage import (
    load_model_packages,
    save_model_packages
)

from business_model_lineage import (
    create_model_lineage,
    check_model_lineage
)

model_context = (shop_mode, active_shop_profile_id, str(_project_dir), file_hash)

def model_signature(packages):
    return tuple(sorted(
        (family, id(package["model"]))
        for family, package in packages.items()
    ))

if st.session_state.get("active_model_context") != model_context:

    st.session_state["active_model_context"] = model_context
    st.session_state["active_file_hash"] = file_hash

    for key in [
        "trained_packages",
        "trained_package",
        "trained_file_hash",
        "horizon_backtest_results",
        "persisted_model_signature",
        "model_freshness"
    ]:
        st.session_state.pop(key, None)

    for key in list(st.session_state.keys()):
        if key.startswith("single_store_selection_dataset_"):
            st.session_state.pop(key, None)

    restored, status = load_model_packages(
        _project_dir,
        shop_mode,
        file_hash,
        allow_dataset_change=True,
        code_root=_app_root
    )

    compatible_packages = {}
    freshness = {}
    migrated_legacy = False

    for family, package in restored.items():

        try:
            if not package.get("lineage") and status == "loaded":
                lineage = create_model_lineage(data, package)

                lineage["registered_at_utc"] = lineage["trained_at_utc"]
                lineage["trained_at_utc"] = None
                lineage["origin"] = "legacy_imported"

                package["lineage"] = lineage
                migrated_legacy = True

            result = check_model_lineage(data, package)

        except Exception:
            result = {
                "status": "invalidated",
                "new_days": None
            }

        freshness[family] = result

        if result["status"] in ["current", "append_only"]:
            compatible_packages[family] = package

    st.session_state["model_freshness"] = freshness

    if compatible_packages:

        st.session_state["trained_packages"] = compatible_packages
        st.session_state["trained_file_hash"] = file_hash

        if not migrated_legacy:
            st.session_state["persisted_model_signature"] = (
                model_signature(compatible_packages)
            )

        if status == "dataset_changed" or any(
            item["status"] != "current"
            for item in freshness.values()
        ):
            status = "reused"

    elif restored:
        status = "refresh_required"

    st.session_state["model_storage_status"] = status

storage_status = st.session_state.get("model_storage_status")

if storage_status == "loaded":
    st.success(t("Saved models loaded. No retraining needed for unchanged data."))

elif storage_status == "reused":
    st.success(t("Compatible saved models are ready to use."))

elif storage_status == "incompatible":
    st.info(t("Sales data or model software changed. Prepare forecasts again."))

elif storage_status in ["corrupt", "invalid"]:
    st.warning(t("Saved models could not be loaded. Prepare forecasts again."))

for family, result in st.session_state.get("model_freshness", {}).items():

    if result["status"] == "append_only":

        st.info(
            t("{0}: Existing model reused with {1} additional calendar days.").format(
                family, result["new_days"]
            )
        )

    elif result["status"] == "refresh_required":

        st.warning(
            t("{0}: Seven-day model refresh required. Prepare forecasts again.").format(
                family
            )
        )

    elif result["status"] in ["invalidated", "unknown"]:

        st.warning(
            t("{0}: Previous model is no longer compatible. Prepare forecasts again.").format(
                family
            )
        )

# MODEL_PERSISTENCE_END

families = sorted(data["family"].unique().tolist())
selected_family = ui.selectbox(t("Choose product family to view or train individually"), families, format_func=demo_label, key="main_family_selection")
family_data = data.loc[data["family"] == selected_family].copy()

readiness = check_business_training_history(family_data)
if readiness.empty:
    eligible_stores = []
else:
    eligible_stores = sorted(readiness.loc[readiness["ready_for_training"], "store_nbr"].astype(int).tolist())

st.caption(t('{0} product families available in uploaded data. Select one to train its own model.').format(f'{len(families)}'))

cols = st.columns(4)
cols[0].metric(t("Uploaded records"), f"{len(data):,}")
cols[1].metric(t("Product families"), len(families))
cols[2].metric(t("Stores in selection"), family_data["store_nbr"].nunique())
cols[3].metric(t("Training-eligible stores"), len(eligible_stores))

if advanced_view:
    tab_names = [
        "📊 Overview",
        "✅ Data quality",
        "🧠 Train & evaluate",
        "📦 Forecast & stock"
    ]
else:
    tab_names = [
        "📊 Sales overview",
        "✅ Check sales data",
        "🧠 Prepare forecasts",
        "📦 Forecast & stock"
    ]

tab_overview, tab_quality, tab_train, tab_forecast = ui.tabs([t(name) for name in tab_names], key="sales_tab")

with tab_overview:
    st.subheader(t('Sales dashboard — {0}').format(demo_label(selected_family)))
    store_options = sorted(family_data["store_nbr"].unique().astype(int).tolist())
    store_choice = ui.selectbox(t("View store (sales charts and validation results)"), store_options, key="trend_store")
    store_chart = family_data.loc[family_data["store_nbr"] == store_choice].sort_values("date")
    st.line_chart(store_chart.tail(90).set_index("date")["sales"].rename(t("Sales quantity")), x_label=t("Date"), y_label=t("Sales quantity"))
    st.caption(t("Most recent 90 recorded dates. Missing records are not assumed to be zero sales."))
    st.subheader(t('Sales summary — Store {0}').format(f'{store_choice}'))
    store_stats = family_data.groupby("store_nbr")["sales"].agg(
        recorded_days="count", average_daily_sales="mean", total_recorded_sales="sum"
    ).round(2)
    st.dataframe(localized_table(store_stats.loc[[store_choice]].reset_index()), width="stretch")
    st.download_button(
        t("Download selected-family CSV"),
        data=safe_csv_download(family_data),
        file_name=f"sales_{selected_family.lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )

with tab_quality:
    # SHOP_QUALITY_VIEW_START
    if advanced_view:
        st.subheader(t("CSV validation"))
        for message in validation_messages:
            st.write("✅", localize_validation_message(message, t))
        st.subheader(t("Missing calendar dates"))
        try:
            missing_report = find_missing_sales_dates(family_data)
            if missing_report:
                st.warning(t("Missing internal calendar dates detected; these are not treated as zero sales."))
                st.dataframe(localized_table(pd.DataFrame(missing_report)), width="stretch")
            else:
                st.success(t("No internal calendar gaps found for this category."))
        except Exception as error:
            st.error(t('Could not inspect missing dates: {0}').format(f'{error}'))
        st.subheader(t("Recent forecast history"))
        try:
            history_report = check_forecast_history(family_data)
            st.dataframe(localized_table(history_report), width="stretch")
        except Exception as error:
            st.error(t('History readiness check failed: {0}').format(f'{error}'))
        st.subheader(t("Training-history readiness"))
        st.dataframe(localized_table(readiness), width="stretch")
        st.caption(t("365 recorded days is only an initial threshold, not proof that forecasting will be accurate."))
        st.subheader(t("Data preview"))
        st.dataframe(localized_table(family_data.head(20)), width="stretch")

    else:
        st.subheader(t("Sales data check"))

        st.success(t("Your sales records passed all required checks."))

        try:
            missing_report = find_missing_sales_dates(family_data)

            if missing_report:
                st.warning(
                    t("Some sales dates are missing. "
                    "Missing records will not be counted as zero sales.")
                )
            else:
                st.success(t("No missing sales dates were found."))

        except Exception as error:
            st.error(t('Unable to check sales dates: {0}').format(f'{error}'))

        st.subheader(t("Can we prepare forecasts?"))

        st.metric(
            t("Stores with enough sales history"),
            len(eligible_stores)
        )

        if eligible_stores:
            st.success(t("Sales history is sufficient to begin preparing a model."))
        else:
            st.warning(t("More daily sales records are needed."))

        st.caption(
            t("Preparing a model currently requires at least 365 recorded sales days. "
            "Forecasting also requires 14 consecutive recent sales days.")
        )

with tab_train:
    st.subheader(
        t('Train {0} forecasting model').format(demo_label(selected_family))
        if advanced_view
        else t('Prepare {0} sales forecasts').format(demo_label(selected_family))
    )

    if advanced_view:
        st.subheader(t("Select product categories"))

        # Synchronise initial batch selection with Overview
        batch_family_key = f"batch_families_{file_hash[:12]}"
        batch_store_key = f"batch_stores_{file_hash[:12]}"
        batch_view_key = f"batch_view_{file_hash[:12]}"

        current_view = (selected_family, int(store_choice))

        if st.session_state.get(batch_view_key) != current_view:
            st.session_state[batch_family_key] = [selected_family]
            st.session_state[batch_store_key] = [int(store_choice)]
            st.session_state[batch_view_key] = current_view

        def _sync_main_family_from_batch():
            chosen = st.session_state.get(batch_family_key, [])
            if len(chosen) == 1:
                st.session_state["main_family_selection"] = chosen[0]

        families_to_train = ui.multiselect(
            t("Choose product categories to train together"),
            options=families, format_func=demo_label,
            key=batch_family_key, on_change=_sync_main_family_from_batch)

        if families_to_train:
            category_data = data.loc[
                data["family"].isin(families_to_train)
            ]

            category_readiness = check_business_training_history(
                category_data
            )

            category_summary = (
                category_readiness.groupby("family")
                .agg(
                    Available_Stores=("store_nbr", "nunique"),
                    Stores_Ready=("ready_for_training", "sum")
                )
                .reset_index()
                .rename(columns={
                    "family": "Product category",
                    "Available_Stores": "Stores available",
                    "Stores_Ready": "Stores ready to train"
                })
            )

            st.dataframe(
                localized_table(category_summary),
                width="stretch",
                hide_index=True
            )

        else:
            st.info(t("Select at least one product category."))

        st.caption(
            t("Train all eligible stores for the selected product "
            "categories using the button below. You can still "
            "train an individual category separately.")
        )

        # Detect all available stores automatically
        batch_store_options = sorted(
            data["store_nbr"].astype(int).unique().tolist()
        )

        # Convenient controls for businesses with many stores
        select_all_col, clear_col = st.columns(2)

        with select_all_col:
            if st.button(
                t("Select All Stores"),
                key=f"select_all_stores_{file_hash[:12]}"
            ):
                st.session_state[batch_store_key] = (
                    batch_store_options.copy()
                )

        with clear_col:
            if st.button(
                t("Clear Store Selection"),
                key=f"clear_stores_{file_hash[:12]}"
            ):
                st.session_state[batch_store_key] = []

        batch_stores = ui.multiselect(
            t("Choose stores for selected categories"),
            options=batch_store_options,
            key=batch_store_key
        )

        st.caption(
            t('{0} of {1} stores selected.').format(f'{len(batch_stores)}', f'{len(batch_store_options)}')
        )

        st.caption(
            t("Select one, several or all stores. Only stores "
            "with enough sales history in each category "
            "will be included in training.")
        )

        if st.button(
            t("Prepare forecasts for selected categories"),
            key="batch_train_button",
            disabled=not families_to_train or not batch_stores
        ):

            from business_batch_training import (
                train_multiple_families
            )

            with st.spinner(
                t("Learning from your sales history...")
            ):
                batch_packages, batch_skipped = (
                    train_multiple_families(
                        data,
                        families_to_train,
                        selected_stores=batch_stores
                    )
                )

            if batch_packages:

                st.session_state.setdefault(
                    "trained_packages", {}
                ).update(batch_packages)

                st.session_state[
                    "trained_file_hash"
                ] = file_hash

                # Synchronize training-store selections.
                # This block runs before the store multiselect.
                for family_name, model_package in (
                    batch_packages.items()
                ):
                    st.session_state[
                        f"stores_{family_name}"
                    ] = list(
                        model_package["store_numbers"]
                    )

                st.success(
                    t("Sales models prepared for: {0}").format(", ".join(map(demo_label, batch_packages.keys())))
                )

                st.info(
                    t("Choose a product category above to view "
                    "its results and sales forecasts.")
                )

            for family_name, reason in (
                batch_skipped.items()
            ):
                st.warning(
                    t('{0}: Could not prepare a model. {1}').format(f'{family_name}', f'{reason}')
                )

            if not batch_packages:
                st.error(
                    t("No models could be trained. "
                    "Please review your sales data.")
                )
    if eligible_stores:

        if st.button(
            t("Use viewed store for training"),
            key=f"use_viewed_{selected_family}"
        ):
            if int(store_choice) in eligible_stores:
                st.session_state[
                    f"stores_{selected_family}"
                ] = [int(store_choice)]
            else:
                st.warning(
                    t("The viewed store is not eligible for training.")
                )

        st.caption(
            t("Copy the viewed store into the training selection. "
            "You can still add multiple stores afterward.")
        )

        selection_key = f"stores_{selected_family}"
        dataset_key = f"single_store_selection_dataset_{selected_family}"
        if st.session_state.get(dataset_key) != file_hash:

            saved_package = st.session_state.get(
                "trained_packages", {}
            ).get(selected_family)

            if saved_package:
                st.session_state[selection_key] = [
                    s for s in saved_package["store_numbers"]
                    if s in eligible_stores
                ]
            else:
                st.session_state[selection_key] = list(eligible_stores)

            st.session_state[dataset_key] = file_hash
        st.caption(t('Individual training: {0} stores eligible for {1} (based on the main product-family selection).').format(f'{len(eligible_stores)}', demo_label(selected_family)))
        included_stores = ui.multiselect(
            t("Stores to train (select one or multiple)"), eligible_stores,
             key=f"stores_{selected_family}"
        )
    else:
        included_stores = []
        st.warning(t("No stores have the minimum 365 recorded sales days for this category."))
    if advanced_view:
        st.caption(t("Uses date-based 70% training / 15% validation / 15% reserved test split. The test set is not evaluated here."))

    if st.button(t("Train and evaluate selected stores" if advanced_view else "Prepare sales forecast"), type="primary", disabled=not included_stores):
        try:
            selection = family_data.loc[family_data["store_nbr"].isin(included_stores)].copy()
            aligned = align_business_daily_calendar(selection)
            missing_fraction = float(aligned["sales"].isna().mean())
            if missing_fraction > 0.05:
                raise ValueError(
                    f"{missing_fraction:.1%} of calendar days lack sales records. "
                    "Resolve large data gaps before training (maximum allowed here: 5%)."
                )
            prepared = prepare_business_training_data(selection)
            counts = prepared.groupby("store_nbr").size()
            if set(counts.index.astype(int)) != set(included_stores) or (counts < 180).any():
                raise ValueError("Each selected store needs at least 180 usable feature rows after calendar alignment.")

            X, y = create_business_model_inputs(prepared)
            split = split_business_data_by_date(prepared, X, y)
            valid_train = prepared.loc[split["X_train"].index].groupby("store_nbr").size()
            valid_val = prepared.loc[split["X_val"].index].groupby("store_nbr").size()
            if (valid_train.reindex(included_stores, fill_value=0) < 150).any() or (valid_val.reindex(included_stores, fill_value=0) < 30).any():
                raise ValueError("Insufficient chronological training or validation records for one or more stores.")

            with st.spinner(t("Training and checking historical accuracy...")):
                validation_model = train_business_random_forest(split["X_train"], split["y_train"])
                metrics = evaluate_business_model(validation_model, split["X_val"], split["y_val"])
                by_store = evaluate_business_model_by_store(validation_model, split["X_val"], split["y_val"], prepared)
                # Retrain on available historical records for a next-recorded-day demo.
                # Validation results above are still from the separate historical validation period.
                next_day_model = train_business_random_forest(X, y)

            st.session_state.setdefault("trained_packages", {})[selected_family] = {
                "model": next_day_model,
                "features": X.columns.tolist(),
                "store_numbers": sorted(int(s) for s in included_stores),
                "family": selected_family,
                "training_end_date": prepared["date"].max().date().isoformat(),
                "forecast_method": "weekly_baseline_plus_predicted_change",
                "required_history_days": 14,
                "validation_metrics": metrics,
                "store_report": by_store,
                "deployment_status": "experimental",
            }
            st.session_state["trained_file_hash"] = file_hash
            st.success(t("Experimental model trained successfully. Open 'Forecast & stock' to generate a forecast."))
        except Exception as error:
            st.error(t('Model training could not be completed: {0}').format(f'{error}'))

    package = st.session_state.get("trained_packages", {}).get(selected_family)
    if package and st.session_state.get("trained_file_hash") == file_hash and package["family"] == selected_family and sorted(int(s) for s in included_stores) == package["store_numbers"]:
        metrics = package["validation_metrics"]
        store_report = package["store_report"]

        # SHOP_ADVANCED_RESULTS_START
        if advanced_view:
            # Show results for every trained store
            st.subheader(t("Results for all trained stores"))

            display_report = store_report.reset_index().rename(
                columns={
                    "store_nbr": "Store",
                    "baseline_mae": "Traditional estimate: average error",
                    "rf_mae": "AI estimate: average error",
                    "improvement_pct": "Error reduction (%)",
                    "rf_better": "AI worked better?"
                }
            )

            display_report["Store"] = (
                display_report["Store"].apply(
                    lambda number: f"Store {int(number)}"
                )
            )

            display_report["AI worked better?"] = (
                display_report["AI worked better?"]
                .map({True: "Yes", False: "No"})
            )

            st.dataframe(
                localized_table(display_report.round(2)),
                width="stretch",
                hide_index=True
            )

            st.caption(
                t("Smaller average errors mean better historical "
                "sales estimates. Results may differ in future.")
            )

        evaluation_store = ui.selectbox(
            t("View detailed results for a store"),
            options=[
                int(store)
                for store in store_report.index
            ],
            format_func=lambda store: t("Store {0}").format(store),
            key=f"evaluation_store_{selected_family}"
        )



        if evaluation_store in store_report.index:
            selected = store_report.loc[evaluation_store]

            # SHOP_ACCURACY_VIEW_START
            if advanced_view:
                st.subheader(t('How well did our sales estimates work? — Store {0}').format(f'{evaluation_store}'))
                st.caption(
                    t("These numbers show average prediction mistakes "
                    "during historical testing. Smaller errors are better. "
                    "Error reduction is not an accuracy percentage.")
                )

                a, b, c = st.columns(3)

                a.metric(
                    t("Traditional estimate: average error"),
                    f"{selected['baseline_mae']:.2f}"
                )

                b.metric(
                    t("AI estimate: average error"),
                    f"{selected['rf_mae']:.2f}"
                )

                c.metric(
                    t("Reduction in prediction mistakes"),
                    f"{selected['improvement_pct']:.2f}%"
                )

                st.caption(
                    t("Average error means how far our daily sales "
                    "estimate was from actual sales, measured in units.")
                )

                with st.expander(t("Advanced details for this store")):
                    st.dataframe(
                        localized_table(store_report.loc[[evaluation_store]].round(2)),
                        width="stretch"
                    )

            else:
                st.subheader(
                    t('Sales estimate results — Store {0}').format(f'{evaluation_store}')
                )

                st.metric(
                    t("Average daily prediction error (units)"),
                    f"{selected['rf_mae']:.2f}"
                )

                st.write(
                    t('During historical testing, our one-day sales estimates were off by about {0} units on average.').format(f"{selected['rf_mae']:.2f}")
                )

                st.caption(
                    t("This is an average historical error, not a guarantee "
                    "for future sales or longer forecast periods.")
                )

            if not selected["rf_better"]:
                st.warning(
                    t("The AI sales estimate performed worse than the "
                    "simple last-week estimate for this store.")
                )
        else:
            st.info(
                t('Store {0} was not included in the trained model. Train this store to see results.').format(f'{evaluation_store}')
            )

        if advanced_view:
            with st.expander(t("Overall model validation accuracy")):
                a, b, c = st.columns(3)
                a.metric(t("Baseline MAE"), f"{metrics['baseline_mae']:.2f}")
                b.metric(t("RF MAE"), f"{metrics['rf_mae']:.2f}")
                c.metric(
                    t("Error reduction"),
                    f"{metrics['improvement_pct']:.2f}%"
                )

            with st.expander(t("Feature importance")):

                importance = getattr(
                    package["model"],
                    "feature_importances_",
                    None
                )

                if importance is not None:

                    importance_table = pd.DataFrame({
                        "Feature": package["features"],
                        "Importance": importance
                    }).sort_values(
                        "Importance",
                        ascending=False
                    )

                    st.dataframe(
                        localized_table(importance_table),
                        width="stretch",
                        hide_index=True
                    )

                    st.bar_chart(
                        importance_table.head(15).set_index("Feature")
                    )

                    st.caption(
                        t("Feature importance describes the model's relative "
                        "use of inputs, not their causal effect on sales.")
                    )
                else:
                    st.info(t("Feature importance is unavailable for this model."))

        if not metrics["rf_better"]:
            st.warning(t("The AI estimate did not outperform a simple last-week estimate during historical testing."))
        st.warning(t("Experimental model only. Historical cross-validation may vary; do not use these forecasts for critical inventory purchases without further testing."))
    else:
        st.info(t("Train the selected category to view model evaluation results."))


# AUTO_MODEL_SAVE_START

current_packages = st.session_state.get("trained_packages", {})

if (
    current_packages
    and st.session_state.get("trained_file_hash") == file_hash
):

    signature = model_signature(current_packages)

    if signature != st.session_state.get("persisted_model_signature"):

        try:

            freshness = st.session_state.get("model_freshness", {})

            for family, package in current_packages.items():

                if not package.get("lineage"):

                    package["lineage"] = create_model_lineage(
                        data, package
                    )

                    freshness[family] = {
                        "status": "current",
                        "new_days": 0
                    }

            st.session_state["model_freshness"] = freshness

            save_model_packages(
                _project_dir,
                shop_mode,
                file_hash,
                current_packages,
                code_root=_app_root
            )

            st.session_state["persisted_model_signature"] = signature
            st.session_state["model_storage_status"] = "saved"

            with tab_train:
                st.success(t("Trained models saved successfully."))

        except Exception as error:

            with tab_train:
                st.warning(
                    t("Models are available for this session but could not be saved: {0}").format(error)
                )

# AUTO_MODEL_SAVE_END

# MODEL_HISTORY_START

from business_model_history import (
    record_model_versions,
    read_model_versions
)

if (
    current_packages
    and st.session_state.get("trained_file_hash") == file_hash
    and model_signature(current_packages)
    == st.session_state.get("persisted_model_signature")
):

    try:

        record_model_versions(
            _project_dir,
            shop_mode,
            current_packages
        )

    except Exception as error:

        with tab_train:
            st.warning(
                t("Model history could not be updated: {0}").format(error)
            )

if advanced_view:

    with tab_train:

        st.subheader(t("Model version history"))

        st.caption(
            t("Previously saved model versions are recorded separately for each application mode.")
        )

        try:

            history_report, unreadable = read_model_versions(
                _project_dir,
                shop_mode
            )

            if history_report.empty:

                st.info(t("No model versions have been recorded yet."))

            else:

                active_versions = {}

                freshness = st.session_state.get(
                    "model_freshness", {}
                )

                for family, package in current_packages.items():

                    lineage = package.get("lineage", {})

                    version_id = lineage.get("version_id")

                    if version_id:

                        status = freshness.get(
                            family, {}
                        ).get("status", "current")

                        if status == "append_only":
                            active_versions[version_id] = t(
                                "Reused model"
                            )
                        else:
                            active_versions[version_id] = t(
                                "Current model"
                            )

                history_report["status"] = (
                    history_report["version_id"]
                    .map(active_versions)
                    .fillna(t("Not active"))
                )

                history_report["trained_at_utc"] = (
                    history_report["trained_at_utc"]
                    .fillna(t("Unknown"))
                )

                history_report["origin"] = (
                    history_report["origin"]
                    .map({
                        "trained": t("Trained model"),
                        "legacy_imported": t("Imported existing model")
                    })
                    .fillna(t("Unknown"))
                )

                history_display = history_report.rename(
                    columns={
                        "version_id": t("Model version"),
                        "family": t("Product category"),
                        "stores": t("Stores"),
                        "trained_at_utc": t("Model creation time (UTC)"),
                        "registered_at_utc": t("Registration time (UTC)"),
                        "training_rows": t("Source sales records"),
                        "last_training_date": t("Last recorded training data date"),
                        "origin": t("Model origin"),
                        "status": t("Model status")
                    }
                )

                st.dataframe(
                    history_display,
                    width="stretch",
                    hide_index=True
                )

                st.caption(
                    t("This history contains model metadata only. Older model files cannot be restored from this table.")
                )

            if unreadable:

                st.warning(
                    t("{0} model history records could not be read.").format(
                        unreadable
                    )
                )

        except Exception as error:

            st.warning(
                t("Unable to display model history: {0}").format(error)
            )

# MODEL_HISTORY_END

with tab_forecast:
    st.subheader(t("Sales forecasts"))


    forecast_view = ui.radio(
        t("Choose forecast view"),
        [
            "All trained categories",
            "One category (main selection)",
            "Quick forecast (limited history)"
        ],
        index=2 if not st.session_state.get("trained_packages") else 0,
        horizontal=True,
        key=f"forecast_view_mode_{shop_mode}",
        format_func=t
    )

    if forecast_view == "All trained categories":

        saved_packages = st.session_state.get(
            "trained_packages", {}
        )

        if st.session_state.get("trained_file_hash") != file_hash:
            saved_packages = {}

        valid_packages = {
            family: package
            for family, package in saved_packages.items()
            if family in families
            and package.get("family") == family
        }

        if not valid_packages:
            st.info(
                t("No trained forecasts are available for this "
                "uploaded file. Prepare at least one product "
                "category in Train & evaluate.")
            )

        else:
            st.caption(
                t("View sales estimates for your trained product "
                "categories and stores together.")
            )

            forecast_families = ui.multiselect(
                t("Choose trained product categories"),
                options=sorted(valid_packages), format_func=demo_label,
                default=sorted(valid_packages),
                key=f"forecast_categories_{file_hash[:12]}"
            )

            available_forecast_stores = sorted({
                int(store)
                for family in forecast_families
                for store in valid_packages[family]["store_numbers"]
            })

            forecast_store_filter = ui.multiselect(
                t("Filter stores (leave empty to show all)"),
                options=available_forecast_stores,
                key=f"forecast_store_filter_{file_hash[:12]}"
            )

            combined_horizon = ui.selectbox(
                t("Forecast duration"),
                [1, 7, 14, 30],
                format_func=lambda d: t("Next day") if d == 1 else f"{d} {t('days')}",
                key="combined_forecast_horizon"
            )
            st.caption(t("Promotion assumptions remain constant throughout the forecast period."))
            combined_promotions = st.number_input(
                t("Planned promoted-item count per store"),
                min_value=0,
                value=0,
                step=1,
                key="combined_forecast_promotions"
            )

            if not forecast_families:
                st.info(t("Select at least one trained category."))

            else:
                forecast_parts = []
                forecast_problems = []

                with st.spinner(t("Preparing sales estimates...")):

                    for family in forecast_families:

                        package = valid_packages[family]

                        family_rows = data.loc[
                            (data["family"] == family)
                            & data["store_nbr"].isin(
                                package["store_numbers"]
                            )
                        ].copy()

                        if family_rows.empty:
                            forecast_problems.append(
                                f"{family}: no matching sales records."
                            )
                            continue

                        predictions, skipped = (
                            forecast_following_day(
                                package,
                                family_rows,
                                int(combined_promotions), horizon=combined_horizon
                            )
                        )

                        if not predictions.empty:
                            forecast_parts.append(predictions)

                        for problem in skipped:
                            forecast_problems.append(
                                f"{family}: {problem}"
                            )

                if forecast_parts:
                    combined_forecasts = pd.concat(
                        forecast_parts,
                        ignore_index=True
                    )
                else:
                    combined_forecasts = pd.DataFrame()

                if (
                    not combined_forecasts.empty
                    and forecast_store_filter
                ):
                    combined_forecasts = combined_forecasts.loc[
                        combined_forecasts["store_nbr"].isin(
                            forecast_store_filter
                        )
                    ].copy()

                if combined_forecasts.empty:
                    st.warning(
                        t("No forecasts available for this selection. "
                        "Check the selected stores and sales history.")
                    )

                else:
                    combined_forecasts = (
                        combined_forecasts.sort_values(
                            ["family", "store_nbr"]
                        ).reset_index(drop=True)
                    )

                    display_combined = combined_forecasts.rename(
                        columns={
                            "family": "Product category",
                            "store_nbr": "Store",
                            "latest_recorded_date": "Last recorded date",
                            "forecast_date": "Forecast date",
                            "weekly_baseline": "Last week's estimate",
                            "rf_predicted_sales": "AI estimated sales",
                            "planned_promotions": "Promoted items"
                        }
                    )

                    st.success(
                        t('Showing {0} store-category-day forecasts.').format(f'{len(combined_forecasts)}')
                    )

                    st.dataframe(
                        localized_table(display_combined),
                        width="stretch",
                        hide_index=True
                    )

                    st.caption(
                        t("Sales estimates use the same units as "
                        "your uploaded file. These are estimates, "
                        "not guaranteed sales or currency amounts.")
                    )

                    st.download_button(
                        t("Download combined forecasts CSV"),
                        data=safe_csv_download(combined_forecasts),
                        file_name="combined_sales_forecasts.csv",
                        mime="text/csv"
                    )

                if forecast_problems:
                    st.warning(
                        t('{0} store/category forecasts could not be prepared.').format(f'{len(forecast_problems)}')
                    )

                    with st.expander(
                        t("View missing forecast details")
                    ):
                        for problem in forecast_problems:
                            st.write(problem)

            st.caption(
                t("Forecasts start on the day after each store's "
                "last recorded sales date. Historical data "
                "does not produce live forecasts for today.")
            )

            st.info(
                t("For individual store stock planning, use "
                "'One category (main selection)'.")
            )


    elif forecast_view == "Quick forecast (limited history)":

        # QUICK_FORECAST_VIEW_START

        from business_adaptive_forecast import adaptive_short_forecast

        st.subheader(t("Short-history forecast"))

        st.info(t(
            "Uses a simple weekly estimate initially and evaluates alternative forecasting methods after 42 consecutive sales days."
        ))

        quick_store = ui.selectbox(
            t("Choose store for quick forecast"),
            sorted(family_data["store_nbr"].unique().tolist()),
            key="quick_forecast_store",
            format_func=lambda store: t("Store {0}").format(store)
        )

        quick_horizon = ui.selectbox(
            t("Forecast duration"),
            [1, 7, 14, 30],
            index=1,
            key="quick_forecast_horizon",
            format_func=lambda d: t("Next day") if d == 1 else f"{d} {t('days')}"
        )

        quick_data = family_data.loc[
            family_data["store_nbr"] == quick_store
        ].copy()

        quick_result, quick_error, quick_info = adaptive_short_forecast(
            quick_data,
            quick_horizon,
            min_adaptive_days=42
        )

        if quick_error in ["insufficient_history", "missing_dates"]:

            st.warning(t(
                "Enter at least seven consecutive daily sales records to enable this forecast."
            ))

        elif quick_error is not None:

            st.error(t("Unable to forecast because sales history contains invalid values."))

        else:


            # ADAPTIVE_FORECAST_UI_START

            method_labels = {
                "weekly": "Weekly sales pattern",
                "average": "Recent daily average",
                "ridge": "Lightweight Ridge Regression"
            }

            if advanced_view:
                st.metric(t("Selected forecasting method"), t(method_labels[quick_info["method"]]))

            st.caption(
                t("Consecutive sales days available: {0}").format(
                    quick_info["history_days"]
                )
            )

            if quick_info["validation_errors"]:

                selected_error = quick_info["validation_errors"][
                    quick_info["method"]
                ]

                st.metric(
                    t("Recent validation error (units)"),
                    f"{selected_error:.2f}"
                )

                st.caption(t(
                    "Method selection uses recent seven-day validation forecasts, not independent long-range testing."
                ))

            # ADAPTIVE_FORECAST_UI_END

            display_quick = quick_result.rename(columns={
                "forecast_date": "Forecast date",
                "estimated_sales": "Estimated sales"
            })

            st.dataframe(
                localized_table(display_quick),
                width="stretch",
                hide_index=True
            )

            import altair as alt

            chart = alt.Chart(quick_result).mark_line(
                point=True
            ).encode(
                x=alt.X("forecast_date:T", title=t("Date")),
                y=alt.Y("estimated_sales:Q", title=t("Estimated sales"))
            )

            st.altair_chart(chart, width="stretch")

            st.download_button(
                t("Download forecasts CSV"),
                safe_csv_download(quick_result, date_format="%Y-%m-%d"),
                file_name="quick_forecast.csv",
                mime="text/csv",
                key="download_quick_forecast"
            )

            st.subheader(t("Plan your stock (rough estimate)"))

            quick_stock = st.number_input(
                t("Current stock (units)"),
                min_value=0,
                value=None, step=1,
                key=f"quick_stock_{selected_family}_{quick_store}", placeholder=t("Enter actual current stock")
            )

            quick_lead = st.number_input(
                t("Supplier delivery days"),
                min_value=1,
                value=2,
                key="quick_lead"
            )

            quick_safety = st.number_input(
                t("Extra days of safety stock"),
                min_value=0,
                value=1,
                key="quick_safety"
            )

            coverage = int(quick_lead) + int(quick_safety)

            if quick_stock is None:
                st.info(t("Enter your current stock to calculate the estimated order quantity."))
            elif coverage > len(quick_result):

                st.warning(t(
                    "Select a longer forecast or reduce the required stock days."
                ))

            else:

                demand = math.ceil(
                    quick_result["estimated_sales"].head(coverage).sum()
                )

                additional = max(0, demand - int(quick_stock))

                st.metric(
                    t("Estimated additional stock needed (units)"),
                    f"{additional:,}"
                )

            st.caption(t(
                "Independent forecast accuracy and uncertainty ranges are not available in this short-history view."
            ))

        # QUICK_FORECAST_VIEW_END

    else:
        st.subheader(t("Future sales estimates"))
        package = st.session_state.get("trained_packages", {}).get(selected_family)
        if not (package and st.session_state.get("trained_file_hash") == file_hash and package["family"] == selected_family and sorted(int(s) for s in included_stores) == package["store_numbers"]):
            st.info(t("Prepare forecasts for this product category in the model preparation tab first."))
        else:
            st.caption(
                t("Forecasts begin after each store's last recorded sales date. "
                "For old historical CSVs, this is a historical demonstration—not a forecast for tomorrow's real calendar date.")
            )
            individual_horizon = ui.selectbox(
                t("Forecast duration"),
                [1, 7, 14, 30],
                format_func=lambda d: t("Next day") if d == 1 else f"{d} {t('days')}",
                key="individual_forecast_horizon"
            )
            st.caption(t("Longer forecasts are more uncertain because they reuse earlier predictions."))
            planned_promotions = st.number_input(
                t("Planned promoted-item count per day (same assumption for all selected stores)"),
                min_value=0, value=0, step=1,
            )
            forecast_input = family_data.loc[family_data["store_nbr"].isin(package["store_numbers"])].copy()
            forecasts, skipped = forecast_following_day(package, forecast_input, planned_promotions, horizon=individual_horizon)
            for problem in skipped:
                st.warning(problem)
            if forecasts.empty:
                st.warning(t("No stores have the 14 complete recent calendar days required for this forecast."))
            else:
                display_forecasts = forecasts.rename(columns={
                    "store_nbr": "Store",
                    "family": "Product category",
                    "latest_recorded_date": "Last recorded date",
                    "forecast_date": "Forecast date",
                    "weekly_baseline": "Estimate based on last week",
                    "rf_predicted_sales": "AI estimated sales",
                    "planned_promotions": "Number of promoted items"
                })

                st.dataframe(
                    localized_table(display_forecasts),
                    width="stretch",
                    hide_index=True
                )

                st.caption(
                    t("Sales estimates use the same quantity units "
                    "as your uploaded CSV. These are estimates, "
                    "not guaranteed sales or currency amounts.")
                )
                if individual_horizon == 1:
                    chart_data = forecasts.set_index("store_nbr")[
                        ["weekly_baseline", "rf_predicted_sales"]
                    ].rename(columns={
                        "weekly_baseline": "Last week's sales",
                        "rf_predicted_sales": "AI sales estimate"
                    })

                    import altair as alt

                    comparison = chart_data.reset_index()

                    comparison["Store"] = comparison[
                        "store_nbr"
                    ].apply(lambda n: t("Store {0}").format(int(n)))

                    comparison = comparison.drop(
                        columns=["store_nbr"]
                    ).melt(
                        id_vars="Store",
                        var_name="Estimate",
                        value_name="Sales quantity"
                    )

                    comparison["Estimate"] = comparison["Estimate"].map(t)
                    chart = alt.Chart(comparison).mark_bar().encode(
                        x=alt.X(
                            "Store:N",
                            axis=alt.Axis(
                                title=t("Store"),
                                labelAngle=0
                            )
                        ),
                        xOffset="Estimate:N",
                        y=alt.Y(
                            "Sales quantity:Q",
                            title=t("Sales quantity")
                        ),
                        color=alt.Color("Estimate:N", title=t("Estimate")),
                        tooltip=[
                            alt.Tooltip("Store:N", title=t("Store")),
                            alt.Tooltip("Estimate:N", title=t("Estimate")),
                            alt.Tooltip(
                                "Sales quantity:Q", title=t("Sales quantity"),
                                format=",.2f"
                            )
                        ]
                    )

                    st.altair_chart(
                        chart,
                        width="stretch"
                    )

                    st.caption(
                        t("Compare the two estimates for each store. "
                        "Do not add them together. "
                        "The figures are forecasts, not guaranteed sales.")
                    )

                else:
                    import altair as alt

                    daily_chart = forecasts.copy()

                    daily_chart["Store"] = daily_chart["store_nbr"].apply(
                        lambda n: t("Store {0}").format(int(n))
                    )

                    daily_chart["forecast_date"] = pd.to_datetime(
                        daily_chart["forecast_date"]
                    )

                    chart = alt.Chart(daily_chart).mark_line(
                        point=True
                    ).encode(
                        x=alt.X("forecast_date:T", title=t("Date")),
                        y=alt.Y("rf_predicted_sales:Q", title=t("Estimated sales")),
                        color=alt.Color("Store:N", title=t("Store")),
                        tooltip=[
                            alt.Tooltip("Store:N", title=t("Store")),
                            alt.Tooltip("forecast_date:T", title=t("Date")),
                            alt.Tooltip("rf_predicted_sales:Q", title=t("Estimated sales"))
                        ]
                    )

                    st.altair_chart(chart, width="stretch")

                st.download_button(
                    t("Download forecasts CSV"),
                    data=safe_csv_download(forecasts),
                    file_name="grocery_experimental_forecasts.csv", mime="text/csv",
                )

                st.subheader(t("Plan your stock (rough estimate)"))

                stock_store = ui.selectbox(
                    t("Choose store for stock planning"),
                    sorted(forecasts["store_nbr"].unique().tolist()),
                    key="stock_store"
                )

                on_hand = st.number_input(
                    t("Current stock (units)"),
                    min_value=0, value=None, step=1, key=f"stock_on_hand_{selected_family}_{stock_store}",
                    placeholder=t("Enter actual current stock")
                )

                lead_days = st.number_input(
                    t("Supplier delivery days"),
                    min_value=1, max_value=90, value=2, step=1
                )

                safety_days = st.number_input(
                    t("Extra days of safety stock"),
                    min_value=0, max_value=30, value=1, step=1
                )

                needed_days = int(lead_days) + int(safety_days)

                store_predictions = forecasts.loc[
                    forecasts["store_nbr"] == stock_store
                ].sort_values("forecast_date")

                estimated_demand = None

                if individual_horizon == 1:

                    estimated_demand = (
                        float(store_predictions["rf_predicted_sales"].iloc[0])
                        * needed_days
                    )

                    st.caption(
                        t("Rough estimate assuming next-day demand repeats.")
                    )

                elif needed_days > len(store_predictions):

                    st.warning(
                        t("Select a longer forecast or reduce the required stock days.")
                    )

                else:

                    estimated_demand = float(
                        store_predictions["rf_predicted_sales"]
                        .head(needed_days)
                        .sum()
                    )

                if on_hand is None:
                    st.info(t("Enter your current stock to calculate the estimated order quantity."))
                elif estimated_demand is not None:

                    requirement = math.ceil(estimated_demand)

                    suggested_order = max(
                        0, requirement - int(on_hand)
                    )

                    st.metric(
                        t("Estimated additional stock needed (units)"),
                        f"{suggested_order:,}"
                    )

                    st.write(
                        t('Estimated demand over {0} days: {1} units. Current stock: {2} units.').format(f'{needed_days}', f'{requirement:,}', f'{int(on_hand):,}')
                    )

                st.caption(
                    t("Category-level estimate only. Consider expiry dates, "
                    "individual products and supplier availability.")
                )



                # HORIZON_BACKTEST_UI_START

                st.subheader(t("Historical forecast error"))

                st.caption(t(
                    "Check historical error for the selected store without changing your current forecasting model."
                ))

                accuracy_key = (
                    "range_v1",
                    file_hash,
                    selected_family,
                    tuple(package["store_numbers"]),
                    int(stock_store)
                )

                if st.button(
                    t("Check historical forecast error"),
                    key="run_horizon_backtest"
                ):

                    try:
                        from business_backtesting import evaluate_store_horizons

                        with st.spinner(t("Checking historical forecast error...")):

                            evaluation = evaluate_store_horizons(
                                family_data,
                                package["store_numbers"],
                                stock_store,
                                forecast_following_day
                            )

                        st.session_state.setdefault(
                            "horizon_backtest_results", {}
                        )[accuracy_key] = evaluation

                    except Exception as error:
                        st.error(
                            t("Historical evaluation failed: {0}").format(error)
                        )

                evaluation = st.session_state.get(
                    "horizon_backtest_results", {}
                ).get(accuracy_key)

                if evaluation is not None:

                    summary = evaluation["summary"]

                    if summary.empty:

                        st.warning(t(
                            "Not enough complete historical test windows are available."
                        ))

                    else:

                        row = summary.loc[
                            summary["horizon_days"] == individual_horizon
                        ].iloc[0]

                        st.metric(
                            t("Historical average forecast error (units)"),
                            f"{row['ai_mae']:.2f}"
                        )

                        st.caption(
                            t("Based on {0} complete historical windows and {1} daily predictions.").format(
                                evaluation["complete_windows"],
                                int(row["test_predictions"])
                            )
                        )

                        st.caption(t(
                            "The test model uses the first 70% of dates for training and the final 15% for testing. Future promotions are not used."
                        ))

                        st.caption(t(
                            "Historical prediction error is not a guarantee of future accuracy."
                        ))

                        if row["ai_mae"] > row["baseline_mae"]:

                            st.warning(t(
                                "The simple weekly estimate performed better in this historical test."
                            ))


                        # FORECAST_RANGE_UI_START

                        if (
                            "range_margin_units" in row.index
                            and np.isfinite(row["range_margin_units"])
                        ):

                            margin = float(row["range_margin_units"])

                            range_data = store_predictions.copy()

                            range_data["lower_estimate"] = np.maximum(
                                0,
                                range_data["rf_predicted_sales"] - margin
                            ).round(2)

                            range_data["upper_estimate"] = (
                                range_data["rf_predicted_sales"] + margin
                            ).round(2)

                            st.subheader(t("Estimated daily sales range"))

                            range_table = range_data[[
                                "forecast_date",
                                "rf_predicted_sales",
                                "lower_estimate",
                                "upper_estimate"
                            ]].rename(columns={
                                "forecast_date": "Forecast date",
                                "rf_predicted_sales": "AI estimated sales",
                                "lower_estimate": "Lower estimate",
                                "upper_estimate": "Upper estimate"
                            })

                            st.dataframe(
                                localized_table(range_table),
                                width="stretch",
                                hide_index=True
                            )

                            import altair as alt

                            range_data["forecast_date"] = pd.to_datetime(
                                range_data["forecast_date"]
                            )

                            band = alt.Chart(range_data).mark_area(
                                opacity=0.2
                            ).encode(
                                x=alt.X("forecast_date:T", title=t("Date")),
                                y=alt.Y("lower_estimate:Q", title=t("Estimated sales")),
                                y2="upper_estimate:Q"
                            )

                            prediction_line = alt.Chart(
                                range_data
                            ).mark_line(point=True).encode(
                                x="forecast_date:T",
                                y="rf_predicted_sales:Q"
                            )

                            st.altair_chart(
                                band + prediction_line,
                                width="stretch"
                            )

                            st.metric(
                                t("Observed historical range coverage (%)"),
                                f"{row['test_coverage_pct']:.2f}%"
                            )

                            st.caption(
                                t("Range based on {0} validation windows, {1} calibration predictions and {2} test predictions.").format(
                                    evaluation["calibration_windows"],
                                    int(row["calibration_predictions"]),
                                    int(row["test_predictions"])
                                )
                            )

                            st.caption(t(
                                "The range uses earlier historical errors from an isolated model. Actual future sales may fall outside it."
                            ))

                            if row["test_coverage_pct"] < 90:

                                st.warning(t(
                                    "Observed historical coverage was below 90%. Use this range cautiously."
                                ))

                        else:

                            st.info(t(
                                "Not enough validation history is available to estimate a range."
                            ))

                        # FORECAST_RANGE_UI_END

                        if advanced_view:

                            display_accuracy = summary.rename(columns={
                                "horizon_days": "Forecast duration",
                                "ai_mae": "AI estimate: average error",
                                "baseline_mae": "Traditional estimate: average error",
                                "test_predictions": "Historical predictions",
                                "improvement_pct": "Error reduction (%)",
                                "range_margin_units": "Range margin (units)",
                                "calibration_predictions": "Calibration predictions",
                                "test_coverage_pct": "Observed test coverage (%)"
                            })

                            st.dataframe(
                                localized_table(display_accuracy.round(2)),
                                width="stretch",
                                hide_index=True
                            )

                # HORIZON_BACKTEST_UI_END


st.divider()
st.caption(t("Forecasts are estimates, not guarantees. Use your shop records and judgement when ordering stock."))
