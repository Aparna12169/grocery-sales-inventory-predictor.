# Grocery Sales & Inventory Predictor

An advanced experimental AI/ML portfolio application.

## Features

- Category-level Random Forest forecasting
- Adaptive SKU-level forecasting
- 1, 7, 14 and 30-day predictions
- Historical error and forecast uncertainty
- Automatic model saving and selective retraining
- Product inventory, expiry alerts and FEFO stock management
- Multiple shop profiles
- English, Malayalam, Tamil and Hindi
- Google OIDC authentication integration
- Account-specific private storage

## Technology

Python, Pandas, NumPy, scikit-learn,
Streamlit, Altair, Joblib and SQLite.

## Deployment

The Dockerfile runs launch_app.py.

Attach a Railway persistent volume at /data.
The launcher uses Railway's runtime volume mount path.

Configure the following server variables:

- GROCERY_PUBLIC_URL
- GOOGLE_CLIENT_ID
- GOOGLE_CLIENT_SECRET
- GROCERY_COOKIE_SECRET

Never commit real secrets, private databases,
sales records or trained user model files.

The Google OAuth redirect URI is:
YOUR_PUBLIC_URL/oauth2callback

Without authentication configuration and persistent
private storage, only the public demo is available.

## Validation

Automated application tests covered forecasting,
inventory transactions, profile isolation,
simulated authenticated access and model restoration.

The final synthetic category training test in Colab
completed the application run in 2.42 seconds
and stored a model of approximately 0.77 MB.

## Limitations

Demo datasets and SKU tests are synthetic.
Real-world predictive accuracy is not guaranteed.
Live Google sign-in and hosting persistence must
be verified during deployment. The application is
a portfolio prototype, not a production ERP.
