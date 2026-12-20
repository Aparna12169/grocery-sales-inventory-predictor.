
import pandas as pd


MIN_TRAINING_DAYS = 365


def check_business_training_history(
    data,
    min_days=MIN_TRAINING_DAYS
):
    """
    Check the number of valid recorded sales days
    for each store and product family.
    """

    working = data.copy()

    working["date"] = pd.to_datetime(
        working["date"], errors="coerce"
    )

    working["sales"] = pd.to_numeric(
        working["sales"], errors="coerce"
    )

    valid = working[
        working["date"].notna()
        & working["sales"].notna()
        & (working["sales"] >= 0)
    ].copy()

    report = valid.groupby(
        ["store_nbr", "family"]
    )["date"].nunique().reset_index(
        name="valid_sales_days"
    )

    report["ready_for_training"] = (
        report["valid_sales_days"] >= min_days
    )

    return report


def create_business_lag_features(data):
    """
    Create historical sales features separately
    for each store and product family.
    """

    result = data.copy()

    result["date"] = pd.to_datetime(result["date"])

    result = result.sort_values(
        ["store_nbr", "family", "date"]
    ).copy()

    grouped_sales = result.groupby(
        ["store_nbr", "family"]
    )["sales"]

    result["sales_lag_1"] = grouped_sales.shift(1)

    result["sales_lag_7"] = grouped_sales.shift(7)

    result["sales_lag_14"] = grouped_sales.shift(14)

    return result


def add_business_rolling_average(data):
    """
    Calculate previous 7-day average sales
    separately for each store and family.
    """

    result = data.copy()

    result = result.sort_values(
        ["store_nbr", "family", "date"]
    ).copy()

    result["sales_rolling_7"] = (
        result.groupby(
            ["store_nbr", "family"]
        )["sales"].transform(
            lambda sales: (
                sales.shift(1)
                .rolling(window=7, min_periods=7)
                .mean()
            )
        )
    )

    return result


def add_business_calendar_features(data):
    """
    Create calendar features for grocery sales.
    """

    result = data.copy()

    result["date"] = pd.to_datetime(
        result["date"]
    )

    result["day_of_week"] = (
        result["date"].dt.dayofweek
    )

    result["month"] = (
        result["date"].dt.month
    )

    return result


BUSINESS_FEATURE_COLUMNS = [
    "sales_lag_1",
    "sales_lag_7",
    "sales_rolling_7",
    "day_of_week",
    "month",
    "onpromotion",
    "sales_lag_14"
]


def prepare_business_features(data):
    """
    Prepare features and target for training.

    Input must have one calendar row per day
    for each store-family combination.
    """

    result = create_business_lag_features(data)

    result = add_business_rolling_average(result)

    result = add_business_calendar_features(result)

    # Predict change compared with seven days ago
    result["weekly_change"] = (
        result["sales"] - result["sales_lag_7"]
    )

    # Remove records lacking required inputs or target
    required_columns = (
        BUSINESS_FEATURE_COLUMNS
        + ["sales", "weekly_change"]
    )

    result = result.dropna(
        subset=required_columns
    ).copy()

    return result


def align_business_daily_calendar(data):
    """
    Create a complete daily calendar for each
    store-family combination.

    Missing sales remain NaN.
    """

    result = data.copy()

    required = {
        "date", "store_nbr", "family",
        "sales", "onpromotion"
    }

    missing_columns = required - set(result.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    if result.empty:
        raise ValueError("Sales dataset is empty.")

    result["date"] = pd.to_datetime(
        result["date"], errors="raise"
    ).dt.normalize()

    # Reject duplicate dates for the same store and family
    if result.duplicated(
        ["store_nbr", "family", "date"]
    ).any():
        raise ValueError(
            "Duplicate store-family-date records found."
        )

    daily_groups = []

    for (store, family), group in result.groupby(
        ["store_nbr", "family"]
    ):

        group = group.sort_values("date").set_index("date")

        all_dates = pd.date_range(
            start=group.index.min(),
            end=group.index.max(),
            freq="D"
        )

        daily = group.reindex(all_dates)

        daily["store_nbr"] = store
        daily["family"] = family

        daily.index.name = "date"

        daily_groups.append(daily.reset_index())

    daily_result = pd.concat(
        daily_groups,
        ignore_index=True
    )

    daily_result = daily_result[
        result.columns
    ].sort_values(
        ["store_nbr", "family", "date"]
    ).reset_index(drop=True)

    return daily_result


def prepare_business_training_data(data):
    """
    Convert validated business sales records
    into a feature-engineered training dataset.
    """

    # Step 1: Align daily calendar
    daily_data = align_business_daily_calendar(data)

    # Step 2: Create forecasting features and target
    prepared_data = prepare_business_features(daily_data)

    return prepared_data


def create_business_model_inputs(data):
    """
    Create model input features (X) and target (y)
    for one product family.
    """

    if data["family"].nunique() != 1:
        raise ValueError(
            "Train one product family at a time."
        )

    # Convert store identities into dummy variables
    store_encoded = pd.get_dummies(
        data["store_nbr"].astype(int),
        prefix="store",
        dtype="int8"
    )

    # Combine core features with store indicators
    X = pd.concat(
        [
            data[BUSINESS_FEATURE_COLUMNS],
            store_encoded
        ],
        axis=1
    )

    # Target: change compared with 7 days earlier
    y = data["weekly_change"].copy()

    return X, y


def split_business_data_by_date(
    data, X, y,
    train_fraction=0.70,
    validation_fraction=0.15
):
    """
    Split business data chronologically
    using common date boundaries across stores.
    """

    if not (
        0 < train_fraction < 1
        and 0 < validation_fraction < 1
        and train_fraction + validation_fraction < 1
    ):
        raise ValueError("Invalid split fractions.")

    if not (
        data.index.equals(X.index)
        and data.index.equals(y.index)
    ):
        raise ValueError("Data, X and y indices must match.")

    dates = pd.to_datetime(data["date"])

    unique_dates = (
        pd.Series(dates.unique())
        .sort_values()
        .reset_index(drop=True)
    )

    train_end = int(len(unique_dates) * train_fraction)

    val_end = int(
        len(unique_dates) *
        (train_fraction + validation_fraction)
    )

    if not (0 < train_end < val_end < len(unique_dates)):
        raise ValueError("Not enough dates for three splits.")

    validation_start = unique_dates.iloc[train_end]
    test_start = unique_dates.iloc[val_end]

    train_mask = dates < validation_start

    val_mask = (
        (dates >= validation_start)
        & (dates < test_start)
    )

    test_mask = dates >= test_start

    return {
        "X_train": X.loc[train_mask].copy(),
        "X_val": X.loc[val_mask].copy(),
        "X_test": X.loc[test_mask].copy(),

        "y_train": y.loc[train_mask].copy(),
        "y_val": y.loc[val_mask].copy(),
        "y_test": y.loc[test_mask].copy(),

        "validation_start": validation_start,
        "test_start": test_start
    }


def train_business_random_forest(X_train, y_train):
    """
    Train a business-specific Random Forest
    to predict weekly sales changes.
    """

    from sklearn.ensemble import RandomForestRegressor

    if X_train.empty or y_train.empty:
        raise ValueError("Training data cannot be empty.")

    if len(X_train) != len(y_train):
        raise ValueError(
            "Training features and targets must have matching lengths."
        )

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=18,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model


def evaluate_business_model(model, X_val, y_val):
    """
    Compare Random Forest sales forecasts
    against the weekly baseline.
    """

    from sklearn.metrics import mean_absolute_error

    if X_val.empty or y_val.empty:
        raise ValueError("Validation data cannot be empty.")

    if not X_val.index.equals(y_val.index):
        raise ValueError(
            "Validation feature and target indices must match."
        )

    # Weekly baseline
    baseline = X_val["sales_lag_7"]

    # Actual sales
    actual = baseline + y_val

    # Random Forest predicts weekly change
    predicted_change = pd.Series(
        model.predict(X_val),
        index=X_val.index
    )

    # Reconstruct sales forecasts
    predicted_sales = (
        baseline + predicted_change
    ).clip(lower=0)

    # Calculate errors
    baseline_mae = mean_absolute_error(
        actual, baseline
    )

    rf_mae = mean_absolute_error(
        actual, predicted_sales
    )

    improvement = (
        (baseline_mae - rf_mae) / baseline_mae
    ) * 100 if baseline_mae > 0 else 0.0

    return {
        "baseline_mae": baseline_mae,
        "rf_mae": rf_mae,
        "improvement_pct": improvement,
        "rf_better": rf_mae < baseline_mae
    }


def evaluate_business_model_by_store(
    model, X_val, y_val, prepared_data
):
    """
    Compare Random Forest and weekly baseline
    forecasting accuracy for each store.
    """

    if not X_val.index.equals(y_val.index):
        raise ValueError(
            "Validation features and targets must align."
        )

    # Weekly baseline and actual sales
    baseline = X_val["sales_lag_7"]
    actual = baseline + y_val

    # Predict weekly changes
    predicted_change = pd.Series(
        model.predict(X_val),
        index=X_val.index
    )

    # Reconstruct sales predictions
    predicted_sales = (
        baseline + predicted_change
    ).clip(lower=0)

    # Build store-level error records
    errors = pd.DataFrame({
        "store_nbr": prepared_data.loc[
            X_val.index, "store_nbr"
        ].to_numpy(),

        "baseline_error": (
            actual - baseline
        ).abs().to_numpy(),

        "rf_error": (
            actual - predicted_sales
        ).abs().to_numpy()
    })

    # Calculate MAE per store
    report = errors.groupby("store_nbr").agg(
        baseline_mae=("baseline_error", "mean"),
        rf_mae=("rf_error", "mean")
    )

    report["improvement_pct"] = (
        (report["baseline_mae"] - report["rf_mae"])
        / report["baseline_mae"].replace(0, float("nan"))
    ) * 100

    report["rf_better"] = (
        report["rf_mae"] < report["baseline_mae"]
    )

    return report


def package_business_model(
    model,
    X_train,
    prepared_data,
    validation_results
):
    """
    Package a trained business-specific model
    with the information needed for future use.
    """

    training_records = prepared_data.loc[X_train.index]

    # Confirm model features match training features
    if model.n_features_in_ != X_train.shape[1]:
        raise ValueError("Model feature count mismatch.")

    if list(model.feature_names_in_) != X_train.columns.tolist():
        raise ValueError("Model feature names do not match.")

    families = training_records["family"].unique()

    if len(families) != 1:
        raise ValueError("Model must contain one product family.")

    package = {
        "model": model,

        "features": X_train.columns.tolist(),

        "store_numbers": sorted(
            training_records["store_nbr"].astype(int).unique().tolist()
        ),

        "family": families[0],

        "forecast_method": "weekly_baseline_plus_predicted_change",

        "required_history_days": 14,

        "training_start_date": str(
            training_records["date"].min().date()
        ),

        "training_end_date": str(
            training_records["date"].max().date()
        ),

        "training_records": len(X_train),

        "validation_baseline_mae": float(
            validation_results["baseline_mae"]
        ),

        "validation_rf_mae": float(
            validation_results["rf_mae"]
        ),

        "validation_improvement_pct": float(
            validation_results["improvement_pct"]
        ),

        "deployment_status": "experimental"
    }

    return package
