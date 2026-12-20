
from business_training import (
    check_business_training_history,
    align_business_daily_calendar,
    prepare_business_training_data,
    create_business_model_inputs,
    split_business_data_by_date,
    train_business_random_forest,
    evaluate_business_model,
    evaluate_business_model_by_store
)


def train_multiple_families(data, selected_families, selected_stores=None):

    trained_packages = {}
    skipped_families = {}

    for family in dict.fromkeys(selected_families):

        try:
            # Get this product category's sales
            family_data = data.loc[
                data["family"] == family
            ].copy()

            if family_data.empty:
                raise ValueError("No sales records found.")

            # Detect all stores with sufficient history
            readiness = check_business_training_history(
                family_data
            )

            eligible_stores = sorted(
                readiness.loc[
                    readiness["ready_for_training"],
                    "store_nbr"
                ].astype(int).tolist()
            )

            if selected_stores is not None:
                chosen_stores = {
                    int(store) for store in selected_stores
                }

                eligible_stores = [
                    store for store in eligible_stores
                    if store in chosen_stores
                ]

            if not eligible_stores:
                raise ValueError(
                    "No stores have enough training history."
                )

            selected_data = family_data.loc[
                family_data["store_nbr"].isin(
                    eligible_stores
                )
            ].copy()

            # Check missing calendar records
            aligned = align_business_daily_calendar(
                selected_data
            )

            if aligned["sales"].isna().mean() > 0.05:
                raise ValueError(
                    "Too many missing sales dates."
                )

            # Prepare model inputs
            prepared = prepare_business_training_data(
                selected_data
            )

            counts = prepared.groupby(
                "store_nbr"
            ).size().reindex(
                eligible_stores, fill_value=0
            )

            if (counts < 180).any():
                raise ValueError(
                    "Insufficient usable sales history."
                )

            X, y = create_business_model_inputs(
                prepared
            )

            split = split_business_data_by_date(
                prepared, X, y
            )

            # Check chronological training and validation
            train_counts = prepared.loc[
                split["X_train"].index
            ].groupby("store_nbr").size().reindex(
                eligible_stores, fill_value=0
            )

            val_counts = prepared.loc[
                split["X_val"].index
            ].groupby("store_nbr").size().reindex(
                eligible_stores, fill_value=0
            )

            if (
                (train_counts < 150).any()
                or (val_counts < 30).any()
            ):
                raise ValueError(
                    "Insufficient training or validation records."
                )

            # Train and evaluate using historical periods
            validation_model = train_business_random_forest(
                split["X_train"],
                split["y_train"]
            )

            metrics = evaluate_business_model(
                validation_model,
                split["X_val"],
                split["y_val"]
            )

            store_report = evaluate_business_model_by_store(
                validation_model,
                split["X_val"],
                split["y_val"],
                prepared
            )

            # Refit using available history for demo forecasts
            forecast_model = train_business_random_forest(
                X, y
            )

            trained_packages[family] = {
                "model": forecast_model,
                "features": X.columns.tolist(),
                "store_numbers": eligible_stores,
                "family": family,
                "training_end_date": (
                    prepared["date"].max().date().isoformat()
                ),
                "forecast_method":
                    "weekly_baseline_plus_predicted_change",
                "required_history_days": 14,
                "validation_metrics": metrics,
                "store_report": store_report,
                "deployment_status": "experimental"
            }

        except Exception as error:
            skipped_families[family] = str(error)

    return trained_packages, skipped_families
