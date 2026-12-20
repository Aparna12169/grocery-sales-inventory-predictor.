
import numpy as np
import pandas as pd

from business_training import (
    prepare_business_training_data,
    create_business_model_inputs,
    split_business_data_by_date,
    train_business_random_forest
)


def backtest_store_horizons(
    evaluation_package,
    store_data,
    test_start,
    forecast_function
):

    group = store_data.copy()
    group["date"] = pd.to_datetime(group["date"])
    group = group.sort_values("date")

    if group["store_nbr"].nunique() != 1:
        raise ValueError("Select exactly one store for evaluation.")

    horizons = [1, 7, 14, 30]

    errors = {
        h: {"ai": [], "baseline": []}
        for h in horizons
    }

    test_start = pd.Timestamp(test_start)

    starts = pd.date_range(
        test_start,
        group["date"].max() - pd.Timedelta(days=29),
        freq="30D"
    )

    complete = 0
    skipped = 0

    for start in starts:

        history = group.loc[group["date"] < start].copy()

        actual = group.loc[
            (group["date"] >= start)
            & (group["date"] < start + pd.Timedelta(days=30))
        ].copy()

        if (
            len(history) < 14
            or len(actual) != 30
            or history["date"].max() != start - pd.Timedelta(days=1)
        ):
            skipped += 1
            continue

        promotions = int(history["onpromotion"].iloc[-1])

        predicted, problems = forecast_function(
            evaluation_package,
            history,
            promotions,
            horizon=30
        )

        if len(predicted) != 30 or problems:
            skipped += 1
            continue

        predicted = predicted.sort_values("forecast_date")
        actual = actual.sort_values("date")

        if not np.array_equal(
            pd.to_datetime(predicted["forecast_date"]).to_numpy(),
            actual["date"].to_numpy()
        ):
            skipped += 1
            continue

        observed = actual["sales"].to_numpy()
        ai = predicted["rf_predicted_sales"].to_numpy()

        baseline = np.resize(
            history["sales"].tail(7).to_numpy(),
            30
        )

        for h in horizons:

            errors[h]["ai"].extend(
                np.abs(observed[:h] - ai[:h])
            )

            errors[h]["baseline"].extend(
                np.abs(observed[:h] - baseline[:h])
            )

        complete += 1

    rows = []

    if complete:

        for h in horizons:

            ai_mae = float(np.mean(errors[h]["ai"]))
            baseline_mae = float(np.mean(errors[h]["baseline"]))

            improvement = (
                100 * (baseline_mae - ai_mae) / baseline_mae
                if baseline_mae > 0 else np.nan
            )

            rows.append({
                "horizon_days": h,
                "ai_mae": ai_mae,
                "baseline_mae": baseline_mae,
                "test_predictions": len(errors[h]["ai"]),
                "improvement_pct": improvement
            })

    return {
        "summary": pd.DataFrame(rows),
        "absolute_errors": {
            h: errors[h]["ai"] for h in horizons
        },
        "complete_windows": complete,
        "skipped_windows": skipped,
        "test_start": test_start.date().isoformat()
    }


def evaluate_store_horizons(
    family_data,
    trained_stores,
    selected_store,
    forecast_function
):

    history = family_data.loc[
        family_data["store_nbr"].isin(trained_stores)
    ].copy()

    history["date"] = pd.to_datetime(history["date"])

    prepared = prepare_business_training_data(history)

    X, y = create_business_model_inputs(prepared)

    split = split_business_data_by_date(prepared, X, y)

    # Train only on the original training partition.
    model = train_business_random_forest(
        split["X_train"],
        split["y_train"]
    )

    package = {
        "model": model,
        "features": X.columns.tolist(),
        "store_numbers": list(trained_stores),
        "family": history["family"].iloc[0]
    }

    store_data = history.loc[
        history["store_nbr"] == selected_store
    ].copy()

    test_result = backtest_store_horizons(
        package,
        store_data,
        split["test_start"],
        forecast_function
    )

    calibration_data = store_data.loc[
        store_data["date"] < split["test_start"]
    ].copy()

    calibration_result = backtest_store_horizons(
        package,
        calibration_data,
        split["validation_start"],
        forecast_function
    )

    return attach_uncertainty_ranges(
        test_result,
        calibration_result
    )



def attach_uncertainty_ranges(test_result, calibration_result):

    result = dict(test_result)

    summary = test_result["summary"].copy()

    margins = []
    coverage_values = []
    calibration_counts = []

    for horizon in summary.get("horizon_days", []):

        calibration_errors = np.asarray(
            calibration_result["absolute_errors"].get(horizon, []),
            dtype=float
        )

        test_errors = np.asarray(
            test_result["absolute_errors"].get(horizon, []),
            dtype=float
        )

        calibration_counts.append(len(calibration_errors))

        if (
            calibration_result["complete_windows"] >= 5
            and len(calibration_errors) >= 5
            and len(test_errors) > 0
        ):

            margin = float(np.quantile(
                calibration_errors,
                0.90,
                method="higher"
            ))

            coverage = float(
                (test_errors <= margin).mean() * 100
            )

        else:

            margin = np.nan
            coverage = np.nan

        margins.append(margin)
        coverage_values.append(coverage)

    summary["range_margin_units"] = margins
    summary["calibration_predictions"] = calibration_counts
    summary["test_coverage_pct"] = coverage_values

    result["summary"] = summary

    result["calibration_windows"] = (
        calibration_result["complete_windows"]
    )

    return result
