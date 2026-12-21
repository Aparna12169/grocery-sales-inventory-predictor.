
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _features(values, date):

    angle = 2 * np.pi * date.dayofweek / 7

    return [
        float(values[-1]),
        float(values[-7]),
        float(np.mean(values[-7:])),
        float(np.sin(angle)),
        float(np.cos(angle))
    ]


def _predict(method, dates, values, horizon):

    values = list(map(float, values))

    if method == "weekly":

        return np.resize(
            np.asarray(values[-7:]),
            horizon
        )

    if method == "average":

        return np.repeat(
            np.mean(values[-7:]),
            horizon
        )

    if method in ("average_14", "average_28", "average_56"):
        days = int(method.split("_")[1])
        return np.repeat(np.mean(values[-days:]), horizon)

    if method in ("weekday_4", "weekday_8"):
        weeks = min(int(method.split("_")[1]), len(values) // 7)
        pattern = np.asarray(values[-7 * weeks:]).reshape(-1, 7).mean(axis=0)
        return np.resize(pattern, horizon)

    if method == "weighted_average":
        recent = np.asarray(values[-28:])
        weights = np.exp(np.linspace(-1.5, 0, len(recent)))
        return np.repeat(np.average(recent, weights=weights), horizon)

    if method == "seasonal_average_blend":
        return (0.5 * _predict("weekday_4", dates, values, horizon)
                + 0.5 * _predict("average_28", dates, values, horizon))

    if method == "ridge":

        X = [
            _features(values[:i], dates[i])
            for i in range(7, len(values))
        ]

        y = values[7:]

        model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0)
        )

        model.fit(X, y)

        predictions = []

        for day in range(1, horizon + 1):

            date = dates[-1] + pd.Timedelta(days=day)

            prediction = max(
                0.0,
                float(model.predict([
                    _features(values, date)
                ])[0])
            )

            predictions.append(prediction)
            values.append(prediction)

        return np.asarray(predictions)

    raise ValueError("Unknown forecast method.")


def adaptive_short_forecast(store_data, horizon=7, min_adaptive_days=28):

    if horizon not in [1, 7, 14, 30]:
        raise ValueError("Unsupported forecast duration.")

    data = store_data.copy()

    data["date"] = pd.to_datetime(data["date"]).dt.normalize()

    data = data.sort_values("date").reset_index(drop=True)

    if len(data) < 7:
        return pd.DataFrame(), "insufficient_history", {}

    breaks = np.flatnonzero(
        data["date"].diff().dt.days.to_numpy() != 1
    )

    recent = data.iloc[breaks[-1]:].copy()

    if len(recent) < 7:
        return pd.DataFrame(), "missing_dates", {}

    dates = list(recent["date"])

    values = recent["sales"].to_numpy(dtype=float)

    if not np.isfinite(values).all() or (values < 0).any():
        return pd.DataFrame(), "invalid_sales", {}

    history_days = len(values)

    selected = "weekly"

    errors = {}

    validation_windows = 0

    if history_days >= min_adaptive_days:

        candidates = ["weekly", "average"]

        if history_days >= 42:
            candidates.append("ridge")

        starts = [
            history_days - 21,
            history_days - 14,
            history_days - 7
        ]

        validation_windows = len(starts)

        for method in candidates:

            absolute_errors = []

            for start in starts:

                predicted = _predict(
                    method,
                    dates[:start],
                    values[:start],
                    7
                )

                actual = values[start:start+7]

                absolute_errors.extend(
                    np.abs(actual - predicted)
                )

            errors[method] = float(
                np.mean(absolute_errors)
            )

        best = min(errors, key=errors.get)

        # Require at least 5% error reduction to switch methods.
        if (
            errors["weekly"] > 0
            and errors[best] <= 0.95 * errors["weekly"]
        ):
            selected = best

        # Keep the original method unless a lightweight alternative improves
        # the same chronological validation score by at least another 5%.
        # More complex seasonal averages are intended for regular weekly demand.
        # Preserve the existing behavior on intermittent or irregular series.
        left, right = values[:-7], values[7:]
        weekly_correlation = (
            float(np.corrcoef(left, right)[0, 1])
            if len(left) >= 7 and np.std(left) > 0 and np.std(right) > 0
            else 0.0
        )
        stable_weekly_demand = (
            np.mean(values > 0) >= 0.75 and weekly_correlation >= 0.5
        )
        if history_days >= 42 and stable_weekly_demand:
            original_selected = selected
            alternatives = [
                "average_14", "average_28", "average_56",
                "weekday_4", "weekday_8", "weighted_average",
                "seasonal_average_blend",
            ]
            for method in alternatives:
                absolute_errors = []
                for start in starts:
                    predicted = _predict(method, dates[:start], values[:start], 7)
                    absolute_errors.extend(np.abs(values[start:start + 7] - predicted))
                errors[method] = float(np.mean(absolute_errors))
            candidate = min(alternatives, key=errors.get)
            if errors[original_selected] > 0 and errors[candidate] <= 0.95 * errors[original_selected]:
                selected = candidate

    predictions = _predict(
        selected,
        dates,
        values,
        horizon
    )

    result = pd.DataFrame({
        "forecast_date": pd.date_range(
            dates[-1] + pd.Timedelta(days=1),
            periods=horizon
        ),
        "estimated_sales": predictions
    })

    # Maintain the established multilingual UI labels. The specific variant
    # is included separately for diagnostics.
    label = ("average" if selected.startswith("average_") or selected == "weighted_average"
             else "weekly" if selected.startswith("weekday_") or selected == "seasonal_average_blend"
             else selected)
    reported_errors = dict(errors)
    if selected in errors:
        reported_errors[label] = errors[selected]
    information = {
        "method": label,
        "method_variant": selected,
        "history_days": history_days,
        "validation_windows": validation_windows,
        "validation_errors": reported_errors
    }

    return result, None, information

