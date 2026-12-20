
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

    information = {
        "method": selected,
        "history_days": history_days,
        "validation_windows": validation_windows,
        "validation_errors": errors
    }

    return result, None, information

