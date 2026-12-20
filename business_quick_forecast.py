
import numpy as np
import pandas as pd


def quick_weekly_forecast(store_data, horizon=7):

    if horizon not in [1, 7, 14, 30]:
        raise ValueError("Unsupported forecast duration.")

    data = store_data.copy()

    data["date"] = pd.to_datetime(data["date"]).dt.normalize()

    data = data.sort_values("date")

    if len(data) < 7:
        return pd.DataFrame(), "insufficient_history"

    recent = data.tail(7)

    last_date = recent["date"].iloc[-1]

    expected_dates = pd.date_range(
        end=last_date,
        periods=7,
        freq="D"
    )

    if not np.array_equal(
        recent["date"].to_numpy(),
        expected_dates.to_numpy()
    ):
        return pd.DataFrame(), "missing_dates"

    recent_sales = recent["sales"].to_numpy(dtype=float)

    if (
        not np.isfinite(recent_sales).all()
        or (recent_sales < 0).any()
    ):
        return pd.DataFrame(), "invalid_sales"

    predictions = np.resize(
        recent_sales,
        horizon
    )

    result = pd.DataFrame({
        "forecast_date": pd.date_range(
            last_date + pd.Timedelta(days=1),
            periods=horizon
        ),
        "estimated_sales": predictions
    })

    return result, None

