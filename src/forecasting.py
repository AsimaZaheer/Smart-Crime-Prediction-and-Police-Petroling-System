import numpy as np
import pandas as pd

try:
    from statsmodels.tsa.arima.model import ARIMA
except Exception:  # pragma: no cover
    ARIMA = None

try:
    from prophet import Prophet
except Exception:  # pragma: no cover
    Prophet = None

try:
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.models import Sequential
    _TENSORFLOW_AVAILABLE = True
except Exception:  # pragma: no cover
    _TENSORFLOW_AVAILABLE = False


def build_forecasts(df):
    hourly_series = (
        df.set_index("DateTime")
        .resample("h")
        .size()
        .tail(24 * 14)
        .asfreq("h", fill_value=0)
    )
    daily_series = (
        df.set_index("DateTime")
        .resample("D")
        .size()
        .tail(180)
        .asfreq("D", fill_value=0)
    )

    next_24_hours = _build_multi_model_forecast(
        hourly_series,
        periods=24,
        frequency="h",
        arima_order=(2, 0, 1),
        lstm_window=24,
    )
    next_week = _build_multi_model_forecast(
        daily_series,
        periods=7,
        frequency="D",
        arima_order=(2, 1, 1),
        lstm_window=14,
    )

    active_methods = [
        name
        for name in ("arima", "prophet", "lstm")
        if next_24_hours.get(name) is not None
    ]

    return {
        "next_24_hours": next_24_hours,
        "next_week": next_week,
        "method": " + ".join(method.upper() for method in active_methods) or "Moving Average Fallback",
        "active_methods": active_methods,
    }


def _build_multi_model_forecast(series, periods, frequency, arima_order, lstm_window):
    forecasts = {
        "arima": _forecast_arima(series, periods, frequency, arima_order),
        "prophet": _forecast_prophet(series, periods, frequency),
        "lstm": _forecast_lstm(series, periods, frequency, lstm_window),
    }

    ensemble_values = []
    for index in range(periods):
        values = [
            forecasts[method]["predicted_crimes"].iloc[index]
            for method in forecasts
            if forecasts[method] is not None
        ]
        ensemble_values.append(round(float(np.mean(values)), 2) if values else 0.0)

    future_index = _future_index(series, periods, frequency)
    forecasts["ensemble"] = pd.DataFrame(
        {"timestamp": future_index, "predicted_crimes": ensemble_values}
    )
    return forecasts


def _future_index(series, periods, frequency):
    return pd.date_range(
        start=series.index[-1] + pd.tseries.frequencies.to_offset(frequency),
        periods=periods,
        freq=frequency,
    )


def _forecast_arima(series, periods, frequency, model_order):
    clean_series = series.astype(float)
    future_index = _future_index(clean_series, periods, frequency)

    if ARIMA is not None and len(clean_series) > max(12, periods):
        try:
            model = ARIMA(clean_series, order=model_order)
            fitted = model.fit()
            forecast_values = fitted.forecast(steps=periods)
            predicted = [max(0, round(value, 2)) for value in forecast_values.tolist()]
            return pd.DataFrame({"timestamp": future_index, "predicted_crimes": predicted})
        except Exception:
            pass

    return _moving_average_forecast(clean_series, periods, frequency)


def _forecast_prophet(series, periods, frequency):
    clean_series = series.astype(float).reset_index()
    clean_series.columns = ["ds", "y"]
    future_index = _future_index(series.astype(float), periods, frequency)

    if Prophet is not None and len(clean_series) >= max(14, periods + 2):
        try:
            model = Prophet(
                daily_seasonality=frequency == "D",
                weekly_seasonality=frequency == "h",
                yearly_seasonality=False,
            )
            model.fit(clean_series)
            future = model.make_future_dataframe(periods=periods, freq=frequency)
            forecast = model.predict(future).tail(periods)
            predicted = [max(0, round(value, 2)) for value in forecast["yhat"].tolist()]
            return pd.DataFrame({"timestamp": future_index, "predicted_crimes": predicted})
        except Exception:
            pass

    return _moving_average_forecast(series.astype(float), periods, frequency)


def _forecast_lstm(series, periods, frequency, window):
    clean_series = series.astype(float)
    future_index = _future_index(clean_series, periods, frequency)

    if not _TENSORFLOW_AVAILABLE or len(clean_series) <= window + periods:
        return _moving_average_forecast(clean_series, periods, frequency)

    try:
        values = clean_series.values.reshape(-1, 1)
        scaled, min_value, max_value = _min_max_scale(values)
        x_train, y_train = _build_lstm_sequences(scaled, window)
        if len(x_train) < 8:
            return _moving_average_forecast(clean_series, periods, frequency)

        model = Sequential(
            [
                LSTM(32, input_shape=(window, 1)),
                Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse")
        model.fit(x_train, y_train, epochs=12, batch_size=16, verbose=0)

        sequence = scaled[-window:].reshape(1, window, 1)
        predicted_scaled = []
        for _ in range(periods):
            next_value = model.predict(sequence, verbose=0)[0][0]
            predicted_scaled.append(float(next_value))
            sequence = np.append(sequence[:, 1:, :], [[[next_value]]], axis=1)

        predicted = [
            max(0, round(_inverse_min_max(value, min_value, max_value), 2))
            for value in predicted_scaled
        ]
        return pd.DataFrame({"timestamp": future_index, "predicted_crimes": predicted})
    except Exception:
        return _moving_average_forecast(clean_series, periods, frequency)


def _moving_average_forecast(series, periods, frequency):
    future_index = _future_index(series, periods, frequency)
    window = min(24 if frequency == "h" else 7, len(series))
    baseline = float(series.tail(window).mean()) if window else 0.0
    predicted = [round(max(0, baseline), 2)] * periods
    return pd.DataFrame({"timestamp": future_index, "predicted_crimes": predicted})


def _min_max_scale(values):
    min_value = float(values.min())
    max_value = float(values.max())
    if max_value - min_value == 0:
        return np.zeros_like(values), min_value, max_value + 1
    scaled = (values - min_value) / (max_value - min_value)
    return scaled, min_value, max_value


def _inverse_min_max(value, min_value, max_value):
    return value * (max_value - min_value) + min_value


def _build_lstm_sequences(values, window):
    x_train, y_train = [], []
    for index in range(window, len(values)):
        x_train.append(values[index - window : index])
        y_train.append(values[index])
    return np.array(x_train), np.array(y_train)
