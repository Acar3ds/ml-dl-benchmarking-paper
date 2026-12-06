# src/benchmark_utils.py
import random
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42


def set_global_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_traffic_dataset(
    df: pd.DataFrame,
    weekdays_only: bool = False,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
):
    """
    Construye features cíclicas, lags (t-1, t-2, t-3, t-24) y estadísticas móviles (3h y 6h),
    aplicando una partición cronológica estricta 70% Train / 15% Val / 15% Test.
    """
    data = df.copy()
    if weekdays_only and "day_type" in data.columns:
        data = data[data["day_type"] == "weekday"].copy()

    df_hourly = (
        data.groupby(["date", "hour", "weekday_number"])
        .size()
        .reset_index(name="vehicles_per_hour")
    )
    df_hourly["date"] = pd.to_datetime(df_hourly["date"])
    df_hourly["datetime"] = df_hourly["date"] + pd.to_timedelta(df_hourly["hour"], unit="h")
    df_hourly = df_hourly.sort_values("datetime").reset_index(drop=True)

    # 1.1 Codificación cíclica temporal
    h = df_hourly["hour"]
    dow = df_hourly["weekday_number"]
    df_hourly["sin_hour"] = np.sin(2 * np.pi * h / 24)
    df_hourly["cos_hour"] = np.cos(2 * np.pi * h / 24)
    df_hourly["sin_dow"] = np.sin(2 * np.pi * dow / 7)
    df_hourly["cos_dow"] = np.cos(2 * np.pi * dow / 7)

    # 1.2 Lags y estadísticas móviles (calculados sobre el target desplazado para evitar fuga)
    target_col = df_hourly["vehicles_per_hour"]
    for lag in [1, 2, 3, 24]:
        df_hourly[f"lag_{lag}"] = target_col.shift(lag)

    # Usamos shift(1) antes de rolling() para que la ventana de t no incluya el valor real de t
    shifted_target = target_col.shift(1)
    for win in [3, 6]:
        df_hourly[f"roll_mean_{win}"] = shifted_target.rolling(window=win).mean()
        df_hourly[f"roll_std_{win}"] = shifted_target.rolling(window=win).std()

    # Eliminar las primeras 24 filas con NaN generadas por los lags
    df_hourly = df_hourly.dropna().reset_index(drop=True)

    feature_names = [
        "sin_hour", "cos_hour", "sin_dow", "cos_dow",
        "lag_1", "lag_2", "lag_3", "lag_24",
        "roll_mean_3", "roll_std_3", "roll_mean_6", "roll_std_6",
    ]

    X = df_hourly[feature_names].values.astype(np.float32)
    y = df_hourly["vehicles_per_hour"].values.astype(np.float32)
    timestamps = pd.DatetimeIndex(df_hourly["datetime"])

    # 1.3 Corte cronológico estricto 70 / 15 / 15
    n = len(X)
    train_end = int(train_ratio * n)
    val_end = int((train_ratio + val_ratio) * n)

    return {
        "X_train": X[:train_end],
        "y_train": y[:train_end],
        "ts_train": timestamps[:train_end],
        "X_val": X[train_end:val_end],
        "y_val": y[train_end:val_end],
        "ts_val": timestamps[train_end:val_end],
        "X_test": X[val_end:],
        "y_test": y[val_end:],
        "ts_test": timestamps[val_end:],
        "feature_names": feature_names,
    }


def create_sequences(X: np.ndarray, y: np.ndarray, seq_length: int = 12):
    """
    Transforma matrices 2D en tensores 3D (samples, seq_length, num_features)
    para modelos recurrentes (LSTM / BiLSTM).
    """
    Xs, ys = [], []
    for i in range(len(X) - seq_length):
        Xs.append(X[i : i + seq_length])
        ys.append(y[i + seq_length])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def calcular_metricas_regresion(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calcula las 7 métricas especificadas para evaluación de regresión en el paper.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if np.any(mask) else np.nan

    if np.std(y_true) > 0 and np.std(y_pred) > 0:
        r_pearson = np.corrcoef(y_true, y_pred)[0, 1]
    else:
        r_pearson = np.nan

    denom_rae = np.sum(np.abs(y_true - np.mean(y_true)))
    rae = (np.sum(np.abs(y_true - y_pred)) / denom_rae * 100) if denom_rae > 0 else np.nan

    denom_rrse = np.sum((y_true - np.mean(y_true)) ** 2)
    rrse = np.sqrt(np.sum((y_true - y_pred) ** 2) / denom_rrse) * 100 if denom_rrse > 0 else np.nan

    return {
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4),
        "R2": round(float(r2), 4),
        "MAPE (%)": round(float(mape), 2),
        "Pearson_R": round(float(r_pearson), 4),
        "RAE (%)": round(float(rae), 2),
        "RRSE (%)": round(float(rrse), 2),
    }