import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional


class MissingColumnError(Exception):
    """Raised when a required column is missing from the DataFrame."""
    pass


def _parse_single_json(json_file: Path) -> list:
    """Lee un archivo JSON individual y extrae los timestamps crudos."""
    records = []
    try:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = data if isinstance(data, list) else [data]
        for item in items:
            if isinstance(item, dict) and "frame_timestamp" in item:
                records.append(item["frame_timestamp"])
    except Exception as e:
        print(f"Error processing {json_file}: {e}")
    return records


def load_data(
    raw_data_dir: str = "data/raw/",
    cache_parquet: str = "data/processed/raw_events.parquet",
    force_reload: bool = False,
    max_workers: int = 16,
) -> pd.DataFrame:
    """
    Lee los archivos JSON de raw_data_dir en paralelo, convierte frame_timestamp
    a hora local (America/Mexico_City) y guarda un caché en Parquet para futuras
    ejecuciones instantáneas.
    """
    cache_path = Path(cache_parquet)
    if cache_path.exists() and not force_reload:
        print(f"[data_loader] Cargando caché rápido desde {cache_path}...")
        return pd.read_parquet(cache_path)

    json_files = sorted(Path(raw_data_dir).glob("*.json"))
    total_files = len(json_files)
    print(f"[data_loader] Leyendo {total_files:,} archivos JSON en paralelo...")

    raw_timestamps = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for i, batch in enumerate(executor.map(_parse_single_json, json_files, chunksize=500), start=1):
            raw_timestamps.extend(batch)
            if i % 10000 == 0 or i == total_files:
                print(f"  Progreso: {i:,} / {total_files:,} ({i / total_files * 100:.1f}%)")

    monterrey_tz = ZoneInfo("America/Mexico_City")
    all_data = []

    for idx, timestamp_value in enumerate(raw_timestamps, start=1):
        epoch = float(timestamp_value)
        if epoch > 1e12:
            epoch /= 1000.0

        dt_utc = datetime.fromtimestamp(epoch, tz=timezone.utc)
        dt_local = dt_utc.astimezone(monterrey_tz)
        weekday_number = dt_local.weekday()  # Monday=0, Sunday=6
        day_type = "weekend" if weekday_number >= 5 else "weekday"

        all_data.append({
            "counter": idx,
            "date": dt_local.date().isoformat(),
            "hour": dt_local.hour,
            "minute": dt_local.minute,
            "day_type": day_type,
            "weekday_number": weekday_number,
        })

    df = pd.DataFrame(all_data)

    if not df.empty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, engine="pyarrow", compression="snappy", index=False)
        print(f"[data_loader] Caché guardado en {cache_path} ({len(df):,} registros).")

    return df


def clean_data(
    df: pd.DataFrame,
    output_file: Optional[str] = "data/processed/clean_df.parquet",
    iqr_multiplier: float = 1.5,
    drop_weekends: bool = False,
    fill_gaps: bool = False,
    gap_freq: str = "15min",
) -> pd.DataFrame:
    """
    Limpia el DataFrame (manejo de NaN, rangos físicos y outliers por IQR)
    y guarda el resultado en Parquet (o CSV si la extensión es .csv).
    """
    assert isinstance(df, pd.DataFrame), "Input must be a pandas DataFrame"
    if df.empty:
        raise AssertionError("Input DataFrame is empty")

    required = ["date", "hour", "minute"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise MissingColumnError(f"Missing required columns: {missing}")

    df_clean = df.copy()

    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    object_cols = df_clean.select_dtypes(include=["object", "category"]).columns.tolist()

    df_clean = df_clean[~df_clean["date"].isna()]

    for col in numeric_cols:
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    for col in object_cols:
        if df_clean[col].isna().any():
            try:
                mode = df_clean[col].mode().iloc[0]
                df_clean[col] = df_clean[col].fillna(mode)
            except Exception:
                df_clean[col] = df_clean[col].fillna("")

    if "hour" in df_clean.columns:
        df_clean["hour"] = df_clean["hour"].clip(0, 23).astype(int)
    if "minute" in df_clean.columns:
        df_clean["minute"] = df_clean["minute"].clip(0, 59).astype(int)
    if "weekday_number" in df_clean.columns:
        df_clean["weekday_number"] = df_clean["weekday_number"].clip(0, 6).astype(int)
    if "counter" in df_clean.columns:
        df_clean["counter"] = df_clean["counter"].clip(lower=1).astype(int)

    if numeric_cols:
        mask = pd.Series(True, index=df_clean.index)
        for col in numeric_cols:
            q1 = df_clean[col].quantile(0.25)
            q3 = df_clean[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - iqr_multiplier * iqr
            upper = q3 + iqr_multiplier * iqr
            mask &= df_clean[col].between(lower, upper)
        df_clean = df_clean[mask]

    df_clean = df_clean.reset_index(drop=True)

    if drop_weekends and "day_type" in df_clean.columns:
        df_clean = df_clean[df_clean["day_type"] == "weekday"]

    if fill_gaps:
        df_clean["datetime"] = (
            pd.to_datetime(df_clean["date"])
            + pd.to_timedelta(df_clean["hour"], unit="h")
            + pd.to_timedelta(df_clean["minute"], unit="m")
        )
        s = df_clean.set_index("datetime").groupby(pd.Grouper(freq=gap_freq)).size()
        if not s.empty:
            full_idx = pd.date_range(start=s.index.min(), end=s.index.max(), freq=gap_freq)
            s = s.reindex(full_idx, fill_value=0)

        filled = pd.DataFrame({"datetime": s.index, "volume": s.values})
        filled["date"] = filled["datetime"].dt.date.astype(str)
        filled["hour"] = filled["datetime"].dt.hour
        filled["minute"] = filled["datetime"].dt.minute
        filled["weekday_number"] = filled["datetime"].dt.weekday
        filled["day_type"] = np.where(filled["weekday_number"] >= 5, "weekend", "weekday")
        filled["counter"] = 0
        df_clean = filled[["counter", "date", "hour", "minute", "day_type", "weekday_number", "volume", "datetime"]]

    if output_file:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if output_path.suffix == ".parquet":
                df_clean.to_parquet(output_path, engine="pyarrow", compression="snappy", index=False)
            else:
                df_clean.to_csv(output_path, index=False)
            print(f"[data_loader] Datos limpios guardados en {output_path}")
        except Exception as e:
            print(f"Failed to write cleaned data to {output_path}: {e}")

    return df_clean