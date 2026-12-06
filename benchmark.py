# benchmark.py
import os
from datetime import datetime
import numpy as np
import pandas as pd

from src import data_loader
from src.benchmark_utils import set_global_seed, prepare_traffic_dataset
from src.ml_models import run_ml_benchmark
from src.dl_model import run_dl_benchmark
from src.viz import generate_paper_figures

RESULTS_DIR = "results"
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
PREDS_DIR = os.path.join(RESULTS_DIR, "predictions")
os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(PREDS_DIR, exist_ok=True)


def main():
    set_global_seed(42)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"============================================================")
    print(f" INICIANDO BENCHMARKING ML vs DL [Run ID: {run_id}]")
    print(f"============================================================\n")

    # 1. Cargar y limpiar datos
    df = data_loader.load_data()
    df = data_loader.clean_data(df, drop_weekends=False)

    # 2. Preparar dataset unificado (Todos los días de la semana, corte 70/15/15)
    dataset = prepare_traffic_dataset(df, weekdays_only=False, train_ratio=0.70, val_ratio=0.15)
    print(f"Muestras horarias totales : {len(dataset['X_train']) + len(dataset['X_val']) + len(dataset['X_test'])}")
    print(f"Train (70%) : {len(dataset['X_train'])} | Val (15%) : {len(dataset['X_val'])} | Test (15%) : {len(dataset['X_test'])}")
    print(f"Features ({len(dataset['feature_names'])}) : {dataset['feature_names']}\n")

    # 3. Ejecutar modelos de Machine Learning
    df_ml, preds_ml = run_ml_benchmark(dataset)

    # 4. Ejecutar modelos de Deep Learning e Híbridos
    print()
    df_dl, preds_dl, histories = run_dl_benchmark(dataset, seq_length=12)

    # 5. Consolidar tabla comparativa ordenada por RMSE en Test
    df_all = pd.concat([df_ml, df_dl], ignore_index=True).sort_values(by="RMSE", ascending=True)

    csv_path = os.path.join(METRICS_DIR, f"benchmark_{run_id}.csv")
    latest_path = os.path.join(METRICS_DIR, "latest_benchmark.csv")
    df_all.to_csv(csv_path, index=False)
    df_all.to_csv(latest_path, index=False)

    # 6. Guardar predicciones y timestamps para gráficas del paper
    all_preds = {
        "y_test": dataset["y_test"],
        "ts_test": dataset["ts_test"].astype(str).values,
        **{f"pred_{k}": v for k, v in preds_ml.items()},
        **{f"pred_{k}": v for k, v in preds_dl.items()},
    }
    np.savez(os.path.join(PREDS_DIR, f"predictions_{run_id}.npz"), **all_preds)
    np.savez(os.path.join(PREDS_DIR, "latest_predictions.npz"), **all_preds)

    print("\n============================================================")
    print(" TABLA FINAL DE RESULTADOS (Ordenada por RMSE en Test)")
    print("============================================================")
    print(df_all.to_string(index=False))
    print(f"\nArchivos guardados en:\n - {latest_path}\n - {os.path.join(PREDS_DIR, 'latest_predictions.npz')}")
    
    generate_paper_figures(metrics_csv=latest_path, preds_npz=os.path.join(PREDS_DIR, "latest_predictions.npz"), show=False)


if __name__ == "__main__":
    main()