# src/ml_models.py
import time
import warnings
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from src.benchmark_utils import calcular_metricas_regresion, SEED

warnings.filterwarnings("ignore")


def get_ml_models() -> dict:
    """
    Construye el catálogo de modelos de Machine Learning definidos en la especificación.
    """
    models = {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Polynomial Regression (d=2)": Pipeline([
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("model", Ridge(alpha=1.0)),  # Ridge evita explosión numérica con 12 features polinomiales
        ]),
        "Polynomial Regression (d=3)": Pipeline([
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=3, include_bias=False)),
            ("model", Ridge(alpha=10.0)),
        ]),
        "k-NN (PURP)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsRegressor(n_neighbors=7, weights="distance", metric="minkowski", p=2)),
        ]),
        "SVR (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale")),
        ]),
        "REPTree Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("model", BaggingRegressor(
                estimator=DecisionTreeRegressor(
                    max_depth=12,
                    min_samples_split=4,
                    ccp_alpha=0.01,  # Reduced Error Pruning (cost-complexity pruning)
                    random_state=SEED,
                ),
                n_estimators=100,
                random_state=SEED,
                n_jobs=-1,
            )),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                max_features=0.8,
                random_state=SEED,
                n_jobs=-1,
            )),
        ]),
    }

    if HAS_XGB:
        models["XGBoost"] = Pipeline([
            ("scaler", StandardScaler()),
            ("model", XGBRegressor(
                n_estimators=300,
                learning_rate=0.03,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=SEED,
                n_jobs=-1,
            )),
        ])
    else:
        print("[ML] Aviso: xgboost no está instalado. Ejecuta 'pip install xgboost' para incluirlo.")

    return models


def run_ml_benchmark(dataset: dict) -> tuple[pd.DataFrame, dict]:
    """
    Entrena y evalúa todos los modelos clásicos sobre el mismo split 70/15/15.
    """
    X_train, y_train = dataset["X_train"], dataset["y_train"]
    X_val, y_val = dataset["X_val"], dataset["y_val"]
    X_test, y_test = dataset["X_test"], dataset["y_test"]

    models = get_ml_models()
    results = []
    predictions = {}

    for name, pipeline in models.items():
        print(f"[ML] Entrenando {name}...")
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        # Evaluación en validación y prueba (con recorte físico >= 0 vehículos)
        t_inf0 = time.perf_counter()
        y_pred_test = np.clip(pipeline.predict(X_test), 0, None)
        inf_time_ms = ((time.perf_counter() - t_inf0) / len(X_test)) * 1000

        y_pred_val = np.clip(pipeline.predict(X_val), 0, None)

        val_metrics = calcular_metricas_regresion(y_val, y_pred_val)
        test_metrics = calcular_metricas_regresion(y_test, y_pred_test)

        predictions[name] = y_pred_test

        row = {
            "Paradigm": "ML",
            "Model": name,
            "Val_RMSE": val_metrics["RMSE"],
            **test_metrics,
            "Train_Time_s": round(train_time, 4),
            "Inf_ms_sample": round(inf_time_ms, 4),
            "Num_Params": "N/A",
        }
        results.append(row)
        print(f"     -> Test RMSE: {test_metrics['RMSE']} | R2: {test_metrics['R2']} | MAPE: {test_metrics['MAPE (%)']}%")

    return pd.DataFrame(results), predictions