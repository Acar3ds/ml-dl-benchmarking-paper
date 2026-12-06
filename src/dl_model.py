# src/dl_model.py
import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

from src.benchmark_utils import calcular_metricas_regresion, create_sequences, SEED


# ==============================================================================
# ARQUITECTURAS DE DEEP LEARNING
# ==============================================================================

class TrafficMLP(nn.Module):
    """MLP Tabular: Dense(128) -> Dense(64) -> Dense(32) -> Dense(1)."""
    def __init__(self, input_features: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TrafficLSTM(nn.Module):
    """LSTM / BiLSTM Secuencial: LSTM(64) -> Dropout(0.2) -> (Bi)LSTM(32) -> Dense(16) -> Dense(1)."""
    def __init__(self, input_features: int, bidirectional: bool = False, dropout: float = 0.2):
        super().__init__()
        self.lstm1 = nn.LSTM(input_features, 64, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(64, 32, batch_first=True, bidirectional=bidirectional)
        out_dim = 64 if bidirectional else 32
        self.fc = nn.Sequential(
            nn.Linear(out_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm1(x)
        out = self.drop(out)
        out, _ = self.lstm2(out)
        last_step = out[:, -1, :]  # Último paso temporal de la ventana
        return self.fc(last_step)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ==============================================================================
# ENTRENAMIENTO CON EARLY STOPPING
# ==============================================================================

def _train_torch_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 120,
    lr: float = 0.001,
    patience: int = 10,
    device: torch.device = torch.device("cpu"),
) -> tuple[nn.Module, dict]:
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    wait = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * bx.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for vx, vy in val_loader:
                vx, vy = vx.to(device), vy.to(device)
                vpred = model(vx)
                val_loss += criterion(vpred, vy).item() * vx.size(0)
        val_loss /= len(val_loader.dataset)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_weights)
    return model, history


def _predict_torch(model: nn.Module, X_tensor: torch.Tensor, scaler_y: StandardScaler, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        preds_scaled = model(X_tensor.to(device)).cpu().numpy()
    preds = scaler_y.inverse_transform(preds_scaled).ravel()
    return np.clip(preds, 0, None)


# ==============================================================================
# PIPELINE DE BENCHMARKING DL
# ==============================================================================

def run_dl_benchmark(dataset: dict, seq_length: int = 12) -> tuple[pd.DataFrame, dict, dict]:
    """
    Entrena y evalúa MLP, LSTM, BiLSTM e Híbrido LSTM+RF sobre el split 70/15/15.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DL] Usando dispositivo: {device}")

    # Escaladores ajustados EXCLUSIVAMENTE en Train para evitar data leakage
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    X_tr = scaler_x.fit_transform(dataset["X_train"])
    X_va = scaler_x.transform(dataset["X_val"])
    X_te = scaler_x.transform(dataset["X_test"])

    y_tr = scaler_y.fit_transform(dataset["y_train"].reshape(-1, 1))
    y_va = scaler_y.transform(dataset["y_val"].reshape(-1, 1))

    y_val_orig = dataset["y_val"]
    y_test_orig = dataset["y_test"]

    results = []
    predictions = {}
    histories = {}

    # ------------------------------------------------------------------
    # 1. MLP Tabular (128 -> 64 -> 32)
    # ------------------------------------------------------------------
    print("[DL] Entrenando MLP (128-64-32)...")
    train_ds_mlp = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32))
    val_ds_mlp = TensorDataset(torch.tensor(X_va, dtype=torch.float32), torch.tensor(y_va, dtype=torch.float32))
    train_dl_mlp = DataLoader(train_ds_mlp, batch_size=32, shuffle=True)
    val_dl_mlp = DataLoader(val_ds_mlp, batch_size=32, shuffle=False)

    mlp = TrafficMLP(input_features=X_tr.shape[1], dropout=0.2)
    t0 = time.perf_counter()
    mlp, hist_mlp = _train_torch_model(mlp, train_dl_mlp, val_dl_mlp, epochs=120, lr=0.001, patience=10, device=device)
    train_time_mlp = time.perf_counter() - t0

    X_te_tensor = torch.tensor(X_te, dtype=torch.float32)
    t_inf0 = time.perf_counter()
    pred_test_mlp = _predict_torch(mlp, X_te_tensor, scaler_y, device)
    inf_ms_mlp = ((time.perf_counter() - t_inf0) / len(X_te)) * 1000

    pred_val_mlp = _predict_torch(mlp, torch.tensor(X_va, dtype=torch.float32), scaler_y, device)
    val_m = calcular_metricas_regresion(y_val_orig, pred_val_mlp)
    test_m = calcular_metricas_regresion(y_test_orig, pred_test_mlp)

    predictions["MLP (128-64-32)"] = pred_test_mlp
    histories["MLP (128-64-32)"] = hist_mlp
    results.append({
        "Paradigm": "DL",
        "Model": "MLP (128-64-32)",
        "Val_RMSE": val_m["RMSE"],
        **test_m,
        "Train_Time_s": round(train_time_mlp, 4),
        "Inf_ms_sample": round(inf_ms_mlp, 4),
        "Num_Params": count_parameters(mlp),
    })
    print(f"     -> Test RMSE: {test_m['RMSE']} | R2: {test_m['R2']} | MAPE: {test_m['MAPE (%)']}%")

    # ------------------------------------------------------------------
    # Preparar secuencias 3D para LSTM, BiLSTM e Híbrido
    # (Se toma el contexto previo de seq_length pasos para predecir cada punto de Val/Test)
    # ------------------------------------------------------------------
    X_all_scaled = np.vstack([X_tr, X_va, X_te])
    y_all_scaled = np.vstack([y_tr, y_va, scaler_y.transform(y_test_orig.reshape(-1, 1))])

    n_tr, n_va = len(X_tr), len(X_va)

    X_seq_tr, y_seq_tr = create_sequences(X_tr, y_tr, seq_length=seq_length)
    X_seq_va, _ = create_sequences(X_all_scaled[n_tr - seq_length : n_tr + n_va], y_all_scaled[n_tr - seq_length : n_tr + n_va], seq_length=seq_length)
    X_seq_te, _ = create_sequences(X_all_scaled[n_tr + n_va - seq_length :], y_all_scaled[n_tr + n_va - seq_length :], seq_length=seq_length)

    train_dl_seq = DataLoader(
        TensorDataset(torch.tensor(X_seq_tr), torch.tensor(y_seq_tr)),
        batch_size=32, shuffle=True
    )
    val_dl_seq = DataLoader(
        TensorDataset(torch.tensor(X_seq_va), torch.tensor(y_va)),
        batch_size=32, shuffle=False
    )

    trained_lstm_for_hybrid = None

    for model_name, is_bi in [("LSTM (64-32)", False), ("BiLSTM (64-32)", True)]:
        print(f"[DL] Entrenando {model_name} (seq_len={seq_length})...")
        net = TrafficLSTM(input_features=X_tr.shape[1], bidirectional=is_bi, dropout=0.2)
        t0 = time.perf_counter()
        net, hist = _train_torch_model(net, train_dl_seq, val_dl_seq, epochs=120, lr=0.001, patience=10, device=device)
        t_train = time.perf_counter() - t0

        X_seq_te_t = torch.tensor(X_seq_te)
        t_inf0 = time.perf_counter()
        pred_te = _predict_torch(net, X_seq_te_t, scaler_y, device)
        inf_ms = ((time.perf_counter() - t_inf0) / len(X_seq_te)) * 1000

        pred_va = _predict_torch(net, torch.tensor(X_seq_va), scaler_y, device)
        val_m = calcular_metricas_regresion(y_val_orig, pred_va)
        test_m = calcular_metricas_regresion(y_test_orig, pred_te)

        predictions[model_name] = pred_te
        histories[model_name] = hist
        results.append({
            "Paradigm": "DL",
            "Model": model_name,
            "Val_RMSE": val_m["RMSE"],
            **test_m,
            "Train_Time_s": round(t_train, 4),
            "Inf_ms_sample": round(inf_ms, 4),
            "Num_Params": count_parameters(net),
        })
        print(f"     -> Test RMSE: {test_m['RMSE']} | R2: {test_m['R2']} | MAPE: {test_m['MAPE (%)']}%")

        if not is_bi:
            trained_lstm_for_hybrid = net

    # ------------------------------------------------------------------
    # 3. Modelo Híbrido LSTM + Random Forest (TPC-LSTM-RF adaptado a regresión)
    # ------------------------------------------------------------------
    print("[DL/ML] Entrenando Híbrido LSTM + Random Forest...")
    t0 = time.perf_counter()
    # Predicciones de la LSTM sobre train (alineadas desde seq_length), val y test
    lstm_pred_tr = _predict_torch(trained_lstm_for_hybrid, torch.tensor(X_seq_tr), scaler_y, device).reshape(-1, 1)
    lstm_pred_va = _predict_torch(trained_lstm_for_hybrid, torch.tensor(X_seq_va), scaler_y, device).reshape(-1, 1)
    lstm_pred_te = predictions["LSTM (64-32)"].reshape(-1, 1)

    # Concatenar tendencia temporal (LSTM) + features tabulares/cíclicas
    X_hyb_tr = np.hstack([X_tr[seq_length:], lstm_pred_tr])
    y_hyb_tr = dataset["y_train"][seq_length:]
    X_hyb_va = np.hstack([X_va, lstm_pred_va])
    X_hyb_te = np.hstack([X_te, lstm_pred_te])

    rf_hybrid = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=SEED, n_jobs=-1)
    rf_hybrid.fit(X_hyb_tr, y_hyb_tr)
    t_train_hyb = time.perf_counter() - t0

    t_inf0 = time.perf_counter()
    pred_te_hyb = np.clip(rf_hybrid.predict(X_hyb_te), 0, None)
    inf_ms_hyb = ((time.perf_counter() - t_inf0) / len(X_hyb_te)) * 1000

    pred_va_hyb = np.clip(rf_hybrid.predict(X_hyb_va), 0, None)
    val_m = calcular_metricas_regresion(y_val_orig, pred_va_hyb)
    test_m = calcular_metricas_regresion(y_test_orig, pred_te_hyb)

    predictions["Hybrid LSTM-RF"] = pred_te_hyb
    results.append({
        "Paradigm": "Hybrid",
        "Model": "Hybrid LSTM-RF",
        "Val_RMSE": val_m["RMSE"],
        **test_m,
        "Train_Time_s": round(t_train_hyb, 4),
        "Inf_ms_sample": round(inf_ms_hyb, 4),
        "Num_Params": f"{count_parameters(trained_lstm_for_hybrid)} + RF(200)",
    })
    print(f"     -> Test RMSE: {test_m['RMSE']} | R2: {test_m['R2']} | MAPE: {test_m['MAPE (%)']}%")

    return pd.DataFrame(results), predictions, histories