# src/viz.py
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Paleta de colores consistente por paradigma (apta para impresión y daltonismo)
PARADIGM_COLORS = {
    "ML": "#1f77b4",      # Azul acero
    "DL": "#d62728",      # Rojo carmesí
    "Hybrid": "#2ca02c",  # Verde esmeralda
}


# ==============================================================================
# SUITE DE VISUALIZACIÓN PARA EL BENCHMARK DEL PAPER (300 DPI)
# ==============================================================================

def generate_paper_figures(
    metrics_csv: str = "results/metrics/latest_benchmark.csv",
    preds_npz: str = "results/predictions/latest_predictions.npz",
    out_dir: str = "results/figures",
    show: bool = False,
) -> list[Path]:
    """
    Lee los resultados consolidados del benchmark y genera 5 figuras de alta
    resolución (300 DPI) listas para incluir en un artículo académico.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df_metrics = pd.read_csv(metrics_csv)
    preds_data = np.load(preds_npz, allow_pickle=True)

    saved_files = [
        _fig1_metrics_comparison(df_metrics, out_path, show),
        _fig2_temporal_forecast(df_metrics, preds_data, out_path, show),
        _fig3_parity_scatter(df_metrics, preds_data, out_path, show),
        _fig4_residuals_boxplot(df_metrics, preds_data, out_path, show),
        _fig5_pareto_efficiency(df_metrics, out_path, show),
    ]

    print(f"\n[viz] {len(saved_files)} figuras generadas exitosamente en '{out_path}/':")
    for f in saved_files:
        print(f"  - {f}")
    return saved_files


def _fig1_metrics_comparison(df: pd.DataFrame, out_path: Path, show: bool) -> Path:
    """Figura 1: Comparativa horizontal de Test RMSE y R² agrupada por paradigma."""
    df_sorted = df.sort_values(by="RMSE", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_sorted))
    colors = [PARADIGM_COLORS.get(p, "#7f7f7f") for p in df_sorted["Paradigm"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    # Panel A: RMSE (menor es mejor)
    bars1 = ax1.barh(y_pos, df_sorted["RMSE"], color=colors, edgecolor="black", alpha=0.88, height=0.68)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_sorted["Model"], fontsize=10, fontweight="bold")
    ax1.invert_yaxis()  # El mejor arriba
    ax1.set_xlabel("Test RMSE (vehículos/hora) — menor es mejor", fontsize=10)
    ax1.set_title("(a) Error Cuadrático Medio (RMSE)", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.set_xlim(0, df_sorted["RMSE"].max() * 1.18)

    for bar, val in zip(bars1, df_sorted["RMSE"]):
        ax1.text(val + 0.3, bar.get_y() + bar.get_height() / 2, f"{val:.2f}",
                 va="center", ha="left", fontsize=9)

    # Panel B: R² (mayor es mejor)
    bars2 = ax2.barh(y_pos, df_sorted["R2"], color=colors, edgecolor="black", alpha=0.88, height=0.68)
    ax2.set_xlabel("Coeficiente de Determinación ($R^2$) — mayor es mejor", fontsize=10)
    ax2.set_title("(b) Varianza Explicada ($R^2$)", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.set_xlim(0, 1.08)

    for bar, val in zip(bars2, df_sorted["R2"]):
        ax2.text(val + 0.012, bar.get_y() + bar.get_height() / 2, f"{val:.4f}",
                 va="center", ha="left", fontsize=9)

    legend_handles = [
        Patch(facecolor=PARADIGM_COLORS["ML"], edgecolor="black", label="Machine Learning (ML)"),
        Patch(facecolor=PARADIGM_COLORS["Hybrid"], edgecolor="black", label="Híbrido (DL + ML)"),
        Patch(facecolor=PARADIGM_COLORS["DL"], edgecolor="black", label="Deep Learning (DL)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=3, frameon=True, fontsize=10, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    file_out = out_path / "fig1_metrics_comparison.png"
    fig.savefig(file_out, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return file_out


def _fig2_temporal_forecast(df: pd.DataFrame, preds_data, out_path: Path, show: bool) -> Path:
    """Figura 2: Serie temporal Real vs Predicho en el conjunto de prueba (Top ML, Hybrid y Top DL)."""
    y_test = preds_data["y_test"]
    ts_test = pd.to_datetime(preds_data["ts_test"])

    # Seleccionar el mejor modelo de cada paradigma para una gráfica limpia y legible
    best_ml = df[df["Paradigm"] == "ML"].sort_values("RMSE").iloc[0]["Model"]
    best_dl = df[df["Paradigm"] == "DL"].sort_values("RMSE").iloc[0]["Model"]
    best_hyb = df[df["Paradigm"] == "Hybrid"].sort_values("RMSE").iloc[0]["Model"]

    selected = [
        (best_ml, "#1f77b4", "-"),
        (best_hyb, "#2ca02c", "--"),
        (best_dl, "#d62728", "-."),
    ]

    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.plot(ts_test, y_test, label="Tráfico Real (Ground Truth)", color="black", linewidth=2.0, alpha=0.85, marker="o", markersize=3)

    for model_name, color, ls in selected:
        key = f"pred_{model_name}"
        if key in preds_data:
            row = df[df["Model"] == model_name].iloc[0]
            label = f"{model_name} (RMSE={row['RMSE']:.2f}, $R^2$={row['R2']:.3f})"
            ax.plot(ts_test, preds_data[key], label=label, color=color, linestyle=ls, linewidth=1.7, alpha=0.9)

    ax.set_title("Predicción Horaria de Flujo Vehicular en Conjunto de Prueba (Test 15%)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Volumen Vehicular (vehículos / hora)", fontsize=10)
    ax.set_xlabel("Fecha y Hora", fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=9.5, frameon=True)
    fig.tight_layout()

    file_out = out_path / "fig2_temporal_forecast.png"
    fig.savefig(file_out, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return file_out


def _fig3_parity_scatter(df: pd.DataFrame, preds_data, out_path: Path, show: bool) -> Path:
    """Figura 3: Gráficas de paridad (Real vs Predicho) para los 4 mejores modelos."""
    y_test = preds_data["y_test"]
    top4 = df.sort_values("RMSE").head(4)
    max_val = max(y_test.max(), 1.0) * 1.05

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    axes = axes.ravel()

    for ax, (_, row) in zip(axes, top4.iterrows()):
        m_name = row["Model"]
        y_pred = preds_data[f"pred_{m_name}"]
        color = PARADIGM_COLORS.get(row["Paradigm"], "#1f77b4")

        ax.scatter(y_test, y_pred, color=color, alpha=0.65, edgecolors="k", linewidths=0.4, s=42)
        ax.plot([0, max_val], [0, max_val], "k--", linewidth=1.3, label="Predicción Ideal ($y = x$)")

        ax.set_xlim(0, max_val)
        ax.set_ylim(0, max_val)
        ax.set_xlabel("Flujo Real (veh/h)", fontsize=9.5)
        ax.set_ylabel("Flujo Predicho (veh/h)", fontsize=9.5)
        ax.set_title(f"{m_name} [{row['Paradigm']}]", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)

        stats_text = (
            f"RMSE: {row['RMSE']:.2f}\n"
            f"MAE:  {row['MAE']:.2f}\n"
            f"$R^2$:   {row['R2']:.4f}\n"
            f"r:    {row['Pearson_R']:.4f}"
        )
        ax.text(
            0.05, 0.93, stats_text, transform=ax.transAxes, fontsize=9,
            va="top", ha="left", family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="gray", alpha=0.9),
        )
        ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Análisis de Paridad y Correlación de Pearson — Top 4 Modelos", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    file_out = out_path / "fig3_parity_scatter.png"
    fig.savefig(file_out, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return file_out


def _fig4_residuals_boxplot(df: pd.DataFrame, preds_data, out_path: Path, show: bool) -> Path:
    """Figura 4: Distribución de residuales (y_pred - y_test) por modelo ordenada por mediana de error."""
    y_test = preds_data["y_test"]
    df_sorted = df.sort_values("RMSE", ascending=True)

    residuals_list = []
    labels = []
    colors = []

    for _, row in df_sorted.iterrows():
        m_name = row["Model"]
        key = f"pred_{m_name}"
        if key in preds_data:
            residuals_list.append(preds_data[key] - y_test)
            labels.append(m_name)
            colors.append(PARADIGM_COLORS.get(row["Paradigm"], "#7f7f7f"))

    fig, ax = plt.subplots(figsize=(13, 5.5))
    bp = ax.boxplot(residuals_list, patch_artist=True, labels=labels, showfliers=True, widths=0.55)

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.8)

    ax.axhline(0, color="red", linestyle="--", linewidth=1.2, label="Error Cero (Sin sesgo)")
    ax.set_ylabel("Error de Predicción: $\\hat{y} - y$ (vehículos/hora)", fontsize=10)
    ax.set_title("Distribución de Residuales por Modelo en el Conjunto de Prueba", fontsize=12, fontweight="bold")
    plt.xticks(rotation=28, ha="right", fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=9.5)
    fig.tight_layout()

    file_out = out_path / "fig4_residuals_boxplot.png"
    fig.savefig(file_out, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return file_out


def _fig5_pareto_efficiency(df: pd.DataFrame, out_path: Path, show: bool) -> Path:
    """Figura 5: Compromiso Precisión (Test RMSE) vs Costo Computacional (Tiempo de Entrenamiento)."""
    fig, ax = plt.subplots(figsize=(10.5, 6))

    for _, row in df.iterrows():
        color = PARADIGM_COLORS.get(row["Paradigm"], "#7f7f7f")
        t_train = max(float(row["Train_Time_s"]), 1e-4)  # Evitar 0 en escala log
        rmse = float(row["RMSE"])

        ax.scatter(t_train, rmse, color=color, s=110, edgecolors="black", alpha=0.9, zorder=3)
        ax.annotate(
            row["Model"],
            (t_train, rmse),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
            fontweight="medium",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Tiempo de Entrenamiento en segundos (escala logarítmica)", fontsize=10.5)
    ax.set_ylabel("Test RMSE (vehículos/hora) — menor es mejor", fontsize=10.5)
    ax.set_title("Frontera de Eficiencia: Precisión vs. Tiempo de Entrenamiento", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PARADIGM_COLORS["ML"], markeredgecolor="k", markersize=9, label="Machine Learning (ML)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PARADIGM_COLORS["Hybrid"], markeredgecolor="k", markersize=9, label="Híbrido (DL + ML)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PARADIGM_COLORS["DL"], markeredgecolor="k", markersize=9, label="Deep Learning (DL)"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=9.5, frameon=True)
    fig.tight_layout()

    file_out = out_path / "fig5_pareto_efficiency.png"
    fig.savefig(file_out, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return file_out


# ==============================================================================
# FUNCIONES LEGACY DEL PROYECTO ORIGINAL (CONSERVADAS PARA COMPATIBILIDAD)
# ==============================================================================

def generate_report(data, _type=None):
    """Genera el reporte correspondiente según el parámetro _type."""
    if _type == "benchmark":
        return generate_paper_figures(show=data.get("show", False))
    if _type == "data_loader":
        plot_eda_summary(data["summary"])
        return
    print("Tipo de reporte no reconocido. Usa: benchmark, data_loader.")


def plot_eda_summary(summary):
    analysis_dir = Path("report/figures")
    analysis_dir.mkdir(parents=True, exist_ok=True)

    stats_file = analysis_dir / "descriptive_statistics.json"
    try:
        with open(stats_file, "w") as f:
            json.dump(summary["describe"], f, indent=2, default=str)
        print(f"Saved descriptive statistics to {stats_file}")
    except Exception as e:
        print(f"Failed to save descriptive statistics: {e}")

    for name, fig in summary["plots"].items():
        try:
            fig.savefig(analysis_dir / f"{name}.png")
            print(f"Saved plot to {analysis_dir / f'{name}.png'}")
        except Exception:
            try:
                fig.fig.savefig(analysis_dir / f"{name}.png")
                print(f"Saved plot to {analysis_dir / f'{name}.png'}")
            except Exception:
                print(f"Could not save plot {name}")


def plot_learning_curves(metrics_history: dict[str, list[float]]) -> None:
    epochs_axis = range(1, len(metrics_history["train_loss"]) + 1)
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_axis, metrics_history["train_loss"], label="Training (RMSE)")
    plt.plot(epochs_axis, metrics_history["val_loss"], label="Validation (RMSE)")
    plt.xlabel("Epoch")
    plt.ylabel("Root Mean Squared Error")
    plt.title("Loss-Curve vs Epoch")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs_axis, metrics_history["train_mae"], label="Training (MAE)")
    plt.plot(epochs_axis, metrics_history["val_mae"], label="Validation (MAE)")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Absolute Error (Vehicles)")
    plt.title("MAE vs Epoch")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


def plot_actual_vs_predicted(actual_values: np.ndarray, predicted_values: np.ndarray) -> None:
    time_sequence = range(len(actual_values))
    plt.figure(figsize=(12, 6))
    plt.plot(time_sequence, actual_values, label="Vehicular Traffic", color="blue", marker="o", markersize=4, linestyle="-")
    plt.plot(time_sequence, predicted_values, label="Predicted Traffic", color="red", marker="x", markersize=4, linestyle="--")
    plt.xlabel("Hourly Evaluated Sequence (Temporal Index)")
    plt.ylabel("Vehicular Volume (vehicles per hour)")
    plt.title("Real vs. Predicted")
    plt.legend()
    plt.grid(True, alpha=0.5)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Ejecución directa sobre los últimos resultados guardados por benchmark.py
    generate_paper_figures(show=False)