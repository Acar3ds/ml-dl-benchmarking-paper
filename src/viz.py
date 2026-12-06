# src/viz.py
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PARADIGM_COLORS = {
    "ML": "#1f77b4",      # Steel Blue
    "DL": "#d62728",      # Crimson Red
    "Hybrid": "#2ca02c",  # Emerald Green
}


def generate_paper_figures(
    metrics_csv: str = "results/metrics/latest_benchmark.csv",
    preds_npz: str = "results/predictions/latest_predictions.npz",
    out_dir: str = "results/figures",
    show: bool = False,
) -> list[Path]:
    """
    Loads consolidated benchmark metrics and predictions to generate
    5 publication-ready figures (300 DPI) in English.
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

    print(f"\n[viz] {len(saved_files)} publication figures successfully saved to '{out_path}/':")
    for f in saved_files:
        print(f"  - {f}")
    return saved_files


def _fig1_metrics_comparison(df: pd.DataFrame, out_path: Path, show: bool) -> Path:
    """Figure 1: Horizontal comparison of Test RMSE and R² grouped by paradigm."""
    df_sorted = df.sort_values(by="RMSE", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_sorted))
    colors = [PARADIGM_COLORS.get(p, "#7f7f7f") for p in df_sorted["Paradigm"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    # Panel A: RMSE (lower is better)
    bars1 = ax1.barh(y_pos, df_sorted["RMSE"], color=colors, edgecolor="black", alpha=0.88, height=0.68)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_sorted["Model"], fontsize=10, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Test RMSE (vehicles/hour) — lower is better", fontsize=10)
    ax1.set_title("(a) Root Mean Squared Error (RMSE)", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.set_xlim(0, df_sorted["RMSE"].max() * 1.18)

    for bar, val in zip(bars1, df_sorted["RMSE"]):
        ax1.text(val + 0.3, bar.get_y() + bar.get_height() / 2, f"{val:.2f}",
                 va="center", ha="left", fontsize=9)

    # Panel B: R² (higher is better)
    bars2 = ax2.barh(y_pos, df_sorted["R2"], color=colors, edgecolor="black", alpha=0.88, height=0.68)
    ax2.set_xlabel("Coefficient of Determination ($R^2$) — higher is better", fontsize=10)
    ax2.set_title("(b) Explained Variance ($R^2$)", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.set_xlim(0, 1.08)

    for bar, val in zip(bars2, df_sorted["R2"]):
        ax2.text(val + 0.012, bar.get_y() + bar.get_height() / 2, f"{val:.4f}",
                 va="center", ha="left", fontsize=9)

    legend_handles = [
        Patch(facecolor=PARADIGM_COLORS["ML"], edgecolor="black", label="Machine Learning (ML)"),
        Patch(facecolor=PARADIGM_COLORS["Hybrid"], edgecolor="black", label="Hybrid (DL + ML)"),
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
    """Figure 2: Actual vs. Predicted hourly traffic time series on the Test set."""
    y_test = preds_data["y_test"]
    ts_test = pd.to_datetime(preds_data["ts_test"])

    best_ml = df[df["Paradigm"] == "ML"].sort_values("RMSE").iloc[0]["Model"]
    best_dl = df[df["Paradigm"] == "DL"].sort_values("RMSE").iloc[0]["Model"]
    best_hyb = df[df["Paradigm"] == "Hybrid"].sort_values("RMSE").iloc[0]["Model"]

    selected = [
        (best_ml, "#1f77b4", "-"),
        (best_hyb, "#2ca02c", "--"),
        (best_dl, "#d62728", "-."),
    ]

    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.plot(ts_test, y_test, label="Ground Truth Traffic", color="black", linewidth=2.0, alpha=0.85, marker="o", markersize=3)

    for model_name, color, ls in selected:
        key = f"pred_{model_name}"
        if key in preds_data:
            row = df[df["Model"] == model_name].iloc[0]
            label = f"{model_name} (RMSE={row['RMSE']:.2f}, $R^2$={row['R2']:.3f})"
            ax.plot(ts_test, preds_data[key], label=label, color=color, linestyle=ls, linewidth=1.7, alpha=0.9)

    ax.set_title("Hourly Traffic Volume Forecast on Hold-Out Test Set (15%)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Traffic Volume (vehicles / hour)", fontsize=10)
    ax.set_xlabel("Date and Time", fontsize=10)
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
    """Figure 3: Parity scatter plots (Actual vs. Predicted) for the Top 4 models."""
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
        ax.plot([0, max_val], [0, max_val], "k--", linewidth=1.3, label="Ideal Fit ($y = x$)")

        ax.set_xlim(0, max_val)
        ax.set_ylim(0, max_val)
        ax.set_xlabel("Observed Traffic Volume (veh/h)", fontsize=9.5)
        ax.set_ylabel("Predicted Traffic Volume (veh/h)", fontsize=9.5)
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

    fig.suptitle("Parity and Pearson Correlation Analysis — Top 4 Models", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    file_out = out_path / "fig3_parity_scatter.png"
    fig.savefig(file_out, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return file_out


def _fig4_residuals_boxplot(df: pd.DataFrame, preds_data, out_path: Path, show: bool) -> Path:
    """Figure 4: Residual distribution (y_pred - y_test) per model ordered by RMSE."""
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
    bp = ax.boxplot(residuals_list, patch_artist=True, tick_labels=labels, showfliers=True, widths=0.55)

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.8)

    ax.axhline(0, color="red", linestyle="--", linewidth=1.2, label="Zero Error (Unbiased)")
    ax.set_ylabel("Prediction Residual: $\\hat{y} - y$ (vehicles/hour)", fontsize=10)
    ax.set_title("Test Set Residual Distribution Across Evaluated Models", fontsize=12, fontweight="bold")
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
    """Figure 5: Accuracy (Test RMSE) vs. Computational Cost (Training Time) trade-off."""
    fig, ax = plt.subplots(figsize=(10.5, 6))

    for _, row in df.iterrows():
        color = PARADIGM_COLORS.get(row["Paradigm"], "#7f7f7f")
        t_train = max(float(row["Train_Time_s"]), 1e-4)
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
    ax.set_xlabel("Training Time in seconds (log scale)", fontsize=10.5)
    ax.set_ylabel("Test RMSE (vehicles/hour) — lower is better", fontsize=10.5)
    ax.set_title("Computational Efficiency Frontier: Predictive Error vs. Training Time", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PARADIGM_COLORS["ML"], markeredgecolor="k", markersize=9, label="Machine Learning (ML)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PARADIGM_COLORS["Hybrid"], markeredgecolor="k", markersize=9, label="Hybrid (DL + ML)"),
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


if __name__ == "__main__":
    generate_paper_figures(show=False)