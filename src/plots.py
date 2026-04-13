"""
Visualization suite for epigenetic age clock evaluation.
Generates publication-quality plots that DeepStrataAge should have included.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from .evaluate import ClockEvaluation


# Style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

COLORS = {
    "histgbr": "#2E86C1",
    "lightgbm": "#28B463",
    "elasticnet": "#E74C3C",
    "deepstrataage": "#8E44AD",
    "catboost": "#F39C12",
}


def plot_predicted_vs_actual(
    evals: list[ClockEvaluation],
    output_path: str = "results/predicted_vs_actual.png",
):
    """Scatter plot: predicted age vs actual age for each model."""
    n = len(evals)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)

    for i, ev in enumerate(evals):
        ax = axes[0, i]
        color = list(COLORS.values())[i % len(COLORS)]
        ax.scatter(ev.y_true, ev.y_pred, alpha=0.3, s=8, color=color)
        ax.plot([10, 100], [10, 100], "k--", lw=1, alpha=0.5, label="Identity")

        slope, intercept = ev.slope_intercept
        x_fit = np.linspace(ev.y_true.min(), ev.y_true.max(), 100)
        ax.plot(x_fit, slope * x_fit + intercept, color=color, lw=1.5,
                label=f"Fit: {slope:.3f}x + {intercept:.1f}")

        ax.set_xlabel("Chronological Age")
        ax.set_ylabel("Predicted Age")
        ax.set_title(f"{ev.name}\nMAE={ev.mae:.2f}  R²={ev.r2:.3f}")
        ax.legend(fontsize=8)
        ax.set_aspect("equal")

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_error_distribution(
    evals: list[ClockEvaluation],
    output_path: str = "results/error_distribution.png",
):
    """Histogram of absolute errors for each model — what they didn't show."""
    fig, axes = plt.subplots(1, len(evals), figsize=(5 * len(evals), 4), squeeze=False)

    for i, ev in enumerate(evals):
        ax = axes[0, i]
        color = list(COLORS.values())[i % len(COLORS)]

        ax.hist(ev.abs_errors, bins=50, color=color, alpha=0.7, edgecolor="white")
        ax.axvline(ev.mae, color="red", ls="--", lw=1.5, label=f"MAE={ev.mae:.2f}")
        ax.axvline(ev.medae, color="orange", ls=":", lw=1.5, label=f"MedAE={ev.medae:.2f}")

        # Percentiles
        p75 = np.percentile(ev.abs_errors, 75)
        p95 = np.percentile(ev.abs_errors, 95)
        ax.axvline(p75, color="green", ls="-.", lw=1, label=f"P75={p75:.2f}")
        ax.axvline(p95, color="purple", ls="-.", lw=1, label=f"P95={p95:.2f}")

        ax.set_xlabel("Absolute Error (years)")
        ax.set_ylabel("Count")
        ax.set_title(f"{ev.name}")
        ax.legend(fontsize=7)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_bland_altman(
    evals: list[ClockEvaluation],
    output_path: str = "results/bland_altman.png",
):
    """
    Bland-Altman plot: (predicted - actual) vs (predicted + actual)/2.
    Shows systematic bias across the age range.
    """
    fig, axes = plt.subplots(1, len(evals), figsize=(5 * len(evals), 4), squeeze=False)

    for i, ev in enumerate(evals):
        ax = axes[0, i]
        color = list(COLORS.values())[i % len(COLORS)]

        mean_age = (ev.y_true + ev.y_pred) / 2
        diff = ev.errors

        ax.scatter(mean_age, diff, alpha=0.3, s=8, color=color)
        ax.axhline(0, color="black", ls="-", lw=0.5)
        ax.axhline(ev.bias, color="red", ls="--", lw=1.5, label=f"Bias={ev.bias:.2f}")

        # Limits of agreement (±1.96 SD)
        sd = np.std(diff)
        ax.axhline(ev.bias + 1.96 * sd, color="gray", ls=":", lw=1,
                    label=f"+1.96SD={ev.bias + 1.96 * sd:.1f}")
        ax.axhline(ev.bias - 1.96 * sd, color="gray", ls=":", lw=1,
                    label=f"-1.96SD={ev.bias - 1.96 * sd:.1f}")

        ax.set_xlabel("Mean of Predicted & Actual Age")
        ax.set_ylabel("Predicted - Actual (years)")
        ax.set_title(f"{ev.name} — Bland-Altman")
        ax.legend(fontsize=7)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_mae_by_decade(
    evals: list[ClockEvaluation],
    output_path: str = "results/mae_by_decade.png",
):
    """Bar chart: MAE broken down by age decade — reveals where models fail."""
    decades = ["10-20", "20-30", "30-40", "40-50", "50-60", "60-70", "70-80", "80-90"]
    n_models = len(evals)
    width = 0.8 / n_models
    x = np.arange(len(decades))

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, ev in enumerate(evals):
        mae_dict = ev.mae_by_decade()
        values = [mae_dict.get(d, {}).get("mae", 0) for d in decades]
        color = list(COLORS.values())[i % len(COLORS)]
        ax.bar(x + i * width, values, width, label=ev.name, color=color, alpha=0.8)

    ax.set_xlabel("Age Decade")
    ax.set_ylabel("MAE (years)")
    ax.set_title("MAE by Age Decade — Where Do Models Fail?")
    ax.set_xticks(x + width * (n_models - 1) / 2)
    ax.set_xticklabels(decades)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_comparison_table(
    evals: list[ClockEvaluation],
    output_path: str = "results/model_comparison.png",
):
    """Visual comparison table of all models."""
    from .evaluate import compare_models

    df = compare_models(evals)

    metrics = ["MAE", "MedAE", "RMSE", "R2", "Pct_within_2y", "Pct_over_10y", "RMSE_MAE_ratio"]
    available = [m for m in metrics if m in df.columns]
    plot_df = df[["model"] + available].set_index("model")

    fig, ax = plt.subplots(figsize=(12, max(3, len(plot_df) * 0.6)))
    ax.axis("off")
    ax.set_title("Model Comparison Summary", fontsize=14, fontweight="bold", pad=20)

    table = ax.table(
        cellText=plot_df.values.round(3),
        colLabels=plot_df.columns,
        rowLabels=plot_df.index,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)

    # Color best MAE green
    if "MAE" in plot_df.columns:
        best_idx = plot_df["MAE"].idxmin()
        row_idx = list(plot_df.index).index(best_idx) + 1
        col_idx = list(plot_df.columns).index("MAE") + 1
        table[row_idx, col_idx].set_facecolor("#d4efdf")

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def generate_full_report(
    evals: list[ClockEvaluation],
    output_dir: str = "results",
):
    """Generate all plots in one call."""
    plot_predicted_vs_actual(evals, f"{output_dir}/predicted_vs_actual.png")
    plot_error_distribution(evals, f"{output_dir}/error_distribution.png")
    plot_bland_altman(evals, f"{output_dir}/bland_altman.png")
    plot_mae_by_decade(evals, f"{output_dir}/mae_by_decade.png")
    plot_comparison_table(evals, f"{output_dir}/model_comparison.png")
    print(f"\nAll plots saved to {output_dir}/")
