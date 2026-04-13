"""
Comprehensive evaluation suite for epigenetic age clocks.
Goes far beyond MAE — reports full error distribution, age-stratified
performance, calibration analysis, and statistical tests.

This is what DeepStrataAge SHOULD have done.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ClockEvaluation:
    """Complete evaluation of an age prediction model."""
    name: str
    y_true: np.ndarray
    y_pred: np.ndarray

    # Computed on init
    errors: np.ndarray = field(init=False)
    abs_errors: np.ndarray = field(init=False)

    def __post_init__(self):
        self.errors = self.y_pred - self.y_true
        self.abs_errors = np.abs(self.errors)

    # --- Core metrics (what they reported) ---

    @property
    def mae(self) -> float:
        return float(np.mean(self.abs_errors))

    @property
    def medae(self) -> float:
        return float(np.median(self.abs_errors))

    @property
    def rmse(self) -> float:
        return float(np.sqrt(np.mean(self.errors ** 2)))

    @property
    def bias(self) -> float:
        return float(np.mean(self.errors))

    @property
    def r2(self) -> float:
        ss_res = np.sum(self.errors ** 2)
        ss_tot = np.sum((self.y_true - np.mean(self.y_true)) ** 2)
        return float(1 - ss_res / ss_tot)

    @property
    def pearson_r(self) -> float:
        return float(np.corrcoef(self.y_true, self.y_pred)[0, 1])

    @property
    def spearman_rho(self) -> float:
        from scipy.stats import spearmanr
        rho, _ = spearmanr(self.y_true, self.y_pred)
        return float(rho)

    # --- Error distribution (what they DIDN'T report) ---

    @property
    def error_percentiles(self) -> dict:
        """Full error distribution percentiles."""
        pcts = [5, 10, 25, 50, 75, 90, 95]
        return {f"P{p}": float(np.percentile(self.abs_errors, p)) for p in pcts}

    @property
    def pct_within_1y(self) -> float:
        return float(np.mean(self.abs_errors <= 1.0) * 100)

    @property
    def pct_within_2y(self) -> float:
        return float(np.mean(self.abs_errors <= 2.0) * 100)

    @property
    def pct_within_5y(self) -> float:
        return float(np.mean(self.abs_errors <= 5.0) * 100)

    @property
    def pct_over_10y(self) -> float:
        return float(np.mean(self.abs_errors > 10.0) * 100)

    @property
    def max_error(self) -> float:
        return float(np.max(self.abs_errors))

    @property
    def rmse_mae_ratio(self) -> float:
        """Ratio > 1.25 indicates heavy-tailed errors."""
        return self.rmse / self.mae if self.mae > 0 else float("inf")

    # --- Calibration ---

    @property
    def slope_intercept(self) -> tuple:
        """OLS regression: predicted = slope * actual + intercept."""
        coeffs = np.polyfit(self.y_true, self.y_pred, 1)
        return float(coeffs[0]), float(coeffs[1])

    # --- Age-stratified MAE ---

    def mae_by_decade(self) -> dict:
        """MAE broken down by age decade."""
        results = {}
        for lo in range(10, 100, 10):
            hi = lo + 10
            mask = (self.y_true >= lo) & (self.y_true < hi)
            n = mask.sum()
            if n > 0:
                results[f"{lo}-{hi}"] = {
                    "mae": float(np.mean(self.abs_errors[mask])),
                    "n": int(n),
                    "bias": float(np.mean(self.errors[mask])),
                }
        return results

    def mae_by_sex(self, sex: np.ndarray) -> dict:
        """MAE by sex (0=male, 1=female)."""
        results = {}
        for s, label in [(0, "male"), (1, "female")]:
            mask = sex == s
            n = mask.sum()
            if n > 0:
                results[label] = {
                    "mae": float(np.mean(self.abs_errors[mask])),
                    "n": int(n),
                }
        return results

    # --- Full report ---

    def summary(self) -> dict:
        """Complete evaluation summary."""
        slope, intercept = self.slope_intercept
        return {
            "model": self.name,
            "n": len(self.y_true),
            # Core (what they reported)
            "MAE": round(self.mae, 3),
            "MedAE": round(self.medae, 3),
            "RMSE": round(self.rmse, 3),
            "Bias": round(self.bias, 3),
            "R2": round(self.r2, 4),
            "Pearson_r": round(self.pearson_r, 4),
            "Spearman_rho": round(self.spearman_rho, 4),
            "Slope": round(slope, 4),
            "Intercept": round(intercept, 2),
            # Error distribution (what we add)
            **{k: round(v, 3) for k, v in self.error_percentiles.items()},
            "RMSE_MAE_ratio": round(self.rmse_mae_ratio, 3),
            "Pct_within_1y": round(self.pct_within_1y, 1),
            "Pct_within_2y": round(self.pct_within_2y, 1),
            "Pct_within_5y": round(self.pct_within_5y, 1),
            "Pct_over_10y": round(self.pct_over_10y, 1),
            "Max_error": round(self.max_error, 2),
            # Age-stratified
            "MAE_by_decade": self.mae_by_decade(),
        }

    def print_report(self):
        """Print formatted evaluation report."""
        s = self.summary()
        print(f"\n{'='*60}")
        print(f"  EVALUATION: {s['model']}  (n={s['n']})")
        print(f"{'='*60}")
        print(f"\n--- Core Metrics ---")
        print(f"  MAE:     {s['MAE']:.3f} years")
        print(f"  MedAE:   {s['MedAE']:.3f} years")
        print(f"  RMSE:    {s['RMSE']:.3f} years")
        print(f"  Bias:    {s['Bias']:+.3f} years")
        print(f"  R²:      {s['R2']:.4f}")
        print(f"  Pearson: {s['Pearson_r']:.4f}")
        print(f"  Slope:   {s['Slope']:.4f}  Intercept: {s['Intercept']:.2f}")

        print(f"\n--- Error Distribution ---")
        for k, v in self.error_percentiles.items():
            print(f"  {k}: {v:.2f} years")
        print(f"  RMSE/MAE ratio: {s['RMSE_MAE_ratio']:.3f}  (>1.25 = heavy tail)")
        print(f"  Within 1y: {s['Pct_within_1y']:.1f}%")
        print(f"  Within 2y: {s['Pct_within_2y']:.1f}%")
        print(f"  Within 5y: {s['Pct_within_5y']:.1f}%")
        print(f"  Over 10y:  {s['Pct_over_10y']:.1f}%")
        print(f"  Max error: {s['Max_error']:.1f} years")

        print(f"\n--- MAE by Age Decade ---")
        for decade, info in self.mae_by_decade().items():
            print(f"  {decade}: MAE={info['mae']:.2f}  bias={info['bias']:+.2f}  n={info['n']}")


def compare_models(evaluations: list[ClockEvaluation]) -> pd.DataFrame:
    """Create comparison table across multiple models."""
    rows = [e.summary() for e in evaluations]
    df = pd.DataFrame(rows)
    # Drop nested dicts for clean table
    df = df.drop(columns=["MAE_by_decade"], errors="ignore")
    return df.sort_values("MAE")


def paired_test(eval_a: ClockEvaluation, eval_b: ClockEvaluation) -> dict:
    """Paired statistical test: are the models significantly different?"""
    from scipy.stats import wilcoxon, ttest_rel

    # Wilcoxon signed-rank (non-parametric)
    stat_w, p_w = wilcoxon(eval_a.abs_errors, eval_b.abs_errors)

    # Paired t-test
    stat_t, p_t = ttest_rel(eval_a.abs_errors, eval_b.abs_errors)

    diff = eval_a.mae - eval_b.mae

    return {
        "model_a": eval_a.name,
        "model_b": eval_b.name,
        "mae_diff": round(diff, 4),
        "wilcoxon_p": round(p_w, 6),
        "ttest_p": round(p_t, 6),
        "significant_005": p_w < 0.05,
        "winner": eval_a.name if diff < 0 else eval_b.name,
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple:
    """Bootstrap confidence interval for any metric."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        scores.append(metric_fn(y_true[idx], y_pred[idx]))
    alpha = (1 - ci) / 2
    lo = np.percentile(scores, alpha * 100)
    hi = np.percentile(scores, (1 - alpha) * 100)
    return float(lo), float(np.mean(scores)), float(hi)
