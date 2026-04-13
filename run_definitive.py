#!/usr/bin/env python3
"""
DEFINITIVE PIPELINE v3:
1. CUE imputation for EPIC-only CpGs (from pre-trained models)
2. is_450k boolean + batch features for ElasticNet/HistGBR
3. LOCO CV (8 cohorts) + held-out test on GSE246337 (EPIC v2, 18-89y)
4. Full metrics: MAE, CI, MedAE, R², Pearson, <=5y, >10y
5. Paired tests + plots

Run after CUE models are downloaded and extracted:
  python run_definitive.py
"""
import numpy as np, pandas as pd, time, sys, gc
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr, wilcoxon
import torch, warnings
warnings.filterwarnings("ignore")

PROJECT = Path(__file__).parent
ZENODO = PROJECT / "data" / "zenodo" / "DeepStratv3"
PROC = PROJECT / "data" / "processed"
RESULTS = PROJECT / "results"
CUE_DIR = PROJECT / "data" / "cue_models" / "PTSD_extracted"
SEED = 42

DSA_CPGS = pd.read_csv(ZENODO / "resources" / "deep_strat_cpgs.csv", header=None)[0].tolist()
cpg_stats = pd.read_parquet(PROC / "epic_cpg_population_stats.parquet")
pop_means = cpg_stats["mean"].to_dict()

# ── Step 1: Load all datasets ──
print("=== Loading datasets ===", flush=True)
all_dfs = []
for f in sorted(PROC.glob("*.parquet")):
    if any(x in f.stem for x in ["combined", "epic_cpg", "part"]):
        continue
    df = pd.read_parquet(f)
    if "age" not in df.columns or len(df) == 0:
        continue
    all_dfs.append(df)
    geo = df["geo_id"].iloc[0]
    print(f"  {geo}: {len(df)}, age {df['age'].min():.0f}-{df['age'].max():.0f}", flush=True)

combined = pd.concat(all_dfs, axis=0, join="outer")
del all_dfs; gc.collect()

meta = ["age", "sex", "geo_id"]
for cpg in DSA_CPGS:
    if cpg not in combined.columns:
        combined[cpg] = np.nan
combined = combined[DSA_CPGS + meta]

X_raw = combined[DSA_CPGS].values.astype(np.float32)
y = combined["age"].values.astype(np.float32)
sex = combined["sex"].values.astype(np.float32)
cohorts = combined["geo_id"].values.astype(str)

print(f"\nTotal: {len(combined)} samples, {len(np.unique(cohorts))} cohorts", flush=True)

# ── Step 2: Imputation ──
print("\n=== Imputation ===", flush=True)
is_450k = (np.isnan(X_raw).mean(axis=1) > 0.3).astype(np.float32)
print(f"  450K samples: {is_450k.sum():.0f}, EPIC: {(1-is_450k).sum():.0f}", flush=True)

# Check if CUE models are available
cue_available = CUE_DIR.exists() and any(CUE_DIR.rglob("*.model"))

if cue_available:
    print("  Using CUE imputation...", flush=True)
    from src.cue_impute import CUEImputer
    cue = CUEImputer(str(CUE_DIR))
    cue.load_metadata()
    epic_only = [c for c in DSA_CPGS if np.isnan(X_raw[:, DSA_CPGS.index(c)]).mean() > 0.3]
    # Only impute 450K samples
    mask_450k = is_450k.astype(bool)
    beta_450k = pd.DataFrame(X_raw[mask_450k], columns=DSA_CPGS,
                             index=combined.index[mask_450k])
    imputed = cue.impute_with_fallback(beta_450k, epic_only, pop_means)
    # Fill back
    X_imp = X_raw.copy()
    for i, cpg in enumerate(DSA_CPGS):
        if cpg in imputed.columns:
            X_imp[mask_450k, i] = imputed[cpg].values
else:
    print("  CUE not available, using population-mean imputation...", flush=True)
    X_imp = X_raw.copy()
    for i, cpg in enumerate(DSA_CPGS):
        nm = np.isnan(X_imp[:, i])
        if nm.any():
            X_imp[nm, i] = pop_means.get(cpg, 0.5)

# Handle remaining NaN (probe failures in EPIC v2, etc)
remaining_nan = np.isnan(X_imp).sum()
if remaining_nan > 0:
    print(f"  Remaining NaN: {remaining_nan} → filling with CpG pop-mean", flush=True)
    for i in range(X_imp.shape[1]):
        nm = np.isnan(X_imp[:, i])
        if nm.any():
            X_imp[nm, i] = pop_means.get(DSA_CPGS[i], np.nanmean(X_imp[:, i]))
    # Final safety
    X_imp = np.nan_to_num(X_imp, nan=0.5)

print(f"  NaN remaining: {np.isnan(X_imp).sum()}", flush=True)

# ── Step 3: Batch features ──
print("\n=== Batch features ===", flush=True)
shared_idx = np.where(np.isnan(X_raw).mean(axis=0) < 0.01)[0]
X_sh = np.nan_to_num(X_raw[:, shared_idx], nan=0.5)
batch = np.column_stack([
    np.mean(X_sh, axis=1),
    np.std(X_sh, axis=1),
    (X_sh < 0.1).mean(axis=1),
    (X_sh > 0.9).mean(axis=1),
    np.median(X_sh, axis=1),
])
print(f"  Shared CpGs: {len(shared_idx)}, Batch features: 5", flush=True)

# Feature matrices — ensure NO NaN in sex for ElasticNet
sex_clean = np.nan_to_num(sex, nan=0.5)
X_enhanced = np.column_stack([X_imp, sex_clean, is_450k, batch])  # For ElasticNet (0 NaN)
X_hgbr = np.column_stack([X_raw, sex, is_450k, batch])            # For HistGBR (NaN native)
sex_col = sex_clean.reshape(-1, 1)
X_dsa = np.hstack([sex_col, X_imp]).astype(np.float32)            # For DSA (sex FIRST)

# Final NaN check for ElasticNet
assert np.isnan(X_enhanced).sum() == 0, f"X_enhanced has {np.isnan(X_enhanced).sum()} NaN!"
print(f"  X_enhanced NaN: {np.isnan(X_enhanced).sum()} ✓", flush=True)

# ── Step 4: Test split ──
TEST = "GSE246337"
te = cohorts == TEST
tr = ~te
y_tr, y_te = y[tr], y[te]
cohorts_tr = cohorts[tr]
logo = LeaveOneGroupOut()

print(f"\n=== Test: {TEST} (n={te.sum()}, age {y_te.min():.0f}-{y_te.max():.0f}) ===", flush=True)
print(f"  Train: {tr.sum()} from {len(np.unique(cohorts_tr))} cohorts", flush=True)

# ── Step 5: HistGBR ──
print("\n--- HistGBR (NaN + extras, LOCO on train) ---", flush=True)
hp = {"max_iter": 800, "max_depth": 4, "min_samples_leaf": 20, "learning_rate": 0.05,
      "max_leaf_nodes": 50, "l2_regularization": 0.1, "random_state": SEED,
      "early_stopping": True, "n_iter_no_change": 15, "validation_fraction": 0.15}

cv_preds_h = np.full(tr.sum(), np.nan)
for tri, tei in logo.split(X_hgbr[tr], y_tr, cohorts_tr):
    m = HistGradientBoostingRegressor(**hp)
    m.fit(X_hgbr[tr][tri], y_tr[tri])
    cv_preds_h[tei] = m.predict(X_hgbr[tr][tei])
    coh = cohorts_tr[tei][0]
    print(f"  CV {coh}: MAE={mean_absolute_error(y_tr[tei], cv_preds_h[tei]):.2f}", flush=True)
cv_mae_h = mean_absolute_error(y_tr, cv_preds_h)
print(f"  LOCO CV MAE: {cv_mae_h:.3f}", flush=True)

hgbr = HistGradientBoostingRegressor(**hp)
hgbr.fit(X_hgbr[tr], y_tr)
hp_test = hgbr.predict(X_hgbr[te])
print(f"  TEST MAE: {mean_absolute_error(y_te, hp_test):.3f}", flush=True)

# ── Step 6: ElasticNet ──
print("\n--- ElasticNet (imputed + extras, LOCO on train) ---", flush=True)
cv_preds_e = np.full(tr.sum(), np.nan)
for tri, tei in logo.split(X_enhanced[tr], y_tr, cohorts_tr):
    en = ElasticNet(alpha=0.01, l1_ratio=0.9, max_iter=5000, random_state=SEED)
    en.fit(X_enhanced[tr][tri], y_tr[tri])
    cv_preds_e[tei] = en.predict(X_enhanced[tr][tei])
    coh = cohorts_tr[tei][0]
    print(f"  CV {coh}: MAE={mean_absolute_error(y_tr[tei], cv_preds_e[tei]):.2f}", flush=True)
cv_mae_e = mean_absolute_error(y_tr, cv_preds_e)
print(f"  LOCO CV MAE: {cv_mae_e:.3f}", flush=True)

en = ElasticNet(alpha=0.01, l1_ratio=0.9, max_iter=5000, random_state=SEED)
en.fit(X_enhanced[tr], y_tr)
ep_test = en.predict(X_enhanced[te])
print(f"  TEST MAE: {mean_absolute_error(y_te, ep_test):.3f}", flush=True)

# ── Step 7: DeepStrataAge ──
print("\n--- DeepStrataAge (pop-mean/CUE, sex FIRST) ---", flush=True)
sys.path.insert(0, str(ZENODO))
from DeepStrataAge.model import EnsembleModel
dsa = EnsembleModel(input_dim=12235, model_paths=[
    str(ZENODO / "resources" / f"{n}_holdout.pth") for n in ["MGH", "BOA", "CIBMTR"]])
with torch.no_grad():
    dp_test = dsa(torch.tensor(X_dsa[te])).numpy().flatten()
print(f"  TEST MAE: {mean_absolute_error(y_te, dp_test):.3f}", flush=True)

# ── Step 8: Full metrics ──
def metrics(name, yt, yp):
    err = yp - yt; ae = np.abs(err)
    mae = np.mean(ae); medae = np.median(ae)
    rmse = np.sqrt(np.mean(err**2)); bias = np.mean(err)
    r2 = 1 - np.sum(err**2) / np.sum((yt - yt.mean())**2)
    pear = np.corrcoef(yt, yp)[0, 1]
    rng = np.random.RandomState(SEED)
    boot = [np.mean(np.abs(yt[j := rng.randint(0, len(yt), len(yt))] - yp[j])) for _ in range(1000)]
    ci = f"[{np.percentile(boot, 2.5):.2f},{np.percentile(boot, 97.5):.2f}]"
    return {"Model": name, "MAE": f"{mae:.2f}", "95%CI": ci, "MedAE": f"{medae:.2f}",
            "R2": f"{r2:.3f}", "Pearson": f"{pear:.3f}",
            "<=5y": f"{np.mean(ae <= 5) * 100:.1f}%", ">10y": f"{np.mean(ae > 10) * 100:.1f}%"}

print(f"\n{'=' * 80}", flush=True)
print(f"  DEFINITIVE RESULTS", flush=True)
print(f"  Train: {tr.sum()} (7 cohorts, LOCO) | Test: {TEST} (n={te.sum()}, EPIC v2)", flush=True)
imp_method = "CUE" if cue_available else "pop-mean"
print(f"  Imputation: {imp_method} | HistGBR/EN: +is_450k +batch_feats", flush=True)
print(f"{'=' * 80}", flush=True)

rows = []
rows.append({"Split": "CV", **metrics("HistGBR", y_tr, cv_preds_h)})
rows.append({"Split": "CV", **metrics("ElasticNet", y_tr, cv_preds_e)})
rows.append({"Split": "TEST", **metrics("HistGBR", y_te, hp_test)})
rows.append({"Split": "TEST", **metrics("ElasticNet", y_te, ep_test)})
rows.append({"Split": "TEST", **metrics("DeepStrataAge", y_te, dp_test)})

table = pd.DataFrame(rows)
print(table[["Split", "Model", "MAE", "95%CI", "MedAE", "R2", "Pearson", "<=5y", ">10y"]].to_string(index=False), flush=True)
table.to_csv(RESULTS / "definitive_v3.csv", index=False)

# Paired tests
print(f"\n--- Paired Tests (test set) ---", flush=True)
for n1, p1, n2, p2 in [("HistGBR", hp_test, "ElasticNet", ep_test),
                        ("HistGBR", hp_test, "DSA", dp_test),
                        ("ElasticNet", ep_test, "DSA", dp_test)]:
    _, p = wilcoxon(np.abs(p1 - y_te), np.abs(p2 - y_te))
    d = mean_absolute_error(y_te, p1) - mean_absolute_error(y_te, p2)
    sig = "***" if p < .001 else ("**" if p < .01 else ("*" if p < .05 else "n.s."))
    w = n1 if d < 0 else n2
    print(f"  {n1} vs {n2}: D={d:+.2f} p={p:.6f} {sig} -> {w}", flush=True)

# Plots
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for i, (name, yp, c) in enumerate([("HistGBR", hp_test, "#2E86C1"),
                                     ("ElasticNet", ep_test, "#E74C3C"),
                                     ("DeepStrataAge", dp_test, "#8E44AD")]):
    ax = axes[i]
    ax.scatter(y_te, yp, alpha=.4, s=10, c=c)
    ax.plot([15, 95], [15, 95], "k--", lw=.8)
    ax.set_xlabel("Actual Age"); ax.set_ylabel("Predicted")
    ax.set_title(f"{name}\nMAE={mean_absolute_error(y_te, yp):.2f}")
plt.suptitle(f"Test: {TEST} | Imputation: {imp_method}", y=1.02)
plt.tight_layout()
plt.savefig(RESULTS / "definitive_v3_test.png", dpi=200)
plt.close()

print(f"\nResults saved to {RESULTS}/definitive_v3.csv", flush=True)
print("DONE!", flush=True)
