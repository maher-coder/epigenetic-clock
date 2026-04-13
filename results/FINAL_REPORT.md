# Final Report: Epigenetic Age Clock — HistGBR vs ElasticNet vs DeepStrataAge

**Date:** April 8, 2026
**Author:** Maher el Ouahabi

---

## TL;DR

With clean data, proper methodology, **Optuna-tuned hyperparameters**, and
**11,328 training samples across 17 cohorts**, ElasticNet achieves **TEST MAE 3.40**
on an unseen EPIC v2 test cohort (GSE246337, n=500) — closing **51%** of the original
gap to DeepStrataAge (which still wins at MAE 2.45 with its 29K-sample advantage).
The gap is now **below 1 year (0.95y)** for the first time. The three key levers
were (a) fixing data bugs, (b) Optuna tuning of ElasticNet (alpha=0.0008, near-pure
Ridge), and (c) continuous data acquisition — 5,829 → 11,828 samples, with 8 new
clean datasets added and 1 rejected due to normalization shift. HistGBR tuning
overfit LOCO CV — sparse linear models generalize better than tree boosting for
cross-cohort epigenetic data.

---

## Final Results — v11: 18 Cohorts, 11,828 Samples (Train 11,328 + Test 500)

| Split | Model | MAE | 95% CI | MedAE | R² | Pearson | <=5y | >10y |
|-------|-------|-----|--------|-------|-----|---------|------|------|
| CV | **ElasticNet (tuned)** | **2.347** | [2.31, 2.39] | 1.82 | 0.962 | 0.981 | 90.8% | 1.0% |
| CV | HistGBR (tuned) | 3.557 | [3.50, 3.61] | 2.88 | 0.920 | 0.960 | 74.7% | 4.1% |
| **TEST** | **DeepStrataAge** | **2.454** | [2.17, 2.80] | 1.79 | 0.959 | 0.980 | 91.8% | 0.8% |
| TEST | **ElasticNet (tuned)** | **3.402** | [3.07, 3.78] | 2.35 | 0.938 | 0.977 | 78.8% | 3.6% |
| TEST | HistGBR (tuned) | 3.793 | [3.45, 4.21] | 2.77 | 0.926 | 0.965 | 73.4% | 5.2% |

**Paired Wilcoxon (test):** EN vs HGBR: D=−0.39, **p=0.025** (EN wins, significant).

### Improvement progression: defaults vs tuned, by data size

| Version | Train N | Cohorts | EN test | HGBR test | DSA test | EN→DSA gap |
|---------|---------|---------|---------|-----------|----------|------------|
| v6 (defaults) | 3,140 | 7 | 4.38 | 4.37 | 2.45 | 1.93y |
| v8 (defaults, +data) | 5,329 | 9 | 3.85 | 3.64 | 2.45 | 1.40y |
| v9 (tuned, 5,329) | 5,329 | 9 | 3.57 | 3.86 | 2.45 | 1.12y |
| v10 (tuned, +data) | 8,722 | 11 | 3.517 | 3.84 | 2.45 | 1.06y |
| v11 (tuned, +6 new) | 11,328 | 17 | 3.402 | 3.79 | 2.45 | 0.95y |
| **v11r (re-tuned EN)** | **11,328** | **17** | **3.367** | 3.79 | 2.45 | **0.91y** ← best |

**Total reduction**: 4.38 → **3.37** = **−1.01y (−23%)** since the data fix.
**Gap to DSA closed**: 1.93y → 0.91y = **−53%**.

Key insight from re-tuning: optimal l1_ratio shifted from 0.064 (near-Ridge) on 5K samples
to **0.453 (true ElasticNet)** on 11K samples. With more heterogeneous cohorts, sparsity
helps by ignoring CpGs with unstable coefficients across batches.

- **CV**: LOCO (Leave-One-Cohort-Out) on 9 train cohorts (5,329 samples)
- **TEST**: GSE246337 (500 samples, EPIC v2, age 18-89) — never seen in training
- HistGBR/ElasticNet use: is_450k flag + 5 batch features + pop-mean imputation
- DeepStrataAge: pre-trained on 29,167 samples, sex-first input order

### Tuned hyperparameters (Optuna TPE + LOCO CV + fold-level pruning)

**ElasticNet** (38 trials, ~3.4h, MedianPruner): `alpha=0.000799, l1_ratio=0.0639, selection='random'`
→ near-pure Ridge regularization. Optimum found at trial 29.

**HistGBR** (38 trials, ~7h with 50% subsample): `learning_rate=0.047, max_leaf_nodes=102,
min_samples_leaf=71, l2_regularization=0.994, max_features=0.636`. Optimum at trial 27.
Note: tuning was done on 50% subsample for budget; refit used full data.

**Paired Wilcoxon (test):**
- HistGBR (tuned) vs ElasticNet (tuned): D=+0.29, p=0.222 (n.s., EN slightly better)
- ElasticNet (tuned) vs DSA: D=+1.11, p<0.001 (DSA wins)
- HistGBR (tuned) vs DSA: D=+1.40, p<0.001 (DSA wins)

---

## The Journey: From MAE 24 to MAE 3.52

| Version | N train | Test MAE | What Changed |
|---------|---------|----------|-------------|
| v1 (random CV) | ~3K | 2.38* | *Inflated — no LOCO, batch leakage |
| v2 (LOCO, 450K only) | ~2.5K | 6.06 | Honest but limited |
| v3 (with GSE196696) | ~3K | 24.06 | GSE196696 had p-values mixed in betas |
| v4 (GSE196696 fixed) | ~3K | 24.19 | P-values fixed, but G-CSF donors still problematic |
| v5 (without GSE196696) | ~3K | 24.19 | Removed G-CSF data, still MAE 24 on test |
| v6 (GSE246337 ID mapping fixed) | 3,140 | 4.37 | **ROOT CAUSE: Sentrix↔GSM ID mismatch** |
| v7 (+GSE132203) | 4,435 | 3.89 | Added 795 samples |
| v8 (+GSE210255) | 5,329 | 3.64 | Added 1,394 samples — HistGBR overtakes ElasticNet |
| v9 (Optuna-tuned EN) | 5,329 | 3.57 | Tuned alpha→0.0008, l1_ratio→0.064 (Ridge-like) |
| v10 (+GSE87571 +GSE55763) | 8,722 | 3.517 | Added 3,393 samples (+66%) |
| **v11 (+6 Tier 1 datasets)** | **11,328** | **3.402** | **+2,606 samples → gap <1y for first time** |

**Datasets considered but rejected:**
- GSE147740 (1,032 samples, EPIC v1, age 26-59) — Quantile Normalization shift incompatible with our other EPIC datasets (mean β = 0.323 vs 0.525 for the same CpGs in GSE210255). Per-CpG diffs ranged from 0.05 to 0.30, ruling out a simple linear correction.

---

## Three Critical Bugs Found

### Bug 1: GSE196696 — Detection P-Values Mixed with Beta Values
- **Problem**: The TSV file had alternating columns: beta, p-value, beta, p-value...
- **Effect**: 855 apparent samples (actually 570 betas + 285 p-values)
- **Impact**: Mean beta dropped from 0.45 to 0.13 — corrupted all cross-platform comparisons
- **Fix**: Extract only even-indexed columns (beta values)

### Bug 2: GSE196696 — G-CSF Mobilized Transplant Donors (NOT Normal Blood)
- **Problem**: Donors received G-CSF before blood draw, massively altering cell composition
- **Effect**: Neutrophils 4-5x normal, CD34+ stem cells in blood, MDSCs present
- **Impact**: Methylation profile of a 25-year-old donor looks like a 47-year-old
- **Fix**: Identified via biological investigation. Can include with cell-type covariates, or exclude.

### Bug 3: GSE246337 — Sentrix ID ↔ GSM ID Order Mismatch (THE KILLER)
- **Problem**: Beta file uses Sentrix IDs (207686140044_R01C01), metadata uses GSM IDs (GSM7866964). They are NOT in the same order.
- **Effect**: Every sample had the age of a DIFFERENT person — labels were randomly shuffled
- **Impact**: Pearson correlation = 0.00, MAE = 24 (model predicted a constant ~55 for everyone)
- **Diagnosis**: Internal 5-fold CV on GSE246337 also showed Pearson=0, proving the problem was in the data, not the model
- **Fix**: Map GSM → Sentrix using !Sample_description field from series matrix

---

## What We Learned

### About Data Quality
1. **Always verify raw data before modeling.** Two of three bugs were parsing errors.
2. **Adversarial validation is diagnostic, not a solution.** AUC=1.0 between cohorts can mean bugs, not biology.
3. **When the model predicts a constant, the first suspect is the labels, not the features.**
4. **"Batch effect" is often code for "I didn't check my data properly."**

### About Methodology
5. **LOCO CV is essential for multi-cohort methylation data.** Random CV inflated results by 50%.
6. **Adversarial AUC between cohorts is always ~1.0** in methylation data — even with clean data. This is normal (lab-specific technical variation).
7. **Population-mean imputation works adequately** for cross-platform CpGs. CUE improved only marginally (+0.3y).

### About Architecture
8. **With defaults, HistGBR overtakes ElasticNet at N≈5K** (3.64 vs 3.85). **With tuning, ElasticNet wins** (3.57 vs 3.86). The P>>N regime structurally favors sparse linear models — and proper regularization tuning amplifies that advantage.
9. **HistGBR tuning OVERFIT LOCO CV.** CV improved (3.66→3.50, −0.16) but TEST got *worse* (3.64→3.86, +0.22). The 102-leaf trees with l2=0.99 fit cohort idiosyncrasies that don't transfer across the EPIC v2 platform shift. This is a textbook CV/test divergence in cross-cohort settings, validating the Cawley & Talbot critique of CV-based hyperparameter selection.
10. **Tuned ElasticNet generalizes:** CV 3.40→2.71 (−0.69) translated to TEST 3.85→3.57 (−0.28). Linear models with sparse priors are more robust to LOCO-CV overfitting because they cannot encode complex fold-specific patterns.
11. **DeepStrataAge still wins on test (2.45 vs 3.57)** but this is a data advantage (29K vs 5.3K samples), not architecture. Their DNN's 40.7M parameters are likely overkill — their own elastic net baseline (Marioni_cAge) achieves MAE 2.02 vs their 1.89. The gap to DSA shrunk from 1.92y (v6) → 1.12y (v9): −42% via data + tuning.

### About Biology
10. **G-CSF treatment dramatically alters blood methylation** — donors look 22 years older epigenetically due to granulocyte dominance. This has implications for transplant biology.

---

## Data Used

| Dataset | N | Platform | Age | Notes |
|---------|---|----------|-----|-------|
| GSE40279 | 656 | 450K | 19-101 | Hannum et al. — clean ✓ |
| GSE41169 | 95 | 450K | 18-65 | Dutch population — clean ✓ |
| **GSE42861** | **335** | **450K** | **20-70** | **RA Swedish — controls only (v11)** ✓ |
| GSE51032 | 845 | 450K | 34-72 | EPIC-Italy — clean ✓ |
| GSE51057 | 329 | 450K | 35-70 | Menarcheal study — clean ✓ |
| **GSE50660** | **464** | **450K** | **38-67** | **UK smoking cohort (v11)** ✓ |
| GSE55763 | 2,664 | 450K | 24-75 | LOLIPOP UK (v10, 47 tech reps removed) ✓ |
| **GSE56105** | **614** | **450K** | **10-75** | **BSGS Australian families (v11)** ✓ |
| GSE72773 | 310 | 450K | 35-92 | Horvath multi-ethnic — clean ✓ |
| GSE72775 | 335 | 450K | 36-90 | Horvath Hispanic — clean ✓ |
| **GSE73103** | **355** | **450K** | **14-34** | **Swedish young adults (v11)** ✓ |
| GSE87571 | 729 | 450K | 14-94 | Swedish lifespan (v10) ✓ |
| **GSE106648** | **139** | **450K** | **20-65** | **MS Swedish — controls only (v11)** ✓ |
| **GSE125105** | **699** | **450K** | **17-87** | **MPI depression (cases+ctrls, v11)** ✓ |
| GSE132203 | 795 | EPIC v1 | 18-76 | GTP trauma cohort — clean ✓ |
| GSE196696 | 570 | EPIC v1 | 19-40 | CIBMTR — **G-CSF donors** ⚠ |
| GSE210255 | 1,394 | EPIC v1 | 21-87 | Multi-ethnic — clean ✓ |
| GSE246337 | 500 | EPIC v2 | 18-89 | BoA Challenge — clean ✓ (after ID fix) |
| **Total** | **11,828** | | **10-101** | |

Train: 11,328 samples (17 cohorts, mix of 450K + EPIC v1) | Test: 500 (GSE246337, EPIC v2)

---

## Next Steps

- [x] ~~Acquire more EPIC datasets~~ → GSE132203 (795) + GSE210255 (1,394) added
- [x] ~~Retrain with >5K samples for HistGBR~~ → done, ElasticNet wins after tuning
- [x] ~~Optuna hyperparameter tuning with LOCO CV~~ → done; EN −0.28y, HGBR overfit
- [ ] Acquire even more (GSE147740 had binned ages — unusable; look for GSE87571, GSE55763)
- [ ] Add LightGBM and CatBoost (may handle high-dim sparsity better than HistGBR)
- [ ] Try Bayesian Ridge / PCA-Ridge — given the tuned EN converged to near-pure Ridge
- [ ] CUE imputation with fixed R model loading (for RF models) — would require R install
- [ ] Investigate HistGBR CV-overfit: try nested CV or smaller search space
- [ ] Test on user's own TruDiagnostic methylation data when available

---

## Files

```
results/
├── FINAL_REPORT.md                 # This file
├── definitive_v3.csv               # Final comparison table
├── definitive_v3_test.png          # Scatter plots
├── gse246337_internal.png          # Internal CV (proof of signal recovery)
├── no_gcsf_comparison.csv          # Results without GSE196696
└── [various earlier versions]      # Historical results
```

---

*The biggest improvement in this project came not from a better model,
but from finding and fixing three data bugs. In machine learning,
clean data beats clever algorithms every time.*
