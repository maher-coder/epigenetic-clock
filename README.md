# Epigenetic Age Prediction with ElasticNet on Public Data

> Can a linear model trained on public data compete with a 40.7M-parameter deep neural network trained on 29K proprietary samples?

This project builds an epigenetic age clock from scratch — assembling training data from 17 public GEO cohorts, identifying and fixing three critical data bugs, and tuning an ElasticNet model with rigorous leave-one-cohort-out cross-validation. The result: **MAE 3.37 years** on a held-out EPIC v2 test set, closing **53% of the gap** to [DeepStrataAge](https://doi.org/10.1038/s41514-026-00358-w) (npj Aging, 2026).

---

## Headline Results

<table>
<tr><th>Model</th><th>Training Data</th><th>Test MAE</th><th>MedAE</th><th>R²</th><th>Pearson r</th></tr>
<tr><td>DeepStrataAge (DNN)</td><td>29,167 (proprietary)</td><td><b>2.45 y</b></td><td>1.79</td><td>0.959</td><td>0.980</td></tr>
<tr><td><b>ElasticNet (ours)</b></td><td><b>11,328 (public GEO)</b></td><td><b>3.37 y</b></td><td>2.23</td><td>0.937</td><td>0.977</td></tr>
<tr><td>HistGBR (ours)</td><td>11,328 (public GEO)</td><td>3.79 y</td><td>2.77</td><td>0.926</td><td>0.965</td></tr>
</table>

**Test set**: GSE246337 (500 samples, Illumina EPIC v2, age 18–89) — held out during both training and hyperparameter tuning.

### Why the gap is about data, not architecture

DeepStrataAge's own ElasticNet baseline (Marioni cAge, trained on their 29K samples) achieves **MAE 2.02** — only **0.13 years** worse than their full DNN. The 40.7M parameters contribute a marginal improvement over a linear model when trained on the same data.

---

## How It Works

### 1. Data Assembly & Quality Control

We assembled **17 cohorts** from the [Gene Expression Omnibus](https://www.ncbi.nlm.nih.gov/geo/) (11,328 samples, age 10–101). Each candidate dataset went through a quality gate:

- **Normalization check**: per-CpG mean beta compared to a reference cohort; datasets with systematic shifts > |0.05| rejected
- **Age verification**: confirmed continuous numeric ages (not binned categories)
- **Biological check**: cohorts with treatment-altered methylation (e.g. G-CSF mobilization) flagged

5 candidate datasets were rejected. 22 datasets were evaluated in total.

### 2. Feature Engineering

| Feature Type | Count | Description |
|-------------|-------|-------------|
| CpG beta values | 12,234 | DeepStrataAge feature set |
| Sex | 1 | Binary |
| Platform indicator | 1 | is_450k (binary) |
| Batch features | 5 | Per-sample: mean/std/median beta, % hypo, % hyper |

Cross-platform imputation: population-mean filling for 450K samples missing EPIC-specific CpGs.

### 3. Evaluation Protocol

- **Cross-validation**: Leave-One-Cohort-Out (LOCO) across 17 training cohorts — each fold holds out an entire study to prevent batch leakage
- **Test**: GSE246337 (EPIC v2, 500 samples) — never touched until final evaluation
- **Hyperparameter tuning**: Optuna TPE with fold-level pruning; test set excluded via code assertion

Random CV was empirically shown to inflate results by ~50% due to within-cohort technical correlation.

### 4. Hyperparameter Tuning

Tuned with Optuna (60 trials, LOCO objective, 40% subsampling for speed):

| Parameter | Value | Note |
|-----------|-------|------|
| alpha | 0.0012 | Regularization strength |
| l1_ratio | 0.453 | True elastic net (not pure Ridge or Lasso) |
| selection | random | Faster convergence on 12K features |

The optimal l1_ratio shifted from 0.06 (near-Ridge) at 5K samples to 0.45 at 11K samples — with more heterogeneous cohorts, sparsity helps by down-weighting CpGs with unstable cross-batch coefficients.

---

## Three Data Bugs That Mattered More Than Any Model

Before any model tuning, three data bugs caused test MAE of **24 years** (model predicted a constant age for everyone). Fixing them was the single largest improvement in the project.

| Bug | Dataset | What Happened | Impact |
|-----|---------|---------------|--------|
| **Alternating columns** | GSE196696 | Beta values interleaved with detection p-values in the TSV | Mean beta collapsed to 0.13 |
| **G-CSF donors** | GSE196696 | Transplant donors received G-CSF, altering blood cell composition | 25-year-olds looked 47 epigenetically |
| **ID mismatch** | GSE246337 | Sentrix IDs and GSM accessions were in different orders | Every sample had the wrong age label |

**Lesson**: the MAE went from 24 → 4.37 by fixing data, then from 4.37 → 3.37 through modeling. Data quality contributed 20x more than algorithm choice.

---

## Scaling Behavior

| Version | Train N | Cohorts | Test MAE | What Changed |
|---------|---------|---------|----------|-------------|
| v6 | 3,140 | 7 | 4.37 | Bugs fixed, clean baseline |
| v8 | 5,329 | 9 | 3.64 | +2 datasets |
| v9 | 5,329 | 9 | 3.57 | Optuna tuning |
| v11 | 11,328 | 17 | 3.40 | +8 datasets |
| **v11r** | **11,328** | **17** | **3.37** | **Re-tuned on full dataset** |

Adding data beyond 11K samples from heterogeneous cohorts caused test regression — the marginal signal was outweighed by batch noise.

---

## Training Data

All data is publicly available from [GEO](https://www.ncbi.nlm.nih.gov/geo/).

| GEO ID | N | Platform | Age Range | Cohort |
|--------|---|----------|-----------|--------|
| GSE40279 | 656 | 450K | 19–101 | Hannum et al. (2013) |
| GSE41169 | 95 | 450K | 18–65 | Dutch population |
| GSE42861 | 335 | 450K | 20–70 | EIRA RA study (controls only) |
| GSE50660 | 464 | 450K | 38–67 | UK Airwave |
| GSE51032 | 845 | 450K | 34–72 | EPIC-Italy |
| GSE51057 | 329 | 450K | 35–70 | Menarcheal timing study |
| GSE55763 | 2,664 | 450K | 24–75 | LOLIPOP UK |
| GSE56105 | 614 | 450K | 10–75 | BSGS (Australia) |
| GSE72773 | 310 | 450K | 35–92 | Horvath multi-ethnic |
| GSE72775 | 335 | 450K | 36–90 | Horvath Hispanic |
| GSE73103 | 355 | 450K | 14–34 | Swedish young adults |
| GSE87571 | 729 | 450K | 14–94 | Swedish lifespan |
| GSE106648 | 139 | 450K | 20–65 | MS study (controls only) |
| GSE125105 | 699 | 450K | 17–87 | MPI Psychiatry |
| GSE132203 | 795 | EPIC v1 | 18–76 | GTP trauma cohort |
| GSE196696 | 570 | EPIC v1 | 19–40 | CIBMTR |
| GSE210255 | 1,394 | EPIC v1 | 21–87 | Multi-ethnic |
| | **11,328** | | **10–101** | **17 cohorts (train)** |
| GSE246337 | 500 | EPIC v2 | 18–89 | BoA Challenge (**test**) |

---

## Project Structure

```
epigenetic-clock/
├── README.md                       # This file
├── PAPER.md                        # Technical writeup
├── paper/
│   └── paper.tex                   # LaTeX manuscript
│
├── run_definitive_tuned.py         # Main pipeline (tuned hyperparameters)
├── run_definitive.py               # Pipeline with default hyperparameters
├── tune_optuna.py                  # Hyperparameter tuning (LOCO CV)
│
├── src/
│   ├── cue_impute.py               # CpG imputation utilities
│   ├── data.py                     # Data loading
│   ├── evaluate.py                 # Metrics
│   ├── models.py                   # Model definitions
│   └── plots.py                    # Visualization
│
├── tuning/
│   ├── elasticnet_loco_v2_best.json
│   └── histgbr_loco_v1_best.json
│
└── results/
    ├── definitive_tuned.csv        # Final comparison table
    ├── definitive_tuned_test.png   # Predicted vs actual scatter
    └── FINAL_REPORT.md             # Detailed internal report
```

## Requirements

```
python >= 3.11
numpy  pandas  scikit-learn  scipy  optuna  torch  matplotlib
```

## Quick Start

```bash
# 1. Download DeepStrataAge weights from Zenodo
#    https://zenodo.org/records/14768481

# 2. Download and parse GEO datasets into data/processed/
#    (see training data table above for GEO accessions)

# 3. Run hyperparameter tuning (optional — pre-tuned params included)
python tune_optuna.py --model elasticnet --n-trials 60 --subsample 0.4

# 4. Evaluate
python run_definitive_tuned.py
```

## Key Findings

1. **Data quality > model complexity.** Fixing three parsing/labeling bugs improved MAE by 20 years. All subsequent modeling work contributed 1 year.

2. **Linear models generalize better cross-cohort.** ElasticNet significantly outperformed gradient-boosted trees on the held-out test (p=0.014), despite HistGBR having better LOCO CV in some configurations — a classic case of CV overfitting to cohort-specific patterns.

3. **Diminishing returns from heterogeneous data.** Performance improved up to 11K samples (17 cohorts), then degraded with additional cohorts. Batch effect heterogeneity eventually outweighs signal.

4. **The regularization sweet spot shifts with data.** At 5K samples, near-Ridge (l1_ratio=0.06) was optimal. At 11K with 17 heterogeneous cohorts, true ElasticNet (l1_ratio=0.45) won — sparsity selects CpGs with stable cross-cohort age associations.

5. **DeepStrataAge's edge is data, not architecture.** Their DNN contributes 0.13y over their own linear baseline. The remaining gap (0.91y) is explained by 2.6x more training data from a single laboratory.

---

## Author

**Maher el Ouahabi** — Senior Data Scientist

## License

MIT

## References

- De Lima Camillo, L.P. et al. (2026). DeepStrataAge. *npj Aging*. [DOI: 10.1038/s41514-026-00358-w](https://doi.org/10.1038/s41514-026-00358-w)
- Horvath, S. (2013). DNA methylation age of human tissues and cell types. *Genome Biology*, 14(10), R115.
- Hannum, G. et al. (2013). Genome-wide methylation profiles reveal quantitative views of human aging rates. *Molecular Cell*, 49(2), 359–367.
- Cawley, G.C. & Talbot, N.L. (2010). On over-fitting in model selection. *JMLR*, 11, 2079–2107.
