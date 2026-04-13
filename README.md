# Epigenetic Age Prediction with ElasticNet on Public GEO Data

Predicting chronological age from DNA methylation (CpG beta values) using publicly available data from the Gene Expression Omnibus. Benchmarked against DeepStrataAge (De Lima Camillo et al., npj Aging 2026), a deep neural network trained on 29,167 proprietary samples.

## Results

| Model | Training Data | Test MAE (years) | Pearson r |
|-------|--------------|-------------------|-----------|
| DeepStrataAge (DNN) | 29,167 (proprietary) | 2.45 | 0.980 |
| **ElasticNet (this work)** | **11,328 (public)** | **3.37** | **0.977** |
| HistGBR (this work) | 11,328 (public) | 3.79 | 0.965 |

- Test set: GSE246337 (500 samples, Illumina EPIC v2, age 18-89), held out during training and hyperparameter tuning
- ElasticNet achieves MAE 3.37 years with 2.6x less training data and a linear model
- DeepStrataAge's own ElasticNet baseline achieves MAE 2.02 vs their DNN's 1.89 (0.13y difference), suggesting the data volume is the primary advantage

## Methodology

### Data Curation
- 17 training cohorts assembled from GEO (11,328 samples, age 10-101)
- Platforms: Illumina HumanMethylation450 (14 cohorts) + MethylationEPIC v1 (3 cohorts)
- Each dataset verified for normalization compatibility via per-CpG mean comparison
- 5 candidate datasets rejected (normalization shift, binned ages, treatment artifacts)

### Evaluation
- **Leave-One-Cohort-Out (LOCO) cross-validation** on 17 training cohorts
- Held-out test on GSE246337 (EPIC v2) — never used during training or tuning
- Metrics: MAE, MedAE, R², Pearson r, bootstrap 95% CI, paired Wilcoxon signed-rank

### Hyperparameter Tuning
- Optuna with TPE sampler, fold-level pruning, 60 trials per model
- LOCO CV as objective (test set excluded via hard assertion)
- Final ElasticNet: `alpha=0.0012, l1_ratio=0.453`

### Features
- 12,234 CpG sites (DeepStrataAge feature set)
- Additional: sex, platform indicator (is_450k), 5 sample-level batch features (mean/std/median beta, % hypo/hypermethylated)
- Population-mean imputation for cross-platform missing CpGs

## Data Bugs Identified

Three critical data issues were found and fixed during development:

1. **GSE196696**: Detection p-values interleaved with beta values in alternating columns (mean beta dropped to 0.13)
2. **GSE196696**: G-CSF mobilized transplant donors with altered cell composition (epigenetic age acceleration of +22 years)
3. **GSE246337**: Sentrix ID / GSM accession order mismatch causing label shuffling (MAE = 24 before fix)

## Training Datasets

| GEO ID | N | Platform | Age | Description |
|--------|---|----------|-----|-------------|
| GSE40279 | 656 | 450K | 19-101 | Hannum et al. 2013 |
| GSE41169 | 95 | 450K | 18-65 | Population study |
| GSE42861 | 335 | 450K | 20-70 | RA study (controls) |
| GSE50660 | 464 | 450K | 38-67 | Smoking cohort |
| GSE51032 | 845 | 450K | 34-72 | EPIC-Italy |
| GSE51057 | 329 | 450K | 35-70 | Menarcheal timing |
| GSE55763 | 2,664 | 450K | 24-75 | LOLIPOP UK |
| GSE56105 | 614 | 450K | 10-75 | BSGS |
| GSE72773 | 310 | 450K | 35-92 | Multi-ethnic |
| GSE72775 | 335 | 450K | 36-90 | Hispanic |
| GSE73103 | 355 | 450K | 14-34 | Young adults |
| GSE87571 | 729 | 450K | 14-94 | Swedish lifespan |
| GSE106648 | 139 | 450K | 20-65 | MS study (controls) |
| GSE125105 | 699 | 450K | 17-87 | MPI Psychiatry |
| GSE132203 | 795 | EPIC v1 | 18-76 | GTP cohort |
| GSE196696 | 570 | EPIC v1 | 19-40 | CIBMTR |
| GSE210255 | 1,394 | EPIC v1 | 21-87 | Multi-ethnic |

Test: GSE246337 (500 samples, EPIC v2, age 18-89)

## Project Structure

```
├── run_definitive_tuned.py     # Main evaluation pipeline (tuned hyperparameters)
├── run_definitive.py           # Evaluation pipeline (default hyperparameters)
├── tune_optuna.py              # Hyperparameter tuning with Optuna
├── src/
│   └── cue_impute.py           # CpG imputation utilities
├── data/
│   ├── processed/              # Parsed cohort parquet files
│   └── zenodo/DeepStratv3/     # DeepStrataAge model weights
├── tuning/                     # Optuna study databases and best params
└── results/                    # Output CSVs, plots, reports
```

## Requirements

```
python >= 3.11
numpy pandas scikit-learn scipy optuna torch matplotlib
```

## Usage

```bash
# Hyperparameter tuning (LOCO CV, test excluded)
python tune_optuna.py --model elasticnet --n-trials 60

# Full evaluation with tuned parameters
python run_definitive_tuned.py
```

## Author

**Maher el Ouahabi** — Senior Data Scientist

## License

MIT

## References

- De Lima Camillo, L.P. et al. (2026). DeepStrataAge: A Deep Learning Model for Stratified Epigenetic Age Prediction. *npj Aging*. DOI: 10.1038/s41514-026-00358-w
- Horvath, S. (2013). DNA methylation age of human tissues and cell types. *Genome Biology*, 14(10), R115.
- Hannum, G. et al. (2013). Genome-wide methylation profiles reveal quantitative views of human aging rates. *Molecular Cell*, 49(2), 359-367.
