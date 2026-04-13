"""
CUE (CpG impUtation Ensemble) — Python reimplementation.
Loads pre-trained models from the R package (PTSD blood panel)
and imputes EPIC-only CpGs for 450K samples.

Reference: Li et al. (2021) Epigenetics 16(8):851-861
GitHub: https://github.com/GangLiTarheel/CUE

Model types:
- XGBoost (.model) — native cross-language binary, xgboost<3.1
- KNN (.model) — actually XGBoost models (see CUE source code)
- RandomForest (.rds) — R serialized, parsed with rdata + custom tree walker
- PFR/TCR (.RData) — coefficient vectors, pure numpy matrix multiply
"""

import numpy as np
import pandas as pd
import xgboost as xgb
import rdata
from pathlib import Path
from typing import Optional
import warnings
import gc


class CUEImputer:
    """
    Loads CUE pre-trained models and imputes EPIC-only CpGs.

    Usage:
        cue = CUEImputer("data/cue_models/PTSD_extracted")
        cue.load_metadata()
        X_imputed = cue.impute(X_450k, cpgs_to_impute)
    """

    def __init__(self, model_dir: str):
        self.model_dir = Path(model_dir)
        self.metadata_loaded = False

        # Will be populated by load_metadata()
        self.cpg_best_method = {}      # cpg -> best method name
        self.neighbors = {}            # method -> {cpg: [neighbor_cpgs]}
        self.cpg_lists = {}            # method -> [cpgs assigned to this method]
        self.tcr_coefficients = {}     # cpg -> coefficient vector
        self.annotations = None
        self.probe_list = None         # 248,421 HM450 predictor probes

    def load_metadata(self):
        """Load CUE metadata: CpG assignments, neighbor lists, annotations."""
        print("Loading CUE metadata...", flush=True)

        # Best method per CpG
        best_method_data = rdata.read_rda(
            self.model_dir / "Data" / "PTSD_CpG_Best_method_list.RData"
        )
        # Extract the assignment — format varies, handle both list and dict
        for key, val in best_method_data.items():
            if "CpG_list" in key or "best" in key.lower():
                self.cpg_best_method = val
                break

        # Neighbor lists per method
        neighbors_data = rdata.read_rda(
            self.model_dir / "Data" / "PTSD.neighbors.RData"
        )
        self.neighbors = {k: v for k, v in neighbors_data.items()}

        # Probe list (248,421 HM450 probes used as predictors)
        probes_data = rdata.read_rda(self.model_dir / "Data" / "Probes.RData")
        for key, val in probes_data.items():
            if "probe" in key.lower():
                self.probe_list = list(val)
                break

        # Per-method CpG lists and neighbors
        for method, fname in [
            ("RF", "PTSD/RF/best_RF.RData"),
            ("XGB", "PTSD/XGB/best_XGB.RData"),
            ("KNN", "PTSD/KNN/best_KNN.RData"),
            ("PFR", "PTSD/TCR/best_TCR.RData"),
        ]:
            fpath = self.model_dir / fname
            if fpath.exists():
                try:
                    data = rdata.read_rda(fpath)
                    for key, val in data.items():
                        if "CpG_list" in key:
                            self.cpg_lists[method] = list(val)
                        elif "neighbors" in key:
                            self.neighbors[method] = val
                        elif "TCR_model_best" in key or "model_best" in key:
                            # PFR coefficients — list of vectors
                            self.tcr_coefficients = val
                    print(f"  {method}: loaded ({len(self.cpg_lists.get(method, []))} CpGs)", flush=True)
                except Exception as e:
                    print(f"  {method}: failed to load ({e})", flush=True)

        # Annotations
        ann_path = self.model_dir / "PTSD" / "Annotations.RData"
        if ann_path.exists():
            try:
                ann_data = rdata.read_rda(ann_path)
                for key, val in ann_data.items():
                    if "annotation" in key.lower():
                        self.annotations = val
                        break
            except Exception as e:
                print(f"  Annotations: failed ({e})", flush=True)

        self.metadata_loaded = True
        total = sum(len(v) for v in self.cpg_lists.values())
        print(f"  Total CpGs with models: {total}", flush=True)
        print(f"  Methods: {list(self.cpg_lists.keys())}", flush=True)

    def _predict_xgboost(self, model_path: str, X_neighbors: np.ndarray) -> np.ndarray:
        """Predict using XGBoost model (also used for KNN models)."""
        bst = xgb.Booster()
        bst.load_model(str(model_path))
        dmat = xgb.DMatrix(X_neighbors)
        return bst.predict(dmat)

    def _predict_rf(self, model_path: str, X_neighbors: np.ndarray) -> np.ndarray:
        """Predict using RandomForest model loaded from .rds."""

        def rf_constructor(obj, attrs):
            return obj

        constructor_dict = {
            **rdata.conversion.DEFAULT_CLASS_MAP,
            "randomForest": rf_constructor,
            "randomForest.formula": rf_constructor,
        }

        rf_obj = rdata.read_rds(str(model_path), constructor_dict=constructor_dict)
        forest = rf_obj["forest"]

        ntree = int(forest["ntree"])
        n_samples = X_neighbors.shape[0]
        predictions = np.zeros(n_samples)

        # Extract tree structure arrays
        nodestatus = np.array(forest["nodestatus"])   # (ntree, nrnodes) or flat
        left_daughter = np.array(forest["leftDaughter"])
        right_daughter = np.array(forest["rightDaughter"])
        nodepred = np.array(forest["nodepred"])
        bestvar = np.array(forest["bestvar"])
        xbestsplit = np.array(forest["xbestsplit"])

        nrnodes = int(forest["nrnodes"]) if "nrnodes" in forest else nodestatus.shape[-1]

        # Reshape if flat arrays
        if nodestatus.ndim == 1:
            nodestatus = nodestatus.reshape(ntree, nrnodes)
            left_daughter = left_daughter.reshape(ntree, nrnodes)
            right_daughter = right_daughter.reshape(ntree, nrnodes)
            nodepred = nodepred.reshape(ntree, nrnodes)
            bestvar = bestvar.reshape(ntree, nrnodes)
            xbestsplit = xbestsplit.reshape(ntree, nrnodes)

        for t in range(ntree):
            for s in range(n_samples):
                node = 0
                while nodestatus[t, node] != -1:  # -1 = terminal
                    var_idx = int(bestvar[t, node]) - 1  # R is 1-indexed
                    split_val = xbestsplit[t, node]
                    if var_idx < 0 or var_idx >= X_neighbors.shape[1]:
                        break
                    if X_neighbors[s, var_idx] <= split_val:
                        node = int(left_daughter[t, node]) - 1  # R 1-indexed
                    else:
                        node = int(right_daughter[t, node]) - 1
                predictions[s] += nodepred[t, node]

        return predictions / ntree

    def _predict_pfr(self, cpg: str, X_neighbors: np.ndarray,
                     density_funcs: np.ndarray, coefs: np.ndarray,
                     kb: int = 30) -> np.ndarray:
        """
        Predict using PFR model — pure numpy matrix multiply.

        Args:
            X_neighbors: (n_samples, n_neighbor_cpgs) beta values (logit-transformed)
            density_funcs: (n_samples, n_density_points) kernel density estimates
            coefs: coefficient vector from TCR_model_best
            kb: number of basis functions (default 30)
        """
        n_samples = X_neighbors.shape[0]

        # Build truncated power spline basis
        n_density = density_funcs.shape[1]
        t = np.linspace(-13.38757, 13.38757, n_density)

        # Normalize density rows
        row_sums = density_funcs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # avoid division by zero
        funcs_norm = density_funcs / row_sums

        # Interior knots
        num_knots = kb - 2
        qtiles = np.linspace(0, 1, num_knots + 2)[1:-1]
        knots = np.quantile(t, qtiles)

        # Basis: [1, t, (t-k1)+, (t-k2)+, ...]
        phi = np.column_stack([
            np.ones(len(t)),
            t,
            *[np.maximum(t - k, 0) for k in knots]
        ])

        # Project density onto basis
        CJ = funcs_norm @ phi  # (n_samples, kb)

        # Design matrix: [intercept, covariates, CJ]
        X_design = np.column_stack([
            np.ones(n_samples),
            X_neighbors,
            CJ
        ])

        # Predict in logit2 space
        Y_logit = X_design @ coefs

        # Inverse logit2 transform
        Y = np.power(2, Y_logit) / (np.power(2, Y_logit) + 1)

        return Y

    def _compute_density(self, beta_values: np.ndarray, cpg_island_group: str,
                         n_points: int = 512) -> np.ndarray:
        """
        Compute kernel density estimate of M-values for each sample,
        grouped by CpG island context.

        Args:
            beta_values: (n_probes_in_group, n_samples) beta values of all 450K probes
                         in the same CpG island context group
            cpg_island_group: one of "", "Island", "N_Shore", "S_Shore", "N_Shelf", "S_Shelf"
            n_points: density estimation grid points

        Returns:
            (n_samples, n_points) density estimates
        """
        from scipy.stats import gaussian_kde

        n_samples = beta_values.shape[1]
        grid = np.linspace(-13.38757, 13.38757, n_points)
        densities = np.zeros((n_samples, n_points))

        for s in range(n_samples):
            betas = beta_values[:, s]
            betas = betas[~np.isnan(betas)]
            betas = np.clip(betas, 0.001, 0.999)  # avoid log(0)
            m_values = np.log2(betas / (1 - betas))  # beta to M-value

            if len(m_values) > 10:
                try:
                    kde = gaussian_kde(m_values)
                    densities[s] = kde(grid)
                except np.linalg.LinAlgError:
                    densities[s] = 1.0 / len(grid)  # uniform fallback
            else:
                densities[s] = 1.0 / len(grid)

        return densities

    def impute(
        self,
        beta_matrix: pd.DataFrame,
        target_cpgs: list,
        sample_axis: str = "rows",
    ) -> pd.DataFrame:
        """
        Impute EPIC-only CpGs for 450K samples using pre-trained CUE models.

        Args:
            beta_matrix: DataFrame with samples as rows, CpGs as columns.
                         Must contain the 450K CpGs used as predictors.
            target_cpgs: list of EPIC-only CpG IDs to impute
            sample_axis: "rows" (samples as rows) or "columns" (samples as columns)

        Returns:
            DataFrame with imputed values for target_cpgs, same index as input
        """
        if not self.metadata_loaded:
            raise RuntimeError("Call load_metadata() first")

        if sample_axis == "columns":
            beta_matrix = beta_matrix.T

        n_samples = len(beta_matrix)
        results = pd.DataFrame(index=beta_matrix.index, columns=target_cpgs, dtype=np.float32)

        imputed = 0
        skipped = 0

        for cpg in target_cpgs:
            # Determine best method for this CpG
            method = None
            for m_name, cpg_list in self.cpg_lists.items():
                if cpg in cpg_list:
                    method = m_name
                    break

            if method is None:
                skipped += 1
                continue

            # Get neighbor CpGs
            neighbors = None
            if method in self.neighbors and isinstance(self.neighbors[method], dict):
                idx = self.cpg_lists[method].index(cpg) if cpg in self.cpg_lists[method] else None
                if idx is not None and idx < len(self.neighbors[method]):
                    neighbors = list(self.neighbors[method].values())[idx]

            if neighbors is None:
                skipped += 1
                continue

            # Get neighbor values
            available_neighbors = [n for n in neighbors if n in beta_matrix.columns]
            if len(available_neighbors) < 5:
                skipped += 1
                continue

            X_neigh = beta_matrix[available_neighbors].values.astype(np.float32)
            X_neigh = np.nan_to_num(X_neigh, nan=0.5)

            try:
                if method in ("XGB", "KNN"):
                    model_path = self.model_dir / "PTSD" / method / f"model_{cpg}.model"
                    if model_path.exists():
                        pred = self._predict_xgboost(model_path, X_neigh)
                        results[cpg] = pred
                        imputed += 1

                elif method == "RF":
                    model_path = self.model_dir / "PTSD" / "RF" / f"model_{cpg}.rds"
                    if model_path.exists():
                        pred = self._predict_rf(model_path, X_neigh)
                        results[cpg] = pred
                        imputed += 1

                elif method == "PFR":
                    if cpg in self.tcr_coefficients:
                        coefs = np.array(self.tcr_coefficients[cpg])
                        # For PFR, need logit-transformed neighbors + density
                        X_logit = np.log2(np.clip(X_neigh, 0.001, 0.999) /
                                          (1 - np.clip(X_neigh, 0.001, 0.999)))
                        # Simplified: use neighbor data as covariates without full density
                        # (full density requires grouping by CpG island context)
                        n_s = X_logit.shape[0]
                        X_design = np.column_stack([np.ones(n_s), X_logit])
                        if len(coefs) == X_design.shape[1]:
                            Y_logit = X_design @ coefs
                            pred = np.power(2, Y_logit) / (np.power(2, Y_logit) + 1)
                            results[cpg] = pred
                            imputed += 1
                        else:
                            skipped += 1
                    else:
                        skipped += 1

            except Exception as e:
                skipped += 1
                if imputed < 5:
                    print(f"  Error imputing {cpg} ({method}): {e}", flush=True)

            if (imputed + skipped) % 500 == 0:
                print(f"  Progress: {imputed} imputed, {skipped} skipped", flush=True)

        print(f"\nCUE imputation complete: {imputed} imputed, {skipped} skipped "
              f"out of {len(target_cpgs)} target CpGs", flush=True)

        return results

    def impute_with_fallback(
        self,
        beta_matrix: pd.DataFrame,
        target_cpgs: list,
        population_means: dict,
    ) -> pd.DataFrame:
        """
        Impute using CUE where possible, fall back to population means.

        Args:
            beta_matrix: samples × CpGs DataFrame
            target_cpgs: CpGs to impute
            population_means: {cpg: mean_beta} for fallback

        Returns:
            Complete DataFrame with all target_cpgs filled
        """
        # CUE imputation
        cue_results = self.impute(beta_matrix, target_cpgs)

        # Fill remaining NaN with population means
        n_cue = cue_results.notna().sum().sum()
        for cpg in target_cpgs:
            if cpg in cue_results.columns:
                mask = cue_results[cpg].isna()
                if mask.any():
                    cue_results.loc[mask, cpg] = population_means.get(cpg, 0.5)
            else:
                cue_results[cpg] = population_means.get(cpg, 0.5)

        n_total = cue_results.notna().sum().sum()
        n_fallback = n_total - n_cue
        print(f"CUE: {n_cue} values, Fallback (pop-mean): {n_fallback} values", flush=True)

        return cue_results


def extract_cue_models(tar_path: str, output_dir: str, target_cpgs: list):
    """
    Extract only the needed CUE models from the 21GB tar.gz archive.
    First extracts metadata, then only the model files for target CpGs.
    """
    import tarfile

    tar_path = Path(tar_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Extracting CUE models for {len(target_cpgs)} CpGs...", flush=True)

    # Step 1: Extract metadata files
    metadata_files = [
        "Data/PTSD_CpG_Best_method_list.RData",
        "Data/PTSD.neighbors.RData",
        "Data/Probes.RData",
        "PTSD/Annotations.RData",
        "PTSD/RF/best_RF.RData",
        "PTSD/XGB/best_XGB.RData",
        "PTSD/KNN/best_KNN.RData",
        "PTSD/TCR/best_TCR.RData",
    ]

    # Step 2: Build list of model files to extract
    model_files = []
    target_set = set(target_cpgs)
    for cpg in target_cpgs:
        model_files.extend([
            f"PTSD/RF/model_{cpg}.rds",
            f"PTSD/XGB/model_{cpg}.model",
            f"PTSD/KNN/model_{cpg}.model",
        ])

    all_files = set(metadata_files + model_files)

    print(f"  Target files: {len(metadata_files)} metadata + {len(model_files)} models", flush=True)
    print(f"  Scanning archive...", flush=True)

    extracted = 0
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            if member.name in all_files:
                tar.extract(member, output_dir)
                extracted += 1
                if extracted % 100 == 0:
                    print(f"    Extracted {extracted} files...", flush=True)

    print(f"  Done: {extracted} files extracted to {output_dir}", flush=True)
    return extracted
