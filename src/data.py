"""
Data download and preprocessing for epigenetic age clock project.
Downloads public DNA methylation datasets from GEO, extracts beta values
and age metadata, and prepares training matrices.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional
import subprocess
import gzip
import os


# Public GEO datasets with age labels and sufficient sample size
GEO_DATASETS = {
    # Used in DeepStrataAge (their public subsets)
    "GSE196696": {
        "desc": "CIBMTR healthy donors",
        "n": 570,
        "age_range": "18-39",
        "platform": "EPIC",
    },
    "GSE246337": {
        "desc": "Biomarkers of Aging challenge",
        "n": 500,
        "age_range": "18-88",
        "platform": "EPICv2",
    },
    # Classic large public datasets
    "GSE40279": {
        "desc": "Hannum et al. whole blood",
        "n": 656,
        "age_range": "19-101",
        "platform": "450K",
    },
    "GSE87571": {
        "desc": "Swedish whole blood cohort",
        "n": 729,
        "age_range": "14-94",
        "platform": "450K",
    },
    "GSE55763": {
        "desc": "London Life Sciences Cohort",
        "n": 2711,
        "age_range": "18-88",
        "platform": "450K",
    },
    "GSE72773": {
        "desc": "Multi-ethnic whole blood",
        "n": 508,
        "age_range": "18-70",
        "platform": "450K",
    },
    "GSE72775": {
        "desc": "Additional whole blood cohort",
        "n": 335,
        "age_range": "14-92",
        "platform": "450K",
    },
    "GSE115429": {
        "desc": "Vidal-Bralo whole blood",
        "n": 732,
        "age_range": "18-78",
        "platform": "EPIC",
    },
}


def download_geo_matrix(
    geo_id: str,
    output_dir: str = "data/raw",
    force: bool = False,
) -> Path:
    """
    Download processed beta value matrix from GEO.
    Uses GEO's FTP for the series matrix file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gz_file = out_dir / f"{geo_id}_series_matrix.txt.gz"
    txt_file = out_dir / f"{geo_id}_series_matrix.txt"

    if txt_file.exists() and not force:
        print(f"{geo_id}: already downloaded at {txt_file}")
        return txt_file

    # Download from GEO FTP
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{geo_id[:-3]}nnn/{geo_id}/matrix/{geo_id}_series_matrix.txt.gz"
    print(f"Downloading {geo_id} from GEO...")

    try:
        subprocess.run(
            ["wget", "-q", "--timeout=120", "-O", str(gz_file), url],
            check=True,
        )
    except subprocess.CalledProcessError:
        # Some datasets have different naming
        print(f"  Primary URL failed, trying alternative...")
        url_alt = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{geo_id[:-3]}nnn/{geo_id}/matrix/"
        subprocess.run(
            ["wget", "-q", "--timeout=120", "-r", "-l1", "-np", "-nd",
             "-A", "*.txt.gz", "-P", str(out_dir), url_alt],
            check=False,
        )

    # Decompress
    if gz_file.exists():
        print(f"  Decompressing...")
        subprocess.run(["gunzip", "-f", str(gz_file)], check=True)

    if txt_file.exists():
        size_mb = txt_file.stat().st_size / 1024 / 1024
        print(f"  Done: {txt_file} ({size_mb:.1f} MB)")
    else:
        print(f"  WARNING: {txt_file} not found after download")

    return txt_file


def parse_series_matrix(filepath: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Parse a GEO series matrix file to extract:
    1. Beta value matrix (CpGs x samples)
    2. Sample metadata (including age, sex)

    Returns: (beta_df, metadata_df)
    """
    filepath = Path(filepath)
    metadata = {}
    data_lines = []
    in_data = False
    header = None

    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("!Sample_"):
                key = line.split("\t")[0].replace("!Sample_", "")
                values = line.split("\t")[1:]
                values = [v.strip('"') for v in values]
                metadata[key] = values
            elif line.startswith('"ID_REF"') or line.startswith("ID_REF"):
                header = line.replace('"', '').split("\t")
                in_data = True
            elif in_data and not line.startswith("!"):
                if line:
                    data_lines.append(line)

    # Parse metadata
    meta_df = pd.DataFrame(metadata)
    if "geo_accession" in meta_df.columns:
        meta_df = meta_df.set_index("geo_accession")

    # Parse beta values (can be very large)
    if data_lines and header:
        print(f"  Parsing {len(data_lines)} CpG rows...")
        rows = []
        for line in data_lines:
            parts = line.replace('"', '').split("\t")
            rows.append(parts)
        beta_df = pd.DataFrame(rows, columns=header).set_index("ID_REF")
        beta_df = beta_df.apply(pd.to_numeric, errors="coerce")
    else:
        beta_df = pd.DataFrame()

    return beta_df, meta_df


def extract_age_from_metadata(meta_df: pd.DataFrame) -> pd.Series:
    """
    Extract age from GEO metadata. Age can be in various fields
    with various formats depending on the dataset.
    """
    # Common patterns for age in GEO metadata
    age_patterns = [
        "characteristics_ch1",  # Most common
        "age",
        "Age",
    ]

    for col in meta_df.columns:
        if "age" in col.lower() or "characteristics" in col.lower():
            series = meta_df[col]
            # Try to extract numeric age
            ages = series.str.extract(r'(\d+\.?\d*)')[0]
            ages = pd.to_numeric(ages, errors="coerce")
            if ages.notna().sum() > 10:
                return ages

    # Try all characteristics columns
    for col in meta_df.columns:
        if "characteristics" in col.lower():
            series = meta_df[col].astype(str)
            if series.str.contains("age", case=False).any():
                ages = series.str.extract(r'[Aa]ge[:\s]+(\d+\.?\d*)')[0]
                ages = pd.to_numeric(ages, errors="coerce")
                if ages.notna().sum() > 10:
                    return ages

    return pd.Series(dtype=float)


def extract_sex_from_metadata(meta_df: pd.DataFrame) -> pd.Series:
    """Extract sex from GEO metadata. Returns 0=male, 1=female."""
    for col in meta_df.columns:
        series = meta_df[col].astype(str).str.lower()
        if series.str.contains("male|female|sex|gender", case=False).any():
            sex = pd.Series(np.nan, index=meta_df.index)
            sex[series.str.contains("female")] = 1
            sex[series.str.contains(r"^male|[^fe]male", regex=True)] = 0
            if sex.notna().sum() > 10:
                return sex
    return pd.Series(dtype=float)


def prepare_dataset(
    geo_id: str,
    raw_dir: str = "data/raw",
    processed_dir: str = "data/processed",
) -> Optional[Path]:
    """
    Full pipeline: download + parse + extract age/sex + save as parquet.
    Returns path to processed file, or None if failed.
    """
    proc_dir = Path(processed_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)
    out_path = proc_dir / f"{geo_id}.parquet"

    if out_path.exists():
        print(f"{geo_id}: already processed at {out_path}")
        return out_path

    # Download
    matrix_path = download_geo_matrix(geo_id, raw_dir)
    if not matrix_path.exists():
        return None

    # Parse
    print(f"  Parsing {geo_id}...")
    beta_df, meta_df = parse_series_matrix(matrix_path)
    if beta_df.empty:
        print(f"  WARNING: No beta values found in {geo_id}")
        return None

    # Extract age and sex
    ages = extract_age_from_metadata(meta_df)
    sexes = extract_sex_from_metadata(meta_df)

    if ages.notna().sum() < 10:
        print(f"  WARNING: Could not extract age from {geo_id}")
        return None

    # Transpose: samples as rows, CpGs as columns
    beta_t = beta_df.T
    beta_t["age"] = ages.values
    beta_t["sex"] = sexes.values if not sexes.empty else np.nan

    # Drop samples without age
    beta_t = beta_t.dropna(subset=["age"])
    beta_t["geo_id"] = geo_id

    print(f"  {geo_id}: {len(beta_t)} samples, {len(beta_df)} CpGs, "
          f"age range {beta_t['age'].min():.0f}-{beta_t['age'].max():.0f}")

    # Save
    beta_t.to_parquet(out_path)
    print(f"  Saved to {out_path}")

    return out_path


def load_all_datasets(processed_dir: str = "data/processed") -> pd.DataFrame:
    """Load all processed datasets and combine into single DataFrame."""
    proc_dir = Path(processed_dir)
    dfs = []
    for f in sorted(proc_dir.glob("GSE*.parquet")):
        df = pd.read_parquet(f)
        print(f"  Loaded {f.stem}: {len(df)} samples")
        dfs.append(df)

    if not dfs:
        raise FileNotFoundError(f"No processed datasets found in {proc_dir}")

    combined = pd.concat(dfs, axis=0, join="inner")
    print(f"\nCombined: {len(combined)} samples, {len(combined.columns)-3} CpGs")
    return combined
