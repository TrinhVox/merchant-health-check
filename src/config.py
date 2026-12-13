"""Central settings for the project. Change values here, not inside notebooks."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Set OLIST_RAW_DIR=data/sample to run on the fake test data
RAW_DIR = ROOT / os.environ.get("OLIST_RAW_DIR", "data/raw")
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

# --- Analysis window -------------------------------------------------------
# Olist orders are sparse in 2016 and the data stops part-way through 2018Q3,
# so only full, reasonably populated quarters are used.
FIRST_QUARTER = "2017Q1"
LAST_QUARTER = "2018Q2"  # last quarter that is fully observed

# --- Benchmark engine ------------------------------------------------------
MIN_COHORT_SIZE = 30  # cohorts smaller than this fall back to a coarser level
TOP_N_CATEGORIES = 12  # remaining categories are grouped as "other"
N_SALES_BANDS = 3  # Small / Medium / Large (fixed GMV cut-offs, see features.py)

# Fallback hierarchy, finest first. "ALL" means every active seller in the quarter.
COHORT_LEVELS = [
    ["category_group", "sales_band", "region"],
    ["category_group", "sales_band"],
    ["category_group"],
    [],
]

# Indicators shown in the health check: name -> True if higher is better
INDICATORS = {
    "gmv": True,
    "gmv_growth": True,
    "n_orders": True,
    "aov": True,
    "late_rate": False,
    "cancel_rate": False,
    "avg_review": True,
}

# --- Risk label ("merchant decline") ---------------------------------------
MIN_ORDERS_FOR_LABEL = 5  # only score sellers with real activity at the snapshot
DECLINE_GMV_DROP = 0.5  # decline = zero orders next quarter OR GMV falls > 50%

RANDOM_STATE = 42
