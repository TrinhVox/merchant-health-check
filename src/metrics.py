"""Model validation metrics used in credit risk: AUC, Gini, KS, PSI, WoE/IV."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def auc_gini_ks(y_true, y_score) -> dict:
    """AUC, Gini (= 2*AUC - 1) and KS (max gap between the cumulative good/bad distributions)."""
    auc = roc_auc_score(y_true, y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return {"auc": auc, "gini": 2 * auc - 1, "ks": float(np.max(tpr - fpr))}


def ks_curve(y_true, y_score, n_points=100) -> pd.DataFrame:
    """Cumulative % of bads and goods by score threshold, for the KS plot."""
    df = pd.DataFrame({"y": np.asarray(y_true), "s": np.asarray(y_score)}).sort_values("s", ascending=False)
    df["cum_bad"] = df["y"].cumsum() / df["y"].sum()
    df["cum_good"] = (1 - df["y"]).cumsum() / (1 - df["y"]).sum()
    df["pct_population"] = np.arange(1, len(df) + 1) / len(df)
    step = max(len(df) // n_points, 1)
    return df.iloc[::step][["pct_population", "cum_bad", "cum_good"]].reset_index(drop=True)


def psi(expected, actual, bins=10) -> float:
    """Population Stability Index between a baseline (expected) and a new (actual) distribution.

    Rule of thumb: < 0.10 stable, 0.10-0.25 watch, > 0.25 significant shift.
    Bins are deciles of the baseline.
    """
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return float("nan")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_label(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    return "stable" if value < 0.10 else "watch" if value < 0.25 else "significant shift"


def woe_iv(x, y, bins=5) -> tuple[pd.DataFrame, float]:
    """Weight of Evidence table and Information Value for one numeric feature.

    y = 1 is 'bad' (decline). WoE = ln(%good / %bad) per bin.
    IV rule of thumb: < 0.02 useless, 0.02-0.1 weak, 0.1-0.3 medium, > 0.3 strong.
    """
    df = pd.DataFrame({"x": x, "y": y})
    # keep the bins in numeric order (low -> high), with missing values as their own last bin
    df["bin"] = pd.qcut(df["x"], bins, duplicates="drop").cat.add_categories("missing").fillna("missing")
    t = df.groupby("bin", observed=True).agg(n=("y", "size"), bad=("y", "sum"))
    t.index = t.index.astype(str)
    t["good"] = t["n"] - t["bad"]
    pg = (t["good"] / t["good"].sum()).clip(lower=1e-6)
    pb = (t["bad"] / t["bad"].sum()).clip(lower=1e-6)
    t["bad_rate"] = t["bad"] / t["n"]
    t["woe"] = np.log(pg / pb)
    t["iv_part"] = (pg - pb) * t["woe"]
    return t.reset_index(), float(t["iv_part"].sum())
