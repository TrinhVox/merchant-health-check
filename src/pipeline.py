"""Run the whole pipeline end to end and save everything the Dash app reads.

    python -m src.pipeline

The notebooks walk through the same steps with explanations and charts.
"""
import json

import numpy as np
import pandas as pd

from . import config as C
from .benchmark import assign_cohorts, benchmark_table, score_indicators, stability_table
from .data import build_order_items, data_quality_report, load_raw
from .features import add_decline_label, add_groups, seller_quarter_table
from .metrics import ks_curve, psi, psi_label, woe_iv
from .modelling import NUMERIC, fit_final, feature_names, rolling_backtest, segment_performance


def _save(df: pd.DataFrame, path):
    df = df.copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.PeriodDtype):
            df[c] = df[c].astype(str)
    df.to_parquet(path, index=False)


def build_tables():
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dfs = load_raw()
    _save(data_quality_report(dfs), C.PROCESSED_DIR / "data_quality.parquet")
    oi = build_order_items(dfs)
    sq = seller_quarter_table(oi)
    sq, edges, top = add_groups(sq)
    sq = assign_cohorts(sq)
    sq = score_indicators(sq)
    sq = add_decline_label(sq)
    bench = benchmark_table(sq)
    _save(sq, C.PROCESSED_DIR / "seller_quarter.parquet")
    _save(bench, C.PROCESSED_DIR / "benchmarks.parquet")
    _save(stability_table(bench), C.PROCESSED_DIR / "benchmark_stability.parquet")
    meta = {"sales_band_edges": edges, "top_categories": top,
            "min_cohort_size": C.MIN_COHORT_SIZE, "window": [C.FIRST_QUARTER, C.LAST_QUARTER]}
    (C.PROCESSED_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"seller-quarter rows: {len(sq):,} | sellers: {sq.seller_id.nunique():,}")
    return sq


def run_models(sq: pd.DataFrame):
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics, preds = rolling_backtest(sq)
    _save(metrics, C.OUTPUT_DIR / "backtest_metrics.parquet")
    _save(preds, C.OUTPUT_DIR / "backtest_predictions.parquet")
    print(metrics.groupby("model")[["auc", "gini", "ks"]].mean().round(3))

    # KS curves on the last test quarter
    last_q = preds["quarter"].max()
    ks = pd.concat([ks_curve(g["y"], g["score"]).assign(model=m)
                    for m, g in preds[preds["quarter"] == last_q].groupby("model")])
    _save(ks, C.OUTPUT_DIR / "ks_curves.parquet")

    # Segment (bias) checks
    seg = pd.concat([segment_performance(preds, "region").rename(columns={"region": "segment"}).assign(by="region"),
                     segment_performance(preds, "sales_band").rename(columns={"sales_band": "segment"}).assign(by="sales_band")])
    _save(seg, C.OUTPUT_DIR / "segment_performance.parquet")

    # PSI: score distribution of the earliest test quarter vs each later quarter (XGBoost)
    xgb = preds[preds["model"] == "XGBoost"]
    qs = sorted(xgb["quarter"].unique())
    base = xgb.loc[xgb["quarter"] == qs[0], "score"]
    psi_rows = [{"quarter": q, "psi": psi(base, xgb.loc[xgb["quarter"] == q, "score"])} for q in qs]
    # Feature PSI: first vs last eligible snapshot
    elig = sq[sq["label_eligible"]]
    fq, lq = elig["quarter"].min(), elig["quarter"].max()
    feat_psi = [{"feature": f, "psi": psi(elig.loc[elig.quarter == fq, f], elig.loc[elig.quarter == lq, f])}
                for f in NUMERIC]
    psi_df = pd.DataFrame(psi_rows)
    psi_df["status"] = psi_df["psi"].map(psi_label)
    _save(psi_df, C.OUTPUT_DIR / "psi_scores.parquet")
    fp = pd.DataFrame(feat_psi)
    fp["status"] = fp["psi"].map(psi_label)
    _save(fp, C.OUTPUT_DIR / "psi_features.parquet")

    # WoE / IV for numeric features
    iv_rows, woe_tables = [], []
    for f in NUMERIC:
        t, iv = woe_iv(elig[f], elig["decline"].astype(int))
        iv_rows.append({"feature": f, "iv": iv})
        woe_tables.append(t.assign(feature=f))
    _save(pd.DataFrame(iv_rows).sort_values("iv", ascending=False), C.OUTPUT_DIR / "iv.parquet")
    _save(pd.concat(woe_tables), C.OUTPUT_DIR / "woe.parquet")

    # SHAP on the final XGBoost, explained on the last test quarter
    try:
        import shap
        model = fit_final(sq, "XGBoost", train_until=str(pd.Period(last_q) - 1))
        X = sq[(sq["label_eligible"]) & (sq["quarter"].astype(str) == last_q)]
        Xt = model.named_steps["pre"].transform(X[model.feature_names_in_])
        sv = shap.TreeExplainer(model.named_steps["clf"]).shap_values(Xt)
        imp = pd.DataFrame({"feature": feature_names(model), "mean_abs_shap": np.abs(sv).mean(axis=0)})
        _save(imp.sort_values("mean_abs_shap", ascending=False), C.OUTPUT_DIR / "shap_importance.parquet")
    except Exception as e:  # SHAP is a nice-to-have; don't fail the pipeline
        print("SHAP skipped:", e)


if __name__ == "__main__":
    sq = build_tables()
    run_models(sq)
    print("Done. Now run: python app/app.py")
