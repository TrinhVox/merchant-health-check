"""Decline-risk models and the out-of-time (rolling) back-test."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config as C
from .metrics import auc_gini_ks

NUMERIC = [
    "gmv", "n_orders", "n_items", "aov", "late_rate", "cancel_rate", "avg_review",
    "gmv_prev", "n_orders_prev", "gmv_growth", "tenure_q", "active_quarters_to_date",
    "health_score",
]
CATEGORICAL = ["category_group", "region", "sales_band"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "decline"


def make_models(pos_weight: float = 1.0) -> dict:
    """Three models sharing one preprocessing step. pos_weight = n_negative / n_positive."""
    def pre(scale):
        num = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
        if scale:
            num.append(("scale", StandardScaler()))
        return ColumnTransformer([
            ("num", Pipeline(num), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL),
        ])

    return {
        "Logistic regression": Pipeline([
            ("pre", pre(scale=True)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "Random forest": Pipeline([
            ("pre", pre(scale=False)),
            ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                           class_weight="balanced", n_jobs=-1,
                                           random_state=C.RANDOM_STATE)),
        ]),
        "XGBoost": Pipeline([
            ("pre", pre(scale=False)),
            ("clf", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                  subsample=0.8, colsample_bytree=0.8,
                                  scale_pos_weight=pos_weight, eval_metric="auc",
                                  random_state=C.RANDOM_STATE, n_jobs=-1)),
        ]),
    }


def rolling_backtest(df: pd.DataFrame, test_quarters=None, min_train_quarters=2):
    """Train on all snapshots before quarter t, test on snapshot t, for each t.

    Snapshot s has its label in quarter s+1, so when we stand at the end of quarter t
    the labels for snapshots <= t-1 are known. Training on snapshots < t is therefore
    exactly what would have been possible in real time.

    Returns (metrics per model per quarter, predictions on every test quarter).
    """
    df = df[df["label_eligible"]].copy()
    quarters = sorted(df["quarter"].unique())
    test_quarters = test_quarters or quarters[min_train_quarters:]
    metric_rows, preds = [], []
    for t in test_quarters:
        train, test = df[df["quarter"] < t], df[df["quarter"] == t]
        if train[TARGET].nunique() < 2 or test[TARGET].nunique() < 2:
            continue
        pos_w = (train[TARGET] == 0).sum() / max((train[TARGET] == 1).sum(), 1)
        for name, model in make_models(pos_w).items():
            model.fit(train[FEATURES], train[TARGET].astype(int))
            p = model.predict_proba(test[FEATURES])[:, 1]
            m = auc_gini_ks(test[TARGET].astype(int), p)
            metric_rows.append({"model": name, "test_quarter": str(t), "n_train": len(train),
                                "n_test": len(test), "bad_rate_test": test[TARGET].mean(), **m})
            preds.append(pd.DataFrame({
                "seller_id": test["seller_id"].values, "quarter": str(t), "model": name,
                "y": test[TARGET].astype(int).values, "score": p,
                "region": test["region"].values, "sales_band": test["sales_band"].values,
            }))
    return pd.DataFrame(metric_rows), pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()


def fit_final(df: pd.DataFrame, model_name="XGBoost", train_until=None):
    """Fit one model on all eligible snapshots up to (and including) train_until."""
    d = df[df["label_eligible"]]
    if train_until is not None:
        d = d[d["quarter"] <= pd.Period(train_until)]
    pos_w = (d[TARGET] == 0).sum() / max((d[TARGET] == 1).sum(), 1)
    model = make_models(pos_w)[model_name]
    model.fit(d[FEATURES], d[TARGET].astype(int))
    return model


def feature_names(model) -> list:
    return list(model.named_steps["pre"].get_feature_names_out())


def segment_performance(preds: pd.DataFrame, by: str) -> pd.DataFrame:
    """AUC/Gini/KS per segment (e.g. region, sales_band): the bias check."""
    rows = []
    for (model, seg), g in preds.groupby(["model", by]):
        if g["y"].nunique() < 2 or len(g) < 30:
            continue
        rows.append({"model": model, by: seg, "n": len(g), "bad_rate": g["y"].mean(),
                     **auc_gini_ks(g["y"], g["score"])})
    return pd.DataFrame(rows)
