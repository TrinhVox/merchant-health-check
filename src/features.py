"""Build the seller x quarter indicator table and the 'decline' label.

Leakage rule: every feature for snapshot quarter t uses only data from quarters <= t.
The label for snapshot t uses only quarter t+1.
"""
import numpy as np
import pandas as pd

from . import config as C

SOUTHEAST = {"RJ", "MG", "ES"}
SOUTH = {"PR", "SC", "RS"}


def region_of(state: str) -> str:
    if state == "SP":
        return "SP"
    if state in SOUTHEAST:
        return "Southeast (ex-SP)"
    if state in SOUTH:
        return "South"
    return "Other"


def seller_quarter_table(oi: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order items to one row per seller per quarter, including empty quarters."""
    q0, q1 = pd.Period(C.FIRST_QUARTER), pd.Period(C.LAST_QUARTER)
    # Keep earlier quarters (2016) so lag/growth features for 2017Q1 have history;
    # rows before FIRST_QUARTER are dropped at the end.
    oi = oi[oi["quarter"] <= q1].copy()
    live = oi[~oi["is_canceled"]]

    g = live.groupby(["seller_id", "quarter"])
    sq = pd.DataFrame({
        "gmv": g["price"].sum(),
        "n_orders": g["order_id"].nunique(),
        "n_items": g.size(),
        "late_rate": g["is_late"].mean(),
        "avg_review": g["review_score"].mean(),
    })
    all_orders = oi.groupby(["seller_id", "quarter"])["order_id"].nunique()
    canceled = oi[oi["is_canceled"]].groupby(["seller_id", "quarter"])["order_id"].nunique()
    cancel_rate = (canceled.reindex(all_orders.index, fill_value=0) / all_orders).rename("cancel_rate")
    sq = sq.join(cancel_rate, how="outer").reset_index()

    # Full grid: every quarter from a seller's first active quarter to the end of the window,
    # so quarters with zero orders exist as rows (needed for growth and for the label).
    first_q = sq.groupby("seller_id")["quarter"].min()
    quarters = pd.period_range(min(first_q.min(), q0), q1, freq="Q")
    grid = pd.DataFrame(
        [(s, q) for s, fq in first_q.items() for q in quarters if q >= fq],
        columns=["seller_id", "quarter"],
    )
    sq = grid.merge(sq, on=["seller_id", "quarter"], how="left")
    num = ["gmv", "n_orders", "n_items", "late_rate", "avg_review", "cancel_rate"]
    sq[num] = sq[num].astype(float)
    sq[["gmv", "n_orders", "n_items"]] = sq[["gmv", "n_orders", "n_items"]].fillna(0)
    sq["aov"] = np.where(sq["n_orders"] > 0, sq["gmv"] / sq["n_orders"].replace(0, np.nan), np.nan)
    sq = sq.sort_values(["seller_id", "quarter"]).reset_index(drop=True)

    # History features (only look backwards)
    grp = sq.groupby("seller_id")
    sq["gmv_prev"] = grp["gmv"].shift(1)
    sq["n_orders_prev"] = grp["n_orders"].shift(1)
    sq["gmv_growth"] = np.where(sq["gmv_prev"] > 0, sq["gmv"] / sq["gmv_prev"] - 1, np.nan)
    sq["tenure_q"] = grp.cumcount() + 1
    sq["active_quarters_to_date"] = grp["n_orders"].transform(lambda s: (s > 0).cumsum())
    sq["is_new_seller"] = sq["gmv_prev"].isna()

    # Location
    loc = oi.drop_duplicates("seller_id").set_index("seller_id")["seller_state"]
    sq["seller_state"] = sq["seller_id"].map(loc)
    sq["region"] = sq["seller_state"].map(region_of)

    sq = sq.merge(dominant_category_to_date(live, quarters), on=["seller_id", "quarter"], how="left")
    sq["category"] = sq.groupby("seller_id")["category"].ffill()
    return sq[sq["quarter"] >= q0].reset_index(drop=True)


def dominant_category_to_date(live: pd.DataFrame, quarters) -> pd.DataFrame:
    """Category with the largest cumulative GMV up to and including each quarter (no look-ahead)."""
    pv = live.pivot_table(index=["seller_id", "quarter"], columns="category",
                          values="price", aggfunc="sum", fill_value=0)
    cum = pv.groupby(level="seller_id").cumsum()
    out = cum.idxmax(axis=1).rename("category").reset_index()
    return out


def add_groups(sq: pd.DataFrame, band_edges=None, top_categories=None):
    """Add category_group and sales_band. Returns (table, band_edges, top_categories).

    Pass the edges/categories learned on training data when applying to new data,
    so the groups stay fixed over time.
    """
    sq = sq.copy()
    active = sq[sq["n_orders"] > 0]
    if top_categories is None:
        top_categories = (active.drop_duplicates("seller_id")["category"]
                          .value_counts().head(C.TOP_N_CATEGORIES).index.tolist())
    sq["category_group"] = np.where(sq["category"].isin(top_categories), sq["category"], "other")

    if band_edges is None:
        qs = np.linspace(0, 1, C.N_SALES_BANDS + 1)[1:-1]
        band_edges = active["gmv"].quantile(qs).round(-1).tolist()
    labels = ["Small", "Medium", "Large"][: C.N_SALES_BANDS]
    sq["sales_band"] = pd.cut(sq["gmv"], [-np.inf, *band_edges, np.inf], labels=labels).astype(str)
    return sq, band_edges, top_categories


def add_decline_label(sq: pd.DataFrame) -> pd.DataFrame:
    """decline = 1 if next quarter has zero orders or GMV drops more than DECLINE_GMV_DROP.

    Rows are eligible only if the seller had >= MIN_ORDERS_FOR_LABEL orders at the snapshot
    and the next quarter is inside the analysis window.
    """
    sq = sq.copy()
    grp = sq.groupby("seller_id")
    sq["gmv_next"] = grp["gmv"].shift(-1)
    sq["n_orders_next"] = grp["n_orders"].shift(-1)
    sq["label_eligible"] = (sq["n_orders"] >= C.MIN_ORDERS_FOR_LABEL) & sq["gmv_next"].notna()
    decline = (sq["n_orders_next"] == 0) | (sq["gmv_next"] < (1 - C.DECLINE_GMV_DROP) * sq["gmv"])
    sq["decline"] = np.where(sq["label_eligible"], decline.astype(int), np.nan)
    return sq
