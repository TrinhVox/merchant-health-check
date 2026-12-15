"""Industry benchmark engine: cohorts, P25/median/P75, fallback rule, health score."""
import numpy as np
import pandas as pd

from . import config as C


def _level_name(keys):
    return " x ".join(keys) if keys else "ALL"


def benchmark_table(sq: pd.DataFrame, levels=None, indicators=None) -> pd.DataFrame:
    """P25 / median / P75 and cohort size for every cohort at every level, per quarter.

    Only active sellers (>= 1 order in the quarter) form the benchmark population.
    """
    levels = levels or C.COHORT_LEVELS
    indicators = indicators or list(C.INDICATORS)
    active = sq[sq["n_orders"] > 0]
    frames = []
    for keys in levels:
        g = active.groupby(["quarter", *keys], observed=True)
        stats = g[indicators].quantile([0.25, 0.5, 0.75]).unstack()
        stats.columns = [f"{ind}_p{int(q * 100)}" for ind, q in stats.columns]
        stats["cohort_size"] = g.size()
        stats = stats.reset_index()
        stats["level"] = _level_name(keys)
        stats["level_rank"] = levels.index(keys)
        frames.append(stats)
    return pd.concat(frames, ignore_index=True)


def assign_cohorts(sq: pd.DataFrame, levels=None, min_size=None) -> pd.DataFrame:
    """For each seller-quarter pick the finest cohort level with at least min_size active sellers."""
    levels = levels or C.COHORT_LEVELS
    min_size = min_size or C.MIN_COHORT_SIZE
    sq = sq.copy()
    active = sq[sq["n_orders"] > 0]
    sq["cohort_level"] = np.nan
    sq["cohort_size"] = np.nan
    for rank, keys in enumerate(levels):
        sizes = active.groupby(["quarter", *keys], observed=True).size().rename("_n").reset_index()
        merged = sq[["quarter", *keys]].merge(sizes, on=["quarter", *keys], how="left")
        ok = (merged["_n"].values >= min_size) & sq["cohort_level"].isna().values
        if not keys:  # the ALL level always qualifies
            ok = sq["cohort_level"].isna().values
        sq.loc[ok, "cohort_level"] = rank
        sq.loc[ok, "cohort_size"] = merged.loc[ok, "_n"].values
    sq["cohort_level"] = sq["cohort_level"].astype(int)
    sq["cohort_name"] = sq["cohort_level"].map(lambda r: _level_name(levels[r]))
    return sq


def score_indicators(sq: pd.DataFrame, levels=None, indicators=None) -> pd.DataFrame:
    """Percentile score 0-100 of each indicator within the seller's assigned cohort.

    Higher score = healthier, so 'lower is better' indicators are flipped.
    Health score = mean of the available indicator scores.
    """
    levels = levels or C.COHORT_LEVELS
    indicators = indicators or C.INDICATORS
    sq = sq.copy()
    active_mask = sq["n_orders"] > 0
    for ind, higher_better in indicators.items():
        col = f"score_{ind}"
        sq[col] = np.nan
        for rank, keys in enumerate(levels):
            rows = active_mask & (sq["cohort_level"] == rank)
            if not rows.any():
                continue
            # rank against all active sellers in the cohort at that level
            pop = sq.loc[active_mask, ["quarter", *keys, ind]].copy()
            pop["_pct"] = pop.groupby(["quarter", *keys], observed=True)[ind].rank(pct=True)
            idx = sq.index[rows]
            sq.loc[idx, col] = pop.loc[idx, "_pct"].values
        if not higher_better:
            sq[col] = 1 - sq[col]
        sq[col] = (100 * sq[col]).round(1)
    score_cols = [f"score_{i}" for i in indicators]
    sq["health_score"] = sq[score_cols].mean(axis=1).round(1)
    return sq


def band_status(value, p25, p75, higher_better=True):
    """Plain-language position against the peer range."""
    if pd.isna(value) or pd.isna(p25):
        return "no data"
    if higher_better:
        return "below peers" if value < p25 else "ahead of peers" if value > p75 else "in line"
    return "worse than peers" if value > p75 else "better than peers" if value < p25 else "in line"


def stability_table(bench: pd.DataFrame, indicator="gmv") -> pd.DataFrame:
    """Quarter-to-quarter % change of the median, per cohort, at the finest level."""
    finest = bench[bench["level_rank"] == 0].copy()
    keys = [c for c in C.COHORT_LEVELS[0]]
    finest = finest.sort_values("quarter")
    finest[f"{indicator}_p50_change"] = finest.groupby(keys, observed=True)[f"{indicator}_p50"].pct_change()
    return finest[["quarter", *keys, "cohort_size", f"{indicator}_p50", f"{indicator}_p50_change"]]
