"""Merchant Health Check dashboard.

Reads only the files written by `python -m src.pipeline` (or the notebooks).
It never retrains anything, so it starts fast.

    python app/app.py   ->  http://127.0.0.1:8050
"""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dash_table, dcc, html
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src.benchmark import band_status  # noqa: E402

# ---------------------------------------------------------------- style
SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES = {"Logistic regression": "#257de0", "Random forest": "#f47230", "XGBoost": "#00b894"}
BLUE, BAND = "#257de0", "#cce3fd"
STATUS = {"stable": "#0aac23", "watch": "#fbb315", "significant shift": "#dc3c3d", "n/a": "#999999"}
ICON = {"stable": "●", "watch": "▲", "significant shift": "■", "n/a": "–"}
LABELS = {"gmv": "GMV (BRL)", "gmv_growth": "GMV growth q/q", "n_orders": "Orders",
          "aov": "Avg order value (BRL)", "late_rate": "Late delivery rate",
          "cancel_rate": "Cancellation rate", "avg_review": "Avg review (1-5)"}


def layout_defaults(fig, height=380, **kw):
    fig.update_layout(template="simple_white", height=height, paper_bgcolor=SURFACE,
                      plot_bgcolor=SURFACE, font=dict(family="Inter, Arial", color=TEXT, size=13),
                      margin=dict(l=60, r=20, t=50, b=40), hoverlabel=dict(bgcolor="white"), **kw)
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=TEXT_2))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, linecolor=GRID, tickfont=dict(color=TEXT_2))
    return fig


def table(df, page_size=12):
    df = df.copy()
    for c in df.select_dtypes("number"):
        df[c] = df[c].round(3)
    return dash_table.DataTable(
        df.to_dict("records"), [{"name": c, "id": c} for c in df.columns],
        page_size=page_size, sort_action="native", filter_action="native",
        style_table={"overflowX": "auto"},
        style_cell={"fontFamily": "Inter, Arial", "fontSize": 13, "padding": "6px", "textAlign": "left"},
        style_header={"fontWeight": 600, "backgroundColor": "#f5f5f5"},
    )


# ---------------------------------------------------------------- data
def read(path):
    return pd.read_parquet(path) if path.exists() else None


P, O = C.PROCESSED_DIR, C.OUTPUT_DIR
sq = read(P / "seller_quarter.parquet")
bench = read(P / "benchmarks.parquet")
stab = read(P / "benchmark_stability.parquet")
dq = read(P / "data_quality.parquet")
bt = read(O / "backtest_metrics.parquet")
ks = read(O / "ks_curves.parquet")
shap_imp = read(O / "shap_importance.parquet")
psi_s, psi_f = read(O / "psi_scores.parquet"), read(O / "psi_features.parquet")
seg, iv = read(O / "segment_performance.parquet"), read(O / "iv.parquet")
meta = json.loads((P / "meta.json").read_text()) if (P / "meta.json").exists() else {}
method_md = (ROOT / "docs" / "methodology.md")
method_md = method_md.read_text() if method_md.exists() else ""

app = Dash(__name__, title="Merchant Health Check")

DATA_READY = sq is not None
if DATA_READY:
    quarters = sorted(sq["quarter"].unique())
    seller_options = (sq[sq["n_orders"] > 0].groupby("seller_id")["gmv"].sum()
                      .sort_values(ascending=False).index.tolist())
LEVEL_KEYS = {(" x ".join(k) if k else "ALL"): k for k in C.COHORT_LEVELS}


# ---------------------------------------------------------------- tab 1: health check
def tab_health():
    return html.Div([
        html.P("Pick a seller and a quarter to see each indicator against its peer cohort "
               "(grey band = P25 to P75, line = median, dot = this seller).", style={"color": TEXT_2}),
        html.Div(style={"display": "flex", "gap": 16}, children=[
            html.Div(dcc.Dropdown(seller_options, seller_options[0], id="seller", clearable=False), style={"flex": 2}),
            html.Div(dcc.Dropdown(quarters, quarters[-1], id="hc-quarter", clearable=False), style={"flex": 1}),
        ]),
        html.Div(id="hc-header", style={"margin": "16px 0"}),
        dcc.Graph(id="hc-chart"),
        html.Div(id="hc-table"),
    ])


@app.callback(Output("hc-header", "children"), Output("hc-chart", "figure"), Output("hc-table", "children"),
              Input("seller", "value"), Input("hc-quarter", "value"))
def update_health(seller, quarter):
    row = sq[(sq.seller_id == seller) & (sq.quarter == quarter)]
    if row.empty or row.iloc[0]["n_orders"] == 0:
        msg = html.P("This seller had no orders in this quarter (or wasn't trading yet).")
        return msg, layout_defaults(go.Figure(), 200), None
    r = row.iloc[0]
    keys = C.COHORT_LEVELS[int(r["cohort_level"])]
    b = bench[(bench.level_rank == r["cohort_level"]) & (bench.quarter == quarter)]
    for k in keys:
        b = b[b[k] == r[k]]
    b = b.iloc[0]
    cohort_desc = ", ".join(f"{k} = {r[k]}" for k in keys) or "all active sellers"
    fallback = int(r["cohort_level"]) > 0
    header = html.Div(style={"display": "flex", "gap": 32, "alignItems": "center"}, children=[
        html.Div([html.Div("Health score", style={"color": TEXT_2}),
                  html.Div(f"{r['health_score']:.0f} / 100", style={"fontSize": 40, "fontWeight": 600})]),
        html.Div([html.Div(f"Peer cohort: {cohort_desc}"),
                  html.Div(f"{int(r['cohort_size'])} sellers"
                           + (" · fell back to a broader cohort (finer one had < "
                              f"{C.MIN_COHORT_SIZE} sellers)" if fallback else ""), style={"color": TEXT_2})]),
    ])

    inds = list(C.INDICATORS)
    fig = make_subplots(rows=len(inds), cols=1, subplot_titles=[LABELS[i] for i in inds], vertical_spacing=0.6 / len(inds))
    rows = []
    for n, ind in enumerate(inds, start=1):
        p25, p50, p75, v = b[f"{ind}_p25"], b[f"{ind}_p50"], b[f"{ind}_p75"], r[ind]
        fig.add_trace(go.Scatter(x=[p25, p75], y=[0, 0], mode="lines", line=dict(color=BAND, width=14),
                                 hovertemplate="P25 to P75: %{x:.3g}<extra></extra>"), row=n, col=1)
        fig.add_trace(go.Scatter(x=[p50], y=[0], mode="markers", marker=dict(symbol="line-ns", size=22,
                                 line=dict(width=2, color=TEXT_2)), hovertemplate="Median %{x:.3g}<extra></extra>"),
                      row=n, col=1)
        if pd.notna(v):
            fig.add_trace(go.Scatter(x=[v], y=[0], mode="markers", marker=dict(size=12, color=BLUE,
                                     line=dict(width=2, color="white")), hovertemplate="This seller %{x:.3g}<extra></extra>"),
                          row=n, col=1)
        vals = [x for x in (p25, p50, p75, v) if pd.notna(x)]
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.08 or max(abs(hi), 1) * 0.1
        fig.update_xaxes(range=[lo - pad, hi + pad], row=n, col=1)
        fig.update_yaxes(visible=False, row=n, col=1)
        rows.append({"indicator": LABELS[ind], "seller": v, "P25": p25, "median": p50, "P75": p75,
                     "score (0-100)": r[f"score_{ind}"],
                     "status": band_status(v, p25, p75, C.INDICATORS[ind])})
    layout_defaults(fig, height=135 * len(inds), showlegend=False)
    fig.update_yaxes(showgrid=False)
    return header, fig, table(pd.DataFrame(rows))


# ---------------------------------------------------------------- tab 2: benchmark explorer
def tab_bench():
    cats = sorted(sq["category_group"].dropna().unique())
    return html.Div([
        html.Div(style={"display": "flex", "gap": 16}, children=[
            html.Div(dcc.Dropdown(quarters, quarters[-1], id="be-quarter", clearable=False), style={"flex": 1}),
            html.Div(dcc.Dropdown(list(LEVEL_KEYS), list(LEVEL_KEYS)[0], id="be-level", clearable=False), style={"flex": 2}),
            html.Div(dcc.Dropdown(list(C.INDICATORS), "gmv", id="be-ind", clearable=False), style={"flex": 1}),
        ]),
        dcc.Graph(id="be-sizes"),
        html.Div(id="be-coverage", style={"margin": "8px 0 16px", "color": TEXT_2}),
        html.H4("Benchmark table"),
        html.Div(id="be-table"),
        html.H4("Stability of the ranges over time"),
        dcc.Dropdown(cats, cats[0], id="be-cat", clearable=False, style={"maxWidth": 400}),
        dcc.Graph(id="be-stab"),
    ])


@app.callback(Output("be-sizes", "figure"), Output("be-coverage", "children"), Output("be-table", "children"),
              Input("be-quarter", "value"), Input("be-level", "value"), Input("be-ind", "value"))
def update_bench(quarter, level, ind):
    b = bench[(bench.quarter == quarter) & (bench.level == level)].copy()
    keys = LEVEL_KEYS[level]
    b["cohort"] = b[keys].astype(str).agg(" | ".join, axis=1) if keys else "ALL"
    b = b.sort_values("cohort_size", ascending=False)
    fig = go.Figure(go.Bar(x=b["cohort"], y=b["cohort_size"], marker_color=BLUE,
                           marker=dict(cornerradius=4), hovertemplate="%{x}<br>%{y} sellers<extra></extra>"))
    fig.add_hline(y=C.MIN_COHORT_SIZE, line_dash="dash", line_color=TEXT_2,
                  annotation_text=f"minimum cohort size = {C.MIN_COHORT_SIZE}", annotation_position="top right")
    layout_defaults(fig, 360, title=f"Cohort sizes · {level} · {quarter}", bargap=0.15)
    fig.update_xaxes(showticklabels=len(b) <= 30)
    q_rows = sq[(sq.quarter == quarter) & (sq.n_orders > 0)]
    cov = q_rows["cohort_name"].value_counts(normalize=True).mul(100).round(1)
    coverage = "Sellers benchmarked at each level this quarter: " + " · ".join(f"{k}: {v}%" for k, v in cov.items())
    cols = ["cohort", "cohort_size", f"{ind}_p25", f"{ind}_p50", f"{ind}_p75"]
    return fig, coverage, table(b[cols])


@app.callback(Output("be-stab", "figure"), Input("be-cat", "value"), Input("be-ind", "value"))
def update_stab(cat, ind):
    b = bench[(bench.level == "category_group") & (bench.category_group == cat)].sort_values("quarter")
    fig = go.Figure([
        go.Scatter(x=b.quarter, y=b[f"{ind}_p75"], mode="lines", line=dict(width=0), showlegend=False,
                   hovertemplate="P75 %{y:.3g}<extra></extra>"),
        go.Scatter(x=b.quarter, y=b[f"{ind}_p25"], fill="tonexty", fillcolor=BAND, line=dict(width=0), mode="lines",
                   name="P25–P75", hovertemplate="P25 %{y:.3g}<extra></extra>"),
        go.Scatter(x=b.quarter, y=b[f"{ind}_p50"], line=dict(color=BLUE, width=2), mode="lines+markers",
                   marker=dict(size=8), name="median", hovertemplate="median %{y:.3g}<extra></extra>"),
    ])
    return layout_defaults(fig, 340, title=f"{LABELS[ind]} · {cat} (category-only cohort)", hovermode="x unified")


# ---------------------------------------------------------------- tab 3: model
def tab_model():
    if bt is None or bt.empty:
        return html.P("Run the modelling step first.")
    summary = bt.groupby("model")[["auc", "gini", "ks"]].agg(["mean", "std"]).round(3)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    fig_auc = go.Figure([go.Scatter(x=g.test_quarter, y=g.auc, name=m, mode="lines+markers",
                                    line=dict(color=SERIES[m], width=2), marker=dict(size=8))
                         for m, g in bt.groupby("model")])
    layout_defaults(fig_auc, 340, title="AUC per out-of-time test quarter (rolling back-test)",
                    hovermode="x unified", legend=dict(orientation="h", y=-0.2))
    fig_ks = go.Figure()
    if ks is not None:
        g = ks[ks.model == "XGBoost"]
        fig_ks.add_trace(go.Scatter(x=g.pct_population, y=g.cum_bad, name="cumulative % decliners",
                                    line=dict(color=SERIES["XGBoost"], width=2)))
        fig_ks.add_trace(go.Scatter(x=g.pct_population, y=g.cum_good, name="cumulative % non-decliners",
                                    line=dict(color=TEXT_2, width=2, dash="dot")))
    layout_defaults(fig_ks, 360, title="KS plot · XGBoost · latest test quarter", hovermode="x unified",
                    legend=dict(orientation="h", y=-0.35))
    fig_ks.update_xaxes(title="share of sellers, highest risk score first", tickformat=".0%")
    fig_ks.update_yaxes(tickformat=".0%")
    fig_shap = go.Figure()
    if shap_imp is not None:
        s = shap_imp.head(12).iloc[::-1]
        fig_shap.add_trace(go.Bar(x=s.mean_abs_shap, y=s.feature.str.replace(r"^(num|cat)__", "", regex=True),
                                  orientation="h", marker_color=BLUE, marker=dict(cornerradius=4)))
    layout_defaults(fig_shap, 420, title="What drives the XGBoost score (mean |SHAP|)")
    return html.Div([
        html.H4("Model comparison (mean ± std across test quarters)"),
        table(summary.reset_index()),
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": 16}, children=[
            dcc.Graph(figure=fig_auc), dcc.Graph(figure=fig_ks)]),
        dcc.Graph(figure=fig_shap),
        html.H4("Back-test detail"), table(bt),
    ])


# ---------------------------------------------------------------- tab 4: monitoring & method
def tab_monitor():
    parts = []
    if psi_s is not None:
        d = psi_s.dropna()
        fig = go.Figure(go.Bar(x=d.quarter, y=d.psi, marker_color=[STATUS[s] for s in d.status],
                               marker=dict(cornerradius=4),
                               text=[f"{ICON[s]} {s}" for s in d.status], textposition="outside",
                               hovertemplate="%{x}: PSI %{y:.3f}<extra></extra>"))
        fig.add_hline(y=0.10, line_dash="dot", line_color=TEXT_2, annotation_text="0.10 watch", annotation_position="top left")
        fig.add_hline(y=0.25, line_dash="dot", line_color=TEXT_2, annotation_text="0.25 shift", annotation_position="top left")
        layout_defaults(fig, 340, title="Score PSI vs. the first test quarter (XGBoost)")
        parts += [dcc.Graph(figure=fig)]
    if psi_f is not None:
        parts += [html.H4("Feature PSI: first vs. last snapshot"), table(psi_f.sort_values("psi", ascending=False))]
    if seg is not None:
        parts += [html.H4("Performance by segment (bias check)"), table(seg)]
    if iv is not None:
        parts += [html.H4("Information Value (scorecard view)"), table(iv)]
    if dq is not None:
        parts += [html.H4("Raw data quality"), table(dq)]
    parts += [html.H4("Methodology"), dcc.Markdown(method_md)]
    return html.Div(parts)


# ---------------------------------------------------------------- shell
if not DATA_READY:
    app.layout = html.Div(style={"fontFamily": "Inter, Arial", "padding": 40}, children=[
        html.H2("No data yet"),
        html.P("Run the pipeline first:  python -m src.pipeline  (or the notebooks), then restart the app."),
    ])
else:
    app.layout = html.Div(style={"fontFamily": "Inter, Arial", "maxWidth": 1200, "margin": "0 auto",
                                 "padding": 24, "color": TEXT}, children=[
        html.H2("Merchant Health Check"),
        html.P("Prototype benchmark engine and decline-risk model on the Olist marketplace data "
               f"({meta.get('window', ['', ''])[0]}–{meta.get('window', ['', ''])[1]}). "
               "Brazilian data used as a stand-in; the method, not the numbers, carries over.",
               style={"color": TEXT_2}),
        dcc.Tabs(id="tabs", value="health", children=[
            dcc.Tab(label="Health check", value="health", children=tab_health()),
            dcc.Tab(label="Benchmark explorer", value="bench", children=tab_bench()),
            dcc.Tab(label="Model", value="model", children=tab_model()),
            dcc.Tab(label="Monitoring & method", value="monitor", children=tab_monitor()),
        ]),
    ])

if __name__ == "__main__":
    app.run(debug=False)
