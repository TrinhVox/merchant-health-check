# Merchant Health Check: peer benchmarks and decline-risk modelling

A prototype of the **merchant health check**. It answers two questions for every seller, every quarter:

1. **"How is my business doing compared with similar businesses?"** An industry benchmark engine compares each seller with a peer group (category × sales band × region) on seven health indicators, using P25 / median / P75 ranges, with a minimum peer-group size and a fallback rule.
2. **"How likely is this business to decline next quarter?"** A risk model (logistic regression, Random Forest, XGBoost) validated the way credit models are: out-of-time back-testing, AUC / Gini / KS, PSI stability monitoring, SHAP explanations and a segment bias check.

Results are shown in a 4-tab **Plotly Dash** dashboard.

![Health check tab](docs/img/health_check.png)

> **Data note:** this project uses the public [Olist Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (≈ 99k orders, 3,095 sellers, 2016–2018) as a stand-in for merchant data. The *method* carries over to other markets; the numbers do not.

---

## Key results

| | |
|---|---|
| Seller-quarters built | 9,840 (2,750 sellers, 2017Q1–2018Q2) |
| Benchmarked (active) seller-quarters | 6,745 |
| Labelled rows for the model | 2,366 (decline rate 31%) |
| Best model, out-of-time | Random Forest: AUC 0.572, Gini 0.14 |
| Logistic regression, out-of-time | AUC 0.561, Gini 0.12 (within the quarter-to-quarter noise of the best model) |

**What the data showed:**
- **Sales are highly concentrated.** The top 10% of sellers make 67% of all sales, so benchmarks use percentiles, not averages, and compare sellers within sales bands.
- **Peer groups matter.** "Normal" differs by category and size: the median order value ranges from about 62 BRL for small sellers to 163 BRL for large ones. Comparing everyone with everyone would be unfair.
- **Small peer groups are unreliable.** A bootstrap showed that, by chance alone, the median review score of a 5-seller group varies across a range of 1.3 points (90% interval), against 0.5 points for a 30-seller group. Hence a minimum group size of 30 with a fallback: category × sales band × region → category × sales band → category → all sellers.
- **Late deliveries hurt customers.** Only 6.8% of delivered orders arrive late (Olist's delivery estimates are cautious: the median order arrives 12 days early), but late orders average a 2.3 review score against 4.3 for on-time orders.

**What the model showed:**
- **Predictive power is modest, and this is reported honestly.** Out-of-time AUC is 0.55–0.57 (Gini ≈ 0.11–0.14). Every single feature is weak on its own (highest Information Value ≈ 0.06), so "decline" is hard to predict from one quarter of marketplace data. Reviewing the riskiest 20% of sellers catches 26% of next quarter's decliners, against 20% for random selection.
- **A random split would have overstated performance:** XGBoost AUC 0.570 (random 5-fold) vs 0.553 (out-of-time).
- **Main drivers (SHAP):** low review scores, high late-delivery and cancellation rates raise risk; larger, longer-established sellers are more stable. High order value and unusually strong recent growth also raise risk: sellers relying on a few big orders swing more, and a strong quarter is often followed by a fall back (regression to the mean).
- **Monitoring caught the drop.** AUC fell for every model in 2018Q1. In the same quarter, the score PSI moved into "watch" (0.10), and two of the top drivers, `late_rate` (PSI 0.77) and `avg_review` (0.28), had shifted.
- **Bias check:** the model ranks risk best in São Paulo (Gini 0.18), which makes up about 63% of the labelled rows, and close to random in the South (0.06). A real launch would need this gap fixed or explicitly accepted.
- **The health score describes, it doesn't predict.** Next-quarter decline falls from 34% in the lowest health-score quintile to 29% in the highest, a real but small difference (AUC 0.52–0.54 on its own). The score is useful for showing a merchant how it compares with peers; the model adds about 0.03–0.05 AUC on top.

## Dashboard

| Tab | What it shows |
|---|---|
| **Health check** | Pick a seller and quarter: each indicator against its peer group's P25–P75 band, a 0–100 health score, and a plain-language status ("below peers", "in line", "ahead of peers") |
| **Benchmark explorer** | Peer-group sizes against the minimum, the share of sellers benchmarked at each level, P25/median/P75 tables, and how stable the ranges are over time |
| **Model** | Model comparison, AUC per test quarter, KS plot, SHAP drivers |
| **Monitoring & method** | Score and feature PSI with traffic-light status, segment performance, Information Value, data quality, methodology |

<!-- Add 2–3 screenshots to docs/img/ and link them here -->

---

## How to run it

### 1. Clone and set up the environment

Requires [uv](https://docs.astral.sh/uv/) (it also installs Python 3.12 for you).

```bash
git clone https://github.com/trinhvox/merchant-health-check.git
cd merchant-health-check

# install uv if you don't have it (macOS: brew install uv)
curl -LsSf https://astral.sh/uv/install.sh | sh

uv venv --python 3.12
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

**macOS only:** XGBoost needs the OpenMP library:
```bash
brew install libomp
```

### 2. Download the data

**Option A: Kaggle command line (recommended)**

1. Create a Kaggle account, go to *Settings → API → Create New Token*. This downloads `kaggle.json`.
2. Move it into place and download the data:

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

bash scripts/download_data.sh
```

**Option B: manual**

Download the zip from the [Kaggle dataset page](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and unzip it into `data/raw/`.

Either way, `data/raw/` should contain 9 CSV files (the project uses 6 of them):
```bash
ls data/raw
```

### 3. Run the analysis

**Step by step (recommended for reading the reasoning):** open the notebooks in order. Each one saves the input for the next.

| Notebook | What it does |
|---|---|
| `notebooks/01_data_prep.ipynb` | Understands the 6 tables, checks quality, explores which signals of "health" exist, defines 7 indicators, builds the seller × quarter table and the decline label |
| `notebooks/02_benchmark.ipynb` | Designs peer groups, chooses the minimum group size, computes P25/median/P75, scores indicators 0–100, tests whether the health score relates to real outcomes |
| `notebooks/03_modelling.ipynb` | WoE/IV, why a random split is too optimistic, rolling back-test of 3 models, KS, calibration, SHAP, PSI, bias check |

**Or all at once:**
```bash
python -m src.pipeline
```

### 4. Launch the dashboard

```bash
python app/app.py
```
Open http://127.0.0.1:8050. The app only reads saved files and never retrains, so it starts quickly.

---

## Method in brief

- **Unit of analysis:** one row per seller per quarter, including quarters with zero sales (otherwise "stopped selling" is invisible).
- **Indicators:** sales (GMV), order count, average order value, sales growth, late-delivery rate, cancellation rate, average review score. Each covers a different aspect of health and was justified by exploration first.
- **Benchmarks:** percentiles within peer groups of at least 30 active sellers, with a fallback to broader groups. Indicators are scored 0–100 by percentile rank (flipped where lower is better), and the health score is their average.
- **Label:** a seller *declines* if next quarter it has zero orders or its sales fall by more than 50%. Only sellers with at least 5 orders are labelled.
- **No leakage:** features use only data up to the end of the quarter; the label uses only the next quarter; a seller's category is its dominant category *to date*.
- **Validation:** rolling out-of-time back-test (train on all quarters before *t*, test on *t*), never a random split.


## Limitations and next steps

- **The label is noisy for small sellers:** a 50% drop is easy to cross with 5 orders. Next: a higher minimum, or a decline that lasts two quarters.
- **Equal weights in the health score** count "size" twice (GMV and order count correlate at 0.57). Rare events (cancellations) produce tied scores.
- **Scores are not calibrated probabilities** (class weighting inflates them). Next: `CalibratedClassifierCV` before using scores for limits or pricing.
- **Drift by design:** tenure-type features grow over time. Next: cap or band them, and monitor PSI between consecutive quarters.
- **Next features:** trends over 2–3 quarters (review trend, order trend), freight cost ratio, region-relative delivery performance.

## Project structure

```
data/raw/            Olist CSVs (not committed)
data/processed/      seller-quarter table, benchmarks (generated)
notebooks/           01 data prep → 02 benchmark → 03 modelling
src/                 config, data, features, benchmark, metrics, modelling, pipeline
app/app.py           Dash dashboard
outputs/             model metrics, predictions, SHAP, PSI, IV (generated)
docs/                methodology note, screenshots
scripts/             data download
```

## Tech

Python 3.12 · pandas · scikit-learn · XGBoost · SHAP · Plotly Dash · uv

---
*Data: Olist Brazilian E-Commerce Public Dataset, via Kaggle.*