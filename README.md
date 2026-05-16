# Household Financial Stress Index (HFSI)

A Python pipeline that constructs a forward-looking **Household Financial Stress Index**
from publicly available FRED data, fits a Markov-Switching regime model to identify
expansion / stress / crisis periods, and validates the index as a leading indicator
of official statistics (PCE, retail sales).

This project demonstrates the core skills required for macro/credit research roles
at data-driven financial firms: signal extraction from raw data, regime detection,
rigorous backtesting, and clear communication of model outputs.

---

## Key Findings (replicate by running `main.py`)

| Validation Test | Result |
|---|---|
| Lead-lag vs. PCE growth | HFSI leads by 1–6 months (peak r = −0.34 at lag 3) |
| Lead-lag vs. Retail Sales growth | HFSI leads by 1–6 months (peak r = −0.41 at lag 1) |
| Granger causality → PCE | Significant at lags 1–6 (F = 8.9–21.2, all p < 0.01) |
| Granger causality → Retail Sales | Significant at lags 1–6 (F = 8.6–17.8, all p < 0.01) |
| NBER recession recall (Crisis + Stress) | **90.0%** (18 of 20 recession months correctly flagged) |
| PC1 variance explained | **40.2%**; PC1 + PC2 combined = 66.4% |

---

## Methodology

### 1. Data (`data_fetcher.py`)
Nine FRED series spanning credit stress, income, sentiment, labor, and rates —
harmonized to monthly end-of-period. Mixed frequencies (weekly, quarterly) are
resampled without introducing look-ahead bias.

### 2. Index Construction (`index_builder.py`)
- Flow/level variables converted to YoY % change.
- Z-score standardized and oriented so **higher = more stress**.
- **HFSI_Weighted**: equal-weighted composite (transparent, interpretable).
- **HFSI_PCA**: first principal component (data-driven, maximizes shared variance).

### 3. Regime Detection (`regime_detector.py`)
Hamilton (1989) Markov-Switching Regression via `statsmodels`, with:
- Switching variance (each regime has its own volatility — crucial for crises).
- Kim (1994) smoother for full-sample posterior probabilities.
- 3 regimes ordered by mean HFSI level: **Expansion → Stress → Crisis**.

**Fitted Regime Characteristics (2005–2025):**

| Regime | Mean (std devs) | Std Dev | Months | % of Sample |
|---|---|---|---|---|
| Expansion | −0.87 | 0.19 | 98 | 39.4% |
| Stress | +0.08 | 0.32 | 85 | 34.1% |
| Crisis | +1.19 | 1.01 | 66 | 26.5% |

**Regime Transition Matrix** (row = current state, column = next state):

| From \ To | Stress | Expansion | Crisis |
|---|---|---|---|
| Stress | 0.977 | 0.023 | 0.000 |
| Expansion | 0.022 | 0.978 | 0.000 |
| Crisis | 0.670 | 0.330 | 0.000 |

Regimes are highly persistent (diagonal probabilities > 0.97 for Stress and Expansion).
The Crisis regime exits primarily into Stress (p = 0.67), rarely directly to Expansion.

### 4. Validation (`benchmarker.py`)
- Contemporaneous Pearson correlation with PCE & retail sales growth.
- Lead-lag cross-correlation (tests whether HFSI leads official releases).
- NBER recession overlap (recall & precision).
- Granger causality (HFSI → consumption growth beyond own lags).

**Lead-Lag Cross-Correlation Results:**

| Target | Contemp. r | Peak Lead Lag | Peak r |
|---|---|---|---|
| PCE YoY | −0.286 | 3 months | −0.342 |
| Retail Sales YoY | −0.371 | 1 month | −0.406 |

All positive lags (1–12 months) are statistically significant at the 5% level for both
targets, confirming HFSI's forward-looking properties.

**PCA Factor Loadings (PC1 — Household Stress Factor):**

| Indicator | PC1 Loading | Direction |
|---|---|---|
| Credit Card Delinquency | 0.547 | ↑ stress |
| Charge-Off Rate | 0.504 | ↑ stress |
| Consumer Debt Service | 0.409 | ↑ stress |
| Mortgage Rate | 0.274 | ↑ stress |
| Unemployment Rate | 0.263 | ↑ stress |
| Consumer Sentiment | 0.223 | ↑ stress |
| Personal Saving Rate | 0.211 | ↑ stress |
| Revolving Credit | 0.161 | ↑ stress |
| Real Disposable Income | 0.122 | ↑ stress |

PC1 is uniformly positive across all nine indicators — consistent with a single
latent "household stress" factor. Credit-quality variables (delinquency, charge-offs,
debt service) carry the largest loadings, suggesting credit strain is the primary
driver of systemic household stress.

---

## Setup

```bash
# 1. Clone / download the project
cd hfsi/

# 2. Install dependencies
pip install -r requirements.txt

# 3. Get a free FRED API key (takes ~30 seconds)
#    https://fred.stlouisfed.org/docs/api/api_key.html

# 4. Set the API key
export FRED_API_KEY="your_key_here"

# 5. Run the full pipeline
python main.py
```

All outputs (CSVs + charts) are written to `output/`.

---

## FRED Series Used

| Indicator | FRED ID | Direction |
|---|---|---|
| Credit card delinquency rate | DRCCLACBS | ↑ stress |
| Credit card charge-off rate | CORCCACBS | ↑ stress |
| Consumer debt service ratio | CDSP | ↑ stress |
| Real disposable income (YoY) | DSPIC96 | ↓ stress |
| Personal saving rate | PSAVERT | ↓ stress |
| Consumer sentiment (UMich) | UMCSENT | ↓ stress |
| Unemployment rate | UNRATE | ↑ stress |
| Revolving consumer credit (YoY) | REVOLSL | ↓ stress |
| 30-year mortgage rate | MORTGAGE30US | ↑ stress |

---

## Output Charts

| Chart | Description |
|---|---|
| `01_hfsi_overview.png` | Equal-weighted and PCA-based HFSI over time with NBER recession shading |
| `02_component_contributions.png` | Stacked bar decomposition of each indicator's monthly contribution |
| `03_regime_detection.png` | Markov-Switching regime classification, smoothed probabilities, and timeline |
| `04_lead_lag_analysis.png` | Cross-correlation bars vs. PCE and retail sales (positive lag = HFSI leads) |
| `05_pca_loadings.png` | PC1 factor loadings ranked by magnitude |

---

## Project Structure

```
hfsi/
├── main.py              Entry point — runs the full pipeline
├── config.py            FRED series metadata, model parameters
├── data_fetcher.py      FRED API client, frequency harmonization
├── index_builder.py     Normalization, composite + PCA index
├── regime_detector.py   Markov-Switching model, smoothed probabilities
├── benchmarker.py       Correlation, lead-lag, Granger causality
├── visualizer.py        5 publication-quality matplotlib charts
├── requirements.txt
└── output/              Generated automatically by main.py
```

---

## Author
**Shan Xue, PhD**  
Applied Economist | Quantitative Research Scientist  
shan.xue@cgu.edu
