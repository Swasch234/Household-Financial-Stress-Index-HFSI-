"""
config.py — Central configuration for the Household Financial Stress Index pipeline.

To get a free FRED API key: https://fred.stlouisfed.org/docs/api/api_key.html
Set it as an environment variable:  export FRED_API_KEY="your_key_here"
Or paste it directly into FRED_API_KEY below.
"""

import os

FRED_API_KEY = os.environ.get("FRED_API_KEY", "5a425e0b9a778c93a257c410bb51cf83")

# ── Stress Indicator Series ────────────────────────────────────────────────────
# stress_direction:  +1 = higher value → more stress
#                   −1 = higher value → less stress (will be flipped on normalization)

SERIES = {
    # ── Credit stress ──────────────────────────────────────────
    "credit_card_delinquency": {
        "id": "DRCCLACBS",
        "description": "Delinquency Rate on Credit Card Loans (%)",
        "stress_direction": 1,
        "frequency": "Q",
        "is_rate_of_change": False,
    },
    "charge_off_rate": {
        "id": "CORCCACBS",
        "description": "Charge-Off Rate on Credit Card Loans (%)",
        "stress_direction": 1,
        "frequency": "Q",
        "is_rate_of_change": False,
    },
    "consumer_debt_service": {
        "id": "CDSP",
        "description": "Consumer Debt Service Payments as % of Disposable Income",
        "stress_direction": 1,
        "frequency": "Q",
        "is_rate_of_change": False,
    },
    # ── Income & saving ────────────────────────────────────────
    "real_disposable_income": {
        "id": "DSPIC96",
        "description": "Real Disposable Personal Income (Billions, Chained 2017$)",
        "stress_direction": -1,        # growth is good → higher = less stress
        "frequency": "M",
        "is_rate_of_change": True,     # convert to YoY % change
    },
    "personal_saving_rate": {
        "id": "PSAVERT",
        "description": "Personal Saving Rate (%)",
        "stress_direction": -1,
        "frequency": "M",
        "is_rate_of_change": False,
    },
    # ── Consumer sentiment ─────────────────────────────────────
    "consumer_sentiment": {
        "id": "UMCSENT",
        "description": "University of Michigan Consumer Sentiment Index",
        "stress_direction": -1,
        "frequency": "M",
        "is_rate_of_change": False,
    },
    # ── Labor market ───────────────────────────────────────────
    "unemployment_rate": {
        "id": "UNRATE",
        "description": "Unemployment Rate (%)",
        "stress_direction": 1,
        "frequency": "M",
        "is_rate_of_change": False,
    },
    # ── Credit availability ────────────────────────────────────
    "revolving_credit": {
        "id": "REVOLSL",
        "description": "Revolving Consumer Credit Outstanding (Millions of Dollars)",
        "stress_direction": -1,        # declining credit access → more stress
        "frequency": "M",
        "is_rate_of_change": True,
    },
    # ── Interest rate burden ───────────────────────────────────
    "mortgage_rate": {
        "id": "MORTGAGE30US",
        "description": "30-Year Fixed Rate Mortgage Average (%)",
        "stress_direction": 1,
        "frequency": "W",
        "is_rate_of_change": False,
    },
}

# ── Benchmark / Validation Series ─────────────────────────────────────────────
BENCHMARK_SERIES = {
    "pce": {
        "id": "PCE",
        "description": "Personal Consumption Expenditures (Billions)",
    },
    "retail_sales": {
        "id": "RSAFS",
        "description": "Advance Retail Sales: Retail Trade (Millions)",
    },
    "nber_recession": {
        "id": "USREC",
        "description": "NBER Recession Indicator (1 = recession, 0 = expansion)",
    },
}

# ── Model Settings ─────────────────────────────────────────────────────────────
START_DATE = "2000-01-01"
END_DATE = None          # None → latest available from FRED

N_REGIMES = 3            # expansion | stress | crisis
EM_ITERATIONS = 500      # Markov-switching EM algorithm iterations
SEARCH_REPS = 20         # random starting points (robustness)
MAX_LEAD_LAG = 12        # months for lead-lag cross-correlation
GRANGER_MAX_LAG = 6      # maximum lag for Granger causality test

# ── Output ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR = "output"
FIG_DPI = 150
