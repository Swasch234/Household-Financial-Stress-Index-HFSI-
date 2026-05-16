"""
main.py — Household Financial Stress Index (HFSI): Full Pipeline
================================================================
Author : Shan Xue
Contact: shan.xue@cgu.edu

Pipeline stages
---------------
  1. Fetch macro-financial data from FRED (9 series, 2000–present)
  2. Normalize & construct HFSI (equal-weighted composite + PCA variant)
  3. Fit Markov-Switching regime detection model (3 regimes)
  4. Validate against official statistics (correlation, lead-lag, Granger)
  5. Export results (CSVs + 5 publication-quality charts)

Quick start
-----------
  pip install -r requirements.txt
  export FRED_API_KEY="your_key_here"        # free at https://fred.stlouisfed.org
  python main.py
"""


import os
import pandas as pd

from config import OUTPUT_DIR
from data_fetcher import FREDDataFetcher
from index_builder import HouseholdStressIndexBuilder
from regime_detector import RegimeDetector
import visualizer as viz
from benchmarker import IndexBenchmarker

os.makedirs(OUTPUT_DIR, exist_ok=True)

DIVIDER = "─" * 62


def section(title: str) -> None:
    print(f"\n{DIVIDER}")
    print(f"  {title}")
    print(DIVIDER)


def main() -> None:

    print("\n" + "=" * 62)
    print("   Household Financial Stress Index — Full Pipeline")
    print("=" * 62)

    # ── Stage 1: Data Ingestion ────────────────────────────────────────────────
    section("1 / 5  Fetching data from FRED")

    fetcher    = FREDDataFetcher()
    raw_df     = fetcher.fetch_all()
    benchmarks = fetcher.fetch_benchmarks()

    raw_df.to_csv(f"{OUTPUT_DIR}/raw_data.csv")
    benchmarks.to_csv(f"{OUTPUT_DIR}/benchmark_data.csv")

    print(f"\n  ✓ {raw_df.shape[1]} stress series | "
          f"{raw_df.shape[0]} months | "
          f"{raw_df.index[0].date()} → {raw_df.index[-1].date()}")

    # ── Stage 2: Index Construction ───────────────────────────────────────────
    section("2 / 5  Building HFSI (weighted + PCA)")

    builder     = HouseholdStressIndexBuilder(raw_df)
    normalized  = builder.normalize()
    both        = builder.get_both_indices()
    _, loadings = builder.build_pca_index()

    both.to_csv(f"{OUTPUT_DIR}/hfsi_indices.csv")
    loadings.to_csv(f"{OUTPUT_DIR}/pca_loadings.csv")

    var_exp = builder.pca.explained_variance_ratio_[0] * 100
    print(f"\n  ✓ Index range: {both.index[0].date()} → {both.index[-1].date()}")
    print(f"  ✓ PC1 explains {var_exp:.1f}% of total variance across indicators")
    print(f"\n  PCA Loadings (sorted by magnitude):\n")
    print(loadings.round(3).to_string(justify="left"))

    # ── Stage 3: Regime Detection ──────────────────────────────────────────────
    section("3 / 5  Fitting Markov-Switching regime model")

    detector       = RegimeDetector(both["HFSI_Weighted"])
    detector.fit()
    smoothed_probs = detector.get_smoothed_probabilities()
    regime_series  = detector.get_most_likely_regime()
    trans_matrix   = detector.transition_matrix()
    regime_stats   = detector.regime_statistics()

    smoothed_probs.to_csv(f"{OUTPUT_DIR}/regime_probabilities.csv")
    regime_series.to_csv(f"{OUTPUT_DIR}/regime_classifications.csv")
    trans_matrix.to_csv(f"{OUTPUT_DIR}/transition_matrix.csv")
    regime_stats.to_csv(f"{OUTPUT_DIR}/regime_statistics.csv")

    print("\n  Regime Statistics (HFSI level per regime):")
    print(regime_stats.to_string())
    print("\n  Transition Probability Matrix (row → col):")
    print(trans_matrix.round(3).to_string())

    # ── Stage 4: Benchmarking & Validation ────────────────────────────────────
    section("4 / 5  Benchmarking against official statistics")

    benchmarker = IndexBenchmarker(both["HFSI_Weighted"], benchmarks)

    # 4a. Contemporaneous correlations
    corr = benchmarker.contemporaneous_correlation()
    print("\n  Contemporaneous Correlations (same-month):")
    print(corr.to_string())

    # 4b. Lead-lag cross-correlation
    lead_lag = benchmarker.lead_lag_analysis()
    lead_lag.to_csv(f"{OUTPUT_DIR}/lead_lag_analysis.csv", index=False)

    # 4c. Recession overlap
    rec = benchmarker.recession_overlap()
    print("\n  Recession Overlap Statistics:")
    for k, v in rec.items():
        print(f"    {k:<45}: {v}")

    # 4d. Granger causality
    granger_pce   = benchmarker.granger_causality(target="pce_yoy")
    granger_retail = benchmarker.granger_causality(target="retail_sales_yoy")

    print("\n  Granger Causality — HFSI → PCE growth:")
    print(granger_pce.to_string())
    print("\n  Granger Causality — HFSI → Retail Sales growth:")
    print(granger_retail.to_string())

    granger_pce.to_csv(f"{OUTPUT_DIR}/granger_pce.csv")
    granger_retail.to_csv(f"{OUTPUT_DIR}/granger_retail.csv")

    # ── Stage 5: Visualizations ───────────────────────────────────────────────
    section("5 / 5  Generating charts")

    recession = (
        benchmarks["nber_recession"]
        if "nber_recession" in benchmarks.columns
        else None
    )

    viz.plot_index_overview(both, recession=recession)
    viz.plot_component_contributions(normalized, both["HFSI_Weighted"])
    viz.plot_regime_probabilities(
        both["HFSI_Weighted"], smoothed_probs, regime_series, recession=recession
    )
    viz.plot_lead_lag(lead_lag)
    viz.plot_pca_loadings(loadings)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'=' * 62}")
    print("  ✅  Pipeline complete.  All outputs → /output/")
    print(f"{'=' * 62}")
    print(f"""
  CSV outputs
  ───────────
  raw_data.csv               FRED series (monthly, aligned)
  benchmark_data.csv         PCE, retail sales, recession indicator
  hfsi_indices.csv           HFSI_Weighted and HFSI_PCA
  pca_loadings.csv           PC1 factor loadings
  regime_probabilities.csv   Smoothed P(regime | data) per month
  regime_classifications.csv Most likely regime label per month
  transition_matrix.csv      Regime persistence probabilities
  regime_statistics.csv      Mean / std HFSI per regime
  lead_lag_analysis.csv      Cross-correlations at all lags
  granger_pce.csv            Granger causality: HFSI → PCE growth
  granger_retail.csv         Granger causality: HFSI → retail growth

  Charts (output/)
  ────────────────
  01_hfsi_overview.png
  02_component_contributions.png
  03_regime_detection.png
  04_lead_lag_analysis.png
  05_pca_loadings.png
""")


if __name__ == "__main__":
    main()
