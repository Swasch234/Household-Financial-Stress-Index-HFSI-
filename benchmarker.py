"""
benchmarker.py — Validate the HFSI against official macroeconomic statistics.

Tests
-----
  1. Contemporaneous correlation with PCE growth, retail sales growth
  2. Lead-lag cross-correlation (does HFSI *lead* official data?)
  3. Recession overlap — do high-stress periods coincide with NBER recessions?
  4. Granger causality — does HFSI have predictive content for consumption growth?

These tests collectively answer whether the HFSI is a useful leading indicator
that provides differentiated early signal relative to official statistics.
"""

import logging

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests

from config import GRANGER_MAX_LAG, MAX_LEAD_LAG

logger = logging.getLogger(__name__)


class IndexBenchmarker:
    """
    Validate the HFSI against official macro benchmarks.

    Parameters
    ----------
    hfsi : pd.Series
        The HFSI time series (standardized monthly index).
    benchmarks : pd.DataFrame
        Output of FREDDataFetcher.fetch_benchmarks() —
        columns: ['pce', 'retail_sales', 'nber_recession'].
    """

    def __init__(self, hfsi: pd.Series, benchmarks: pd.DataFrame):
        self.hfsi = hfsi
        self.benchmarks = benchmarks
        self._df = self._prepare()

    # ── Data preparation ───────────────────────────────────────────────────────

    def _prepare(self) -> pd.DataFrame:
        """
        Align HFSI and benchmarks on a common date index.
        Convert PCE and retail sales to YoY % change (growth rates) so that
        the correlation with the HFSI (also a growth-oriented measure) is
        economically meaningful.
        """
        df = pd.concat([self.hfsi, self.benchmarks], axis=1)
        df = df.dropna(subset=[self.hfsi.name])   # keep rows where HFSI is available

        for col in ["pce", "retail_sales"]:
            if col in df.columns:
                df[f"{col}_yoy"] = df[col].pct_change(12) * 100

        return df

    # ── Test 1: Contemporaneous correlation ────────────────────────────────────

    def contemporaneous_correlation(self) -> pd.DataFrame:
        """
        Pearson correlation between the HFSI and each benchmark growth series
        at lag 0 (same-month).

        A negative correlation with PCE/retail growth is expected:
        higher stress → lower consumption growth.
        """
        targets = [c for c in self._df.columns
                   if c.endswith("_yoy") or c == "nber_recession"]

        rows = []
        for target in targets:
            sub = self._df[[self.hfsi.name, target]].dropna()
            if len(sub) < 30:
                continue
            r, p = stats.pearsonr(sub[self.hfsi.name], sub[target])
            rows.append({
                "Series": target,
                "Correlation": round(r, 3),
                "p-value": round(p, 4),
                "Significant (5%)": p < 0.05,
            })

        return pd.DataFrame(rows).set_index("Series").sort_values("Correlation")

    # ── Test 2: Lead-lag cross-correlation ─────────────────────────────────────

    def lead_lag_analysis(self, max_lags: int = MAX_LEAD_LAG) -> pd.DataFrame:
        """
        Compute the cross-correlation between HFSI and benchmark growth series
        at lags from −max_lags to +max_lags months.

        Convention:
          Positive lag k → HFSI at time t-k vs. benchmark at time t
          → HFSI **leads** the benchmark by k months.

        A peak correlation at a positive lag is the key evidence that
        the HFSI provides early signal relative to official releases.

        Returns
        -------
        pd.DataFrame
            Columns: Target, Lag (months), Correlation, p-value.
        """
        rows = []
        for target in ["pce_yoy", "retail_sales_yoy"]:
            if target not in self._df.columns:
                continue
            sub = self._df[[self.hfsi.name, target]].dropna()

            for lag in range(-max_lags, max_lags + 1):
                # Shift HFSI by 'lag' months: positive lag = HFSI leads
                shifted = sub[self.hfsi.name].shift(lag)
                aligned = pd.concat([shifted, sub[target]], axis=1).dropna()
                if len(aligned) < 30:
                    continue
                r, p = stats.pearsonr(aligned.iloc[:, 0], aligned.iloc[:, 1])
                rows.append({
                    "Target": target,
                    "Lag (months)": lag,
                    "Correlation": round(r, 3),
                    "p-value": round(p, 4),
                    "Significant (5%)": p < 0.05,
                })

        df = pd.DataFrame(rows)

        # Report the best leading lag (positive, significant)
        leading = df[(df["Lag (months)"] > 0) & df["Significant (5%)"]]
        if not leading.empty:
            best = leading.loc[leading["Correlation"].abs().groupby(
                leading["Target"]).idxmax()]
            logger.info("Best leading lags found (HFSI leads official data):")
            for _, row in best.iterrows():
                logger.info(
                    f"  {row['Target']}: "
                    f"lag = +{row['Lag (months)']} months, "
                    f"r = {row['Correlation']}, "
                    f"p = {row['p-value']}"
                )
        else:
            logger.warning("No significant leading lags found — check data coverage.")

        return df

    # ── Test 3: Recession overlap ──────────────────────────────────────────────

    def recession_overlap(self, stress_threshold_sd: float = 1.0) -> dict:
        """
        Evaluate how well high-HFSI periods overlap with NBER recessions.

        High-stress months are defined as HFSI > (mean + stress_threshold_sd * std).

        Metrics
        -------
        recall    : % of recession months that the HFSI correctly flags as high-stress
        precision : % of high-stress flags that actually coincide with a recession
        """
        if "nber_recession" not in self._df.columns:
            logger.warning("nber_recession not in benchmarks — skipping recession overlap.")
            return {}

        sub = self._df[[self.hfsi.name, "nber_recession"]].dropna()
        threshold = sub[self.hfsi.name].mean() + stress_threshold_sd * sub[self.hfsi.name].std()

        high_stress = sub[self.hfsi.name] > threshold
        in_recession = sub["nber_recession"] == 1

        true_pos = (high_stress & in_recession).sum()
        recall    = true_pos / in_recession.sum()   if in_recession.sum()  > 0 else 0.0
        precision = true_pos / high_stress.sum()    if high_stress.sum()   > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)

        result = {
            "recession_months_total":              int(in_recession.sum()),
            "high_stress_months_total":            int(high_stress.sum()),
            "overlap_months":                      int(true_pos),
            "recall  (% recessions flagged)":      f"{recall * 100:.1f}%",
            "precision (% stress flags correct)":  f"{precision * 100:.1f}%",
            "F1_score":                            round(f1, 3),
        }
        logger.info("Recession overlap results:")
        for k, v in result.items():
            logger.info(f"  {k}: {v}")
        return result

    # ── Test 4: Granger causality ──────────────────────────────────────────────

    def granger_causality(
        self,
        target: str = "pce_yoy",
        max_lag: int = GRANGER_MAX_LAG,
    ) -> pd.DataFrame:
        """
        Test whether the HFSI Granger-causes the target growth series.

        A significant F-test at lag k means: knowing HFSI up to k months ago
        improves the forecast of the target beyond the target's own lags alone.

        Note: Granger causality is predictive (informational), not structural.
        The finding complements the lead-lag analysis.

        Returns
        -------
        pd.DataFrame
            F-statistic and p-value at each lag (1..max_lag).
        """
        if target not in self._df.columns:
            logger.warning(f"Target '{target}' not found — skipping Granger test.")
            return pd.DataFrame()

        sub = self._df[[target, self.hfsi.name]].dropna()
        logger.info(
            f"Granger causality test: HFSI → {target}  "
            f"(n={len(sub)}, max_lag={max_lag})"
        )

        # grangercausalitytests expects [dependent, predictor] column order
        raw = grangercausalitytests(
            sub[[target, self.hfsi.name]],
            maxlag=max_lag,
            verbose=False,
        )

        rows = []
        for lag, res in raw.items():
            f_stat = res[0]["ssr_ftest"][0]
            p_val  = res[0]["ssr_ftest"][1]
            rows.append({
                "Lag": lag,
                "F-statistic": round(f_stat, 3),
                "p-value": round(p_val, 4),
                "Significant (5%)": p_val < 0.05,
                "Significant (1%)": p_val < 0.01,
            })

        df = pd.DataFrame(rows).set_index("Lag")
        sig_lags = df[df["Significant (5%)"]].index.tolist()
        if sig_lags:
            logger.info(f"HFSI Granger-causes {target} at lags: {sig_lags}")
        else:
            logger.warning(f"No significant Granger causality found for {target}.")
        return df
