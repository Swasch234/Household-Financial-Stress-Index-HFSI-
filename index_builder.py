"""
index_builder.py — Construct the Household Financial Stress Index (HFSI).

Two complementary methods are produced:
  1. Equal-Weighted Composite  — transparent, interpretable
  2. PCA-Based (PC1)           — data-driven, captures dominant shared variation

Both are oriented so that HIGHER values → MORE financial stress.

Pipeline
--------
  raw DataFrame
    → convert flow/level vars to YoY % change
    → z-score standardize (StandardScaler)
    → flip sign for "good" indicators (stress_direction = −1)
    → mean across columns  →  HFSI_Weighted
    → PCA on normalized panel  →  HFSI_PCA  (first principal component)
    → re-standardize each index to mean=0, std=1
"""

import logging

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from config import SERIES

logger = logging.getLogger(__name__)


class HouseholdStressIndexBuilder:
    """
    Build and expose the HFSI from a raw monthly DataFrame of FRED series.

    Parameters
    ----------
    df : pd.DataFrame
        Output of FREDDataFetcher.fetch_all() — monthly, columns = indicator names.
    """

    def __init__(self, df: pd.DataFrame):
        self.raw = df.copy()
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=1)

        # Populated after calling build methods
        self.normalized: pd.DataFrame | None = None
        self.hfsi_weighted: pd.Series | None = None
        self.hfsi_pca: pd.Series | None = None
        self._loadings: pd.DataFrame | None = None

    # ── Internal helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _yoy_change(s: pd.Series) -> pd.Series:
        """Year-over-year percentage change (12-month lag)."""
        return s.pct_change(12) * 100

    @staticmethod
    def _standardize(s: pd.Series) -> pd.Series:
        """Re-standardize a series to mean=0, std=1."""
        return (s - s.mean()) / s.std()

    # ── Step 1: Normalize ──────────────────────────────────────────────────────

    def normalize(self) -> pd.DataFrame:
        """
        Prepare and normalize all indicators.

        Steps:
          a. Convert 'is_rate_of_change' variables to YoY % growth.
          b. Z-score standardize the full panel.
          c. Multiply each series by its stress_direction so that
             positive values always indicate financial stress.

        Returns
        -------
        pd.DataFrame
            Normalized panel (all series on the same stress-oriented scale).
        """
        df = self.raw.copy()

        # a. Convert level/stock vars to growth rates
        for col, meta in SERIES.items():
            if col in df.columns and meta.get("is_rate_of_change", False):
                df[col] = self._yoy_change(df[col])
                logger.info(f"  Converted {col} to YoY % change.")

        df = df.dropna()

        # b. Z-score standardize
        scaled = self.scaler.fit_transform(df)
        norm = pd.DataFrame(scaled, index=df.index, columns=df.columns)

        # c. Orient so that higher = more stress
        for col in norm.columns:
            direction = SERIES[col]["stress_direction"]
            if direction == -1:
                norm[col] = -norm[col]
                logger.info(f"  Flipped {col} (good indicator → inverted).")

        self.normalized = norm
        logger.info(
            f"Normalization complete: {norm.shape[0]} months × {norm.shape[1]} indicators."
        )
        return norm

    # ── Step 2a: Equal-Weighted Composite ─────────────────────────────────────

    def build_weighted_index(self, weights: dict | None = None) -> pd.Series:
        """
        Construct the equal-weighted (or custom-weighted) composite HFSI.

        Parameters
        ----------
        weights : dict, optional
            Column-name → weight mapping.  Weights are normalized to sum to 1.
            If None, equal weights are applied.

        Returns
        -------
        pd.Series
            Standardized HFSI_Weighted (mean=0, std=1).
        """
        if self.normalized is None:
            self.normalize()

        if weights is None:
            idx = self.normalized.mean(axis=1)
            logger.info("Equal-weighted composite index constructed.")
        else:
            w = pd.Series(weights)
            w = w / w.sum()                               # normalize weights
            idx = self.normalized[w.index].dot(w)
            logger.info(f"Custom-weighted index constructed: {w.to_dict()}")

        idx = self._standardize(idx)
        idx.name = "HFSI_Weighted"
        self.hfsi_weighted = idx
        return idx

    # ── Step 2b: PCA-Based Index ───────────────────────────────────────────────

    def build_pca_index(self) -> tuple[pd.Series, pd.DataFrame]:
        """
        Extract the first principal component as an alternative HFSI.

        The PC1 captures the dominant co-movement across all stress indicators.
        The sign is resolved empirically: if PC1 is negatively correlated with
        unemployment (the most intuitive stress indicator), the sign is flipped.

        Returns
        -------
        (pd.Series, pd.DataFrame)
            HFSI_PCA (standardized) and a loadings DataFrame sorted by magnitude.
        """
        if self.normalized is None:
            self.normalize()

        pc1_raw = self.pca.fit_transform(self.normalized)[:, 0]
        idx = pd.Series(pc1_raw, index=self.normalized.index)

        # Resolve sign ambiguity: PC1 should be positively correlated with unemployment
        if "unemployment_rate" in self.normalized.columns:
            corr = np.corrcoef(idx, self.normalized["unemployment_rate"])[0, 1]
            if corr < 0:
                idx = -idx
                logger.info("PCA sign flipped to align with stress orientation.")

        idx = self._standardize(idx)
        idx.name = "HFSI_PCA"

        # Build loadings table
        loadings = pd.DataFrame(
            self.pca.components_.T,
            index=self.normalized.columns,
            columns=["PC1_loading"],
        ).sort_values("PC1_loading", key=abs, ascending=False)

        variance_explained = self.pca.explained_variance_ratio_[0] * 100
        logger.info(f"PC1 explains {variance_explained:.1f}% of total variance.")
        logger.info(f"Top loadings:\n{loadings.head(5).to_string()}")

        self.hfsi_pca = idx
        self._loadings = loadings
        return idx, loadings

    # ── Convenience accessor ───────────────────────────────────────────────────

    def get_both_indices(self) -> pd.DataFrame:
        """
        Build and return both HFSI variants in a single aligned DataFrame.

        Columns: ['HFSI_Weighted', 'HFSI_PCA']
        """
        w = self.build_weighted_index()
        p, _ = self.build_pca_index()
        df = pd.DataFrame({"HFSI_Weighted": w, "HFSI_PCA": p}).dropna()
        logger.info(
            f"Both indices ready: "
            f"{df.index[0].date()} → {df.index[-1].date()}  "
            f"({len(df)} months)"
        )
        return df

    @property
    def loadings(self) -> pd.DataFrame | None:
        """PCA loadings table (available after build_pca_index is called)."""
        return self._loadings
