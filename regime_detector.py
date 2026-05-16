"""
regime_detector.py — Markov-Switching Regime Detection for the HFSI.

Method: Hamilton (1989) hidden Markov model via statsmodels MarkovRegression.
        Switching variance is allowed so each regime can have its own volatility
        — empirically important since crisis regimes are more volatile.

Regimes are labeled by ordering the estimated regime means from lowest
(Expansion) to highest (Crisis).

Outputs
-------
  smoothed_probs  — P(regime_t | all data), computed via Kim (1994) smoother
  regime_series   — most likely regime at each month
  transition_matrix — P(regime_t+1 = j | regime_t = i)
  regime_statistics — descriptive stats per regime
"""

import logging
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from config import EM_ITERATIONS, N_REGIMES, SEARCH_REPS

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ── Regime metadata ────────────────────────────────────────────────────────────
REGIME_LABELS = {0: "Expansion", 1: "Stress", 2: "Crisis"}
REGIME_COLORS = {
    "Expansion": "#2ecc71",   # green
    "Stress":    "#f39c12",   # amber
    "Crisis":    "#e74c3c",   # red
}


class RegimeDetector:
    """
    Fit a Markov-Switching model on the HFSI and extract regime probabilities.

    Parameters
    ----------
    index : pd.Series
        The HFSI time series (standardized, monthly).
    n_regimes : int
        Number of latent regimes to fit (default 3).
    """

    def __init__(self, index: pd.Series, n_regimes: int = N_REGIMES):
        self.index = index.dropna()
        self.n_regimes = n_regimes
        self._result = None
        self._label_map: dict[int, str] = {}   # internal regime id → label

        # Populated after calling the relevant methods
        self.smoothed_probs: pd.DataFrame | None = None
        self.regime_series: pd.Series | None = None

    # ── Fitting ────────────────────────────────────────────────────────────────

    def fit(self) -> None:
        """
        Estimate the Markov-Switching model via the EM algorithm.

        switching_variance=True allows each regime to have its own error
        variance — this matters because financial crises are characterized
        by elevated volatility, not just a level shift.
        """
        logger.info(
            f"Fitting {self.n_regimes}-regime Markov-Switching model "
            f"({len(self.index)} observations)..."
        )
        model = MarkovRegression(
            self.index,
            k_regimes=self.n_regimes,
            trend="c",              # constant per regime (regime-specific mean)
            switching_variance=True,
        )
        self._result = model.fit(
            em_iter=EM_ITERATIONS,
            search_reps=SEARCH_REPS,  # multiple random starts → avoid local optima
            disp=False,
        )
        logger.info(
            f"Model converged.  "
            f"Log-likelihood: {self._result.llf:.2f}  "
            f"AIC: {self._result.aic:.2f}  "
            f"BIC: {self._result.bic:.2f}"
        )
        self._build_label_map()

    def _build_label_map(self) -> None:
        """
        Order internal regime IDs by their estimated mean (ascending),
        then assign Expansion / Stress / Crisis labels.
        """
        regime_means = {}
        for i in range(self.n_regimes):
            try:
                regime_means[i] = self._result.params[f"const[{i}]"]
            except KeyError:
                regime_means[i] = float("nan")

        ordered = sorted(regime_means, key=lambda x: regime_means[x])
        self._label_map = {
            ordered[i]: list(REGIME_LABELS.values())[i]
            for i in range(self.n_regimes)
        }
        logger.info(f"Regime label map: {self._label_map}")

    # ── Probabilities ──────────────────────────────────────────────────────────

    def get_smoothed_probabilities(self) -> pd.DataFrame:
        """
        Return the Kim (1994) smoothed marginal probabilities.

        Smoothed (full-sample) probabilities are preferred over filtered
        (one-sided) probabilities for ex-post analysis because they use all
        available information.

        Returns
        -------
        pd.DataFrame
            Columns: ['Expansion', 'Stress', 'Crisis']
            Each cell P(regime_t = k | y_1, ..., y_T).
        """
        if self._result is None:
            self.fit()

        raw = self._result.smoothed_marginal_probabilities
        # Rename columns from integer regime IDs to human labels
        label_cols = [self._label_map[i] for i in range(self.n_regimes)]
        raw.columns = label_cols
        self.smoothed_probs = raw
        return raw

    def get_most_likely_regime(self) -> pd.Series:
        """
        Assign each month to its most probable regime (argmax of smoothed probs).

        Returns
        -------
        pd.Series
            Values in {'Expansion', 'Stress', 'Crisis'}, indexed by date.
        """
        if self.smoothed_probs is None:
            self.get_smoothed_probabilities()

        regime = self.smoothed_probs.idxmax(axis=1)
        regime.name = "Regime"
        self.regime_series = regime
        return regime

    # ── Diagnostics ────────────────────────────────────────────────────────────

    def transition_matrix(self) -> pd.DataFrame:
        """
        Return the estimated transition probability matrix.

        Entry (i, j) = P(next month in regime j | currently in regime i).
        Diagonal entries represent regime persistence.
        """
        if self._result is None:
            self.fit()

        n = self.n_regimes
        labels = [self._label_map[i] for i in range(n)]
        mat = np.zeros((n, n))

        for i in range(n):
            for j in range(n):
                key = f"p[{i}->{j}]"
                if key in self._result.params:
                    mat[i, j] = self._result.params[key]

        # Normalize rows (should already sum to 1, but guard against rounding)
        row_sums = mat.sum(axis=1, keepdims=True)
        mat = mat / np.where(row_sums == 0, 1, row_sums)

        return pd.DataFrame(mat, index=labels, columns=labels)

    def regime_statistics(self) -> pd.DataFrame:
        """
        Descriptive statistics for the HFSI within each regime.

        Includes mean, std, min, max, number of months, and % of sample.
        """
        if self.regime_series is None:
            self.get_most_likely_regime()

        combined = pd.DataFrame(
            {"HFSI": self.index, "Regime": self.regime_series}
        ).dropna()

        stats = (
            combined.groupby("Regime")["HFSI"]
            .agg(Mean="mean", Std="std", Min="min", Max="max", Months="count")
            .round(3)
        )
        stats["% of Sample"] = (
            stats["Months"] / stats["Months"].sum() * 100
        ).round(1)

        # Order rows: Expansion → Stress → Crisis
        ordered_labels = [l for l in ["Expansion", "Stress", "Crisis"] if l in stats.index]
        return stats.loc[ordered_labels]
