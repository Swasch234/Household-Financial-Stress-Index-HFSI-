"""
data_fetcher.py — Fetch and harmonize macro-financial series from FRED.

Key design choices:
  • All series are resampled to monthly end-of-period to ensure alignment.
  • Quarterly series (delinquency, charge-off, debt service) are forward-filled
    within the quarter — this mirrors point-in-time availability and avoids
    look-ahead bias.
  • Weekly series (mortgage rate) are averaged to monthly.
  • Rows with >50% missing values are dropped before returning the master frame.
"""

import logging
import pandas as pd
from fredapi import Fred

from config import (
    FRED_API_KEY,
    SERIES,
    BENCHMARK_SERIES,
    START_DATE,
    END_DATE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


class FREDDataFetcher:
    """
    Downloads all HFSI constituent series and benchmark series from FRED,
    harmonizes to monthly frequency, and returns a single aligned DataFrame.

    Parameters
    ----------
    api_key : str
        FRED API key.  Defaults to config.FRED_API_KEY.
    """

    def __init__(self, api_key: str = FRED_API_KEY):
        if not api_key or not api_key.strip():
            raise ValueError(
                "Please set your FRED API key in config.py or via the "
                "FRED_API_KEY environment variable.\n"
                "Get a free key at: https://fred.stlouisfed.org/docs/api/api_key.html"
            )
        self.fred = Fred(api_key=api_key)
        logger.info("FRED API connection established.")

    # ── Low-level fetch ────────────────────────────────────────────────────────

    def _fetch_raw(
        self,
        series_id: str,
        start: str = START_DATE,
        end: str = END_DATE,
    ) -> pd.Series:
        """Pull one series from FRED and return as a named pd.Series."""
        try:
            s = self.fred.get_series(
                series_id,
                observation_start=start,
                observation_end=end,
            )
            s.name = series_id
            logger.info(
                f"  Fetched {series_id:20s}: "
                f"{len(s):5d} obs  "
                f"({s.index[0].date()} → {s.index[-1].date()})"
            )
            return s
        except Exception as exc:
            logger.error(f"Failed to fetch {series_id}: {exc}")
            raise

    # ── Frequency harmonization ────────────────────────────────────────────────

    @staticmethod
    def _to_monthly(s: pd.Series, source_freq: str) -> pd.Series:
        """
        Resample any source frequency to monthly end-of-period.

        • Weekly  → monthly mean  (e.g. mortgage rate)
        • Monthly → month-end resample (no-op for most monthly series)
        • Quarterly → last observation, then forward-fill to fill intra-quarter
                      months (avoids look-ahead: the Q value is only 'known'
                      at quarter end)
        """
        if source_freq == "W":
            return s.resample("ME").mean()
        elif source_freq == "Q":
            # Resample to month-end; quarterly dates land on quarter-end already.
            monthly = s.resample("ME").last()
            # Forward-fill: carry the Q value into the next two months.
            # This is correct because the quarterly figure is released with a lag
            # and is treated as known from the release date onward.
            return monthly.ffill(limit=2)
        else:  # "M" or daily
            return s.resample("ME").last()

    # ── Public API ─────────────────────────────────────────────────────────────

    def fetch_all(self) -> pd.DataFrame:
        """
        Fetch all HFSI constituent series, harmonize to monthly, and return
        a single DataFrame (rows = months, columns = indicator names).

        Rows with > 50% missing values across columns are dropped.
        """
        logger.info("── Fetching stress indicator series ──────────────────────")
        frames: dict[str, pd.Series] = {}

        for name, meta in SERIES.items():
            raw = self._fetch_raw(meta["id"])
            monthly = self._to_monthly(raw, meta["frequency"])
            frames[name] = monthly

        df = pd.DataFrame(frames)

        # Drop months where more than half the series are unavailable
        missing_share = df.isnull().mean(axis=1)
        df = df[missing_share <= 0.5]

        logger.info(
            f"\nMaster dataset: {df.shape[0]} months × {df.shape[1]} series  "
            f"({df.index[0].date()} → {df.index[-1].date()})"
        )
        return df

    def fetch_benchmarks(self) -> pd.DataFrame:
        """
        Fetch validation / benchmark series (PCE, retail sales, NBER recession).
        All are harmonized to monthly end-of-period.
        """
        logger.info("── Fetching benchmark series ─────────────────────────────")
        frames: dict[str, pd.Series] = {}

        for name, meta in BENCHMARK_SERIES.items():
            raw = self._fetch_raw(meta["id"])
            # All benchmark series are monthly or binary — simple resample
            frames[name] = raw.resample("ME").last().ffill()

        return pd.DataFrame(frames)
