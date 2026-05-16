"""
visualizer.py — Publication-quality charts for the HFSI project.

Charts produced
---------------
  01_hfsi_overview.png          — Both HFSI variants with NBER shading
  02_component_contributions.png — Stacked bar: each indicator's contribution
  03_regime_detection.png        — 3-panel: colored HFSI, regime probs, timeline
  04_lead_lag_analysis.png       — Cross-correlation at each lag (bar chart)
  05_pca_loadings.png            — Horizontal bar: PC1 factor loadings
"""

import os

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from config import FIG_DPI, OUTPUT_DIR
from regime_detector import REGIME_COLORS

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Shared style settings ──────────────────────────────────────────────────────
RECESSION_COLOR = "#d5d5d5"
FONT_TITLE   = {"fontsize": 13, "fontweight": "bold"}
FONT_SUBTITLE = {"fontsize": 10}
FONT_AXIS    = {"fontsize": 9}
FONT_LEGEND  = {"fontsize": 8}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ── Helper: NBER recession shading ────────────────────────────────────────────

def _shade_recessions(ax: plt.Axes, recession: pd.Series | None) -> None:
    """Add grey shading for NBER recession periods to a matplotlib axis."""
    if recession is None:
        return
    in_rec, start = False, None
    for date, val in recession.items():
        if val == 1 and not in_rec:
            in_rec, start = True, date
        elif val == 0 and in_rec:
            ax.axvspan(start, date, color=RECESSION_COLOR, alpha=0.5, zorder=0)
            in_rec = False
    if in_rec and start is not None:
        ax.axvspan(start, recession.index[-1], color=RECESSION_COLOR, alpha=0.5, zorder=0)


def _save(fig: plt.Figure, filename: str) -> None:
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    print(f"  ✓ Saved → {path}")


# ── Chart 1: HFSI Overview ────────────────────────────────────────────────────

def plot_index_overview(
    hfsi: pd.DataFrame,
    recession: pd.Series | None = None,
    save: bool = True,
) -> plt.Figure:
    """
    Two-panel plot showing HFSI_Weighted (top) and HFSI_PCA (bottom)
    with NBER recession shading and ±1 std reference lines.
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(
        "Household Financial Stress Index (HFSI)\n"
        "Shaded areas = NBER recessions | Dashed lines = ±1 standard deviation",
        **FONT_TITLE,
    )

    panels = [
        ("HFSI_Weighted", "Equal-Weighted Composite"),
        ("HFSI_PCA",      "PCA-Based (First Principal Component)"),
    ]

    for ax, (col, subtitle) in zip(axes, panels):
        if col not in hfsi.columns:
            continue
        _shade_recessions(ax, recession)

        y = hfsi[col]
        ax.plot(y.index, y.values, color="#2c3e50", linewidth=1.4, zorder=3)
        ax.fill_between(y.index, y.values, 0,
                        where=y > 0, alpha=0.15, color="#e74c3c", zorder=2)
        ax.fill_between(y.index, y.values, 0,
                        where=y <= 0, alpha=0.15, color="#27ae60", zorder=2)
        ax.axhline(0,  color="grey",    linewidth=0.7, linestyle="--")
        ax.axhline(1,  color="#e74c3c", linewidth=0.7, linestyle=":",
                   alpha=0.8, label="+1 std (stress threshold)")
        ax.axhline(-1, color="#27ae60", linewidth=0.7, linestyle=":",
                   alpha=0.8, label="−1 std")

        ax.set_title(subtitle, **FONT_SUBTITLE, loc="left")
        ax.set_ylabel("Standard Deviations", **FONT_AXIS)
        ax.legend(**FONT_LEGEND, loc="upper left")
        ax.grid(axis="y", alpha=0.25)

    rec_patch = mpatches.Patch(color=RECESSION_COLOR, alpha=0.5, label="NBER Recession")
    fig.legend(handles=[rec_patch], loc="upper right", **FONT_LEGEND)
    plt.tight_layout()

    if save:
        _save(fig, "01_hfsi_overview.png")
    return fig


# ── Chart 2: Component Contributions ─────────────────────────────────────────

def plot_component_contributions(
    normalized: pd.DataFrame,
    hfsi: pd.Series,
    save: bool = True,
) -> plt.Figure:
    """
    Stacked bar chart showing how each normalized indicator contributes
    to the equal-weighted HFSI at each point in time.
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.suptitle(
        "Component Contributions to HFSI (Equal-Weighted)\n"
        "Each bar = contribution of one indicator (positive = adds stress)",
        **FONT_TITLE,
    )

    colors = plt.cm.tab10(np.linspace(0, 1, len(normalized.columns)))
    pos_bottom = np.zeros(len(normalized))
    neg_bottom = np.zeros(len(normalized))
    bar_width = 20  # days (matplotlib date axis)

    for i, col in enumerate(normalized.columns):
        vals = normalized[col].values / len(normalized.columns)  # equal share
        pos = np.where(vals > 0, vals, 0)
        neg = np.where(vals < 0, vals, 0)
        label = col.replace("_", " ").title()
        ax.bar(normalized.index, pos, bottom=pos_bottom, width=bar_width,
               color=colors[i], alpha=0.85, label=label)
        ax.bar(normalized.index, neg, bottom=neg_bottom, width=bar_width,
               color=colors[i], alpha=0.85)
        pos_bottom += pos
        neg_bottom += neg

    # Overlay composite line
    ax.plot(hfsi.index, hfsi.values, color="black", linewidth=1.5,
            label="HFSI Composite", zorder=5)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("Contribution (std devs)", **FONT_AXIS)
    ax.legend(**FONT_LEGEND, loc="upper left", ncol=2, framealpha=0.8)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    if save:
        _save(fig, "02_component_contributions.png")
    return fig


# ── Chart 3: Regime Detection (3-panel) ──────────────────────────────────────

def plot_regime_probabilities(
    hfsi: pd.Series,
    smoothed_probs: pd.DataFrame,
    regime_series: pd.Series,
    recession: pd.Series | None = None,
    save: bool = True,
) -> plt.Figure:
    """
    Three-panel figure:
      Top    — HFSI coloured by most-likely regime + NBER shading
      Middle — Smoothed P(regime_t | all data) for each regime
      Bottom — Regime timeline (colour bands)
    """
    fig = plt.figure(figsize=(14, 11))
    gs = GridSpec(3, 1, figure=fig, hspace=0.45, height_ratios=[2, 2, 1])
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])
    fig.suptitle("Markov-Switching Regime Detection (3 Regimes)", **FONT_TITLE)

    # Panel 1: HFSI colored by regime
    _shade_recessions(ax1, recession)
    ax1.plot(hfsi.index, hfsi.values, color="black", linewidth=0.5, alpha=0.35, zorder=1)
    for regime, color in REGIME_COLORS.items():
        mask = regime_series == regime
        ax1.scatter(
            hfsi[mask].index, hfsi[mask].values,
            color=color, s=8, zorder=3, label=regime,
        )
    ax1.axhline(0, color="grey", linewidth=0.6, linestyle="--")
    ax1.set_title("HFSI Coloured by Most Likely Regime", **FONT_SUBTITLE, loc="left")
    ax1.set_ylabel("Std Devs", **FONT_AXIS)
    ax1.legend(**FONT_LEGEND)
    ax1.grid(axis="y", alpha=0.25)

    # Panel 2: Smoothed regime probabilities
    for col in smoothed_probs.columns:
        color = REGIME_COLORS.get(col, "grey")
        ax2.plot(smoothed_probs.index, smoothed_probs[col],
                 color=color, linewidth=1.3, label=f"P({col})")
    ax2.set_ylim(0, 1)
    ax2.set_title("Smoothed Regime Probabilities  P(regime | all data)", **FONT_SUBTITLE, loc="left")
    ax2.set_ylabel("Probability", **FONT_AXIS)
    ax2.legend(**FONT_LEGEND, loc="upper left")
    ax2.grid(axis="y", alpha=0.25)

    # Panel 3: Regime timeline
    for regime, color in REGIME_COLORS.items():
        mask = regime_series == regime
        ax3.fill_between(regime_series.index, 0, 1,
                         where=mask, color=color, alpha=0.7, label=regime)
    ax3.set_yticks([])
    ax3.set_title("Regime Timeline", **FONT_SUBTITLE, loc="left")
    ax3.legend(**FONT_LEGEND, loc="upper left", ncol=3)

    plt.tight_layout()
    if save:
        _save(fig, "03_regime_detection.png")
    return fig


# ── Chart 4: Lead-Lag Analysis ────────────────────────────────────────────────

def plot_lead_lag(lead_lag_df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """
    Bar chart of cross-correlations at each lag.
    Dark bars = statistically significant (p < 0.05).
    Positive lag = HFSI leads the official series.
    """
    targets = lead_lag_df["Target"].unique()
    n = len(targets)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5), sharey=False)
    if n == 1:
        axes = [axes]
    fig.suptitle(
        "Lead-Lag Cross-Correlation: HFSI vs. Official Statistics\n"
        "Positive lag = HFSI leads official release by that many months",
        **FONT_TITLE,
    )

    for ax, target in zip(axes, targets):
        sub = lead_lag_df[lead_lag_df["Target"] == target].copy()
        colors = np.where(sub["Significant (5%)"], "#2c3e50", "#bdc3c7")
        ax.bar(sub["Lag (months)"], sub["Correlation"], color=colors, width=0.7)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(0, color="#e74c3c", linewidth=0.9, linestyle="--", alpha=0.6,
                   label="Contemporaneous")
        ax.set_xlabel("Lag (months) — positive = HFSI leads", **FONT_AXIS)
        ax.set_ylabel("Correlation", **FONT_AXIS)
        ax.set_title(
            target.replace("_yoy", " YoY").replace("_", " ").title(),
            **FONT_SUBTITLE,
        )
        ax.legend(**FONT_LEGEND)
        ax.grid(axis="y", alpha=0.25)
        ax.annotate("Dark = significant at 5%", xy=(0.02, 0.02),
                    xycoords="axes fraction", **FONT_LEGEND, color="grey")

    plt.tight_layout()
    if save:
        _save(fig, "04_lead_lag_analysis.png")
    return fig


# ── Chart 5: PCA Loadings ─────────────────────────────────────────────────────

def plot_pca_loadings(loadings: pd.DataFrame, save: bool = True) -> plt.Figure:
    """
    Horizontal bar chart of PC1 factor loadings.
    Red = indicator raises stress | Green = indicator lowers stress.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle(
        "PCA Factor Loadings — PC1 (Household Stress Factor)\n"
        "Red = raises stress  |  Green = lowers stress",
        **FONT_TITLE,
    )

    vals = loadings["PC1_loading"]
    labels = loadings.index.str.replace("_", " ").str.title()
    colors = ["#e74c3c" if v > 0 else "#27ae60" for v in vals]

    ax.barh(labels, vals, color=colors, edgecolor="white", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Loading on PC1", **FONT_AXIS)
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()

    if save:
        _save(fig, "05_pca_loadings.png")
    return fig
