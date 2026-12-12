from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
        "figure.dpi": 220,
    })


def generate_all_charts(
    df: pd.DataFrame,
    backtest_summary: pd.DataFrame,
    extras: Dict[str, Any],
    cfg: Dict[str, Any],
    output_dir: Path,
) -> list[Path]:
    _set_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[Path] = []
    bf = cfg["black_friday_actuals_20261211"]

    # Chart 1: Black Friday Shock (C01) & AI Funding / NVDA Guarantee Credit Spread (C02)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    labels_1a = ["S&P 500\n(US)", "Nasdaq\n(US Tech)", "KOSDAQ\n(KR Growth)", "KOSPI\n(5,064.32)"]
    vals_1a = [bf["sp500_ret_pct"], bf["nasdaq_ret_pct"], bf["kosdaq_ret_pct"], bf["kospi_ret_pct"]]
    colors_1a = ["#64748B", "#2563EB", "#EA580C", "#DC2626"]
    bars = ax1.bar(labels_1a, vals_1a, color=colors_1a, edgecolor="#0F172A", width=0.55)
    ax1.axhline(0, color="#0F172A", linewidth=0.9)
    ax1.set_ylim(-6.5, 0.8)
    ax1.set_ylabel("Daily Return on Dec 11, 2026 (%)", fontweight="bold")
    ax1.set_title("Chart 1A: Black Friday Shock (CPI 3.7% + Nscale 60T KRW)", fontweight="bold")
    ax1.grid(axis="y")
    for b, v in zip(bars, vals_1a):
        ax1.text(b.get_x() + b.get_width() / 2, v - 0.35, f"{v:.2f}%", ha="center", va="top", fontweight="bold")

    regimes = ["Normal Macro Regime", "AI Funding + NVDA Shock"]
    sp_norm = df.loc[~df["is_ai_funding_shock"], "ai_credit_spread_bp"].mean()
    sp_shock = df.loc[df["is_ai_funding_shock"], "ai_credit_spread_bp"].mean()
    ret_norm = df.loc[~df["is_ai_funding_shock"], "ai_neocloud_theme_ret"].mean() * 100.0
    ret_shock = df.loc[df["is_ai_funding_shock"], "ai_neocloud_theme_ret"].mean() * 100.0
    x = np.arange(len(regimes))
    w = 0.35
    b1 = ax2.bar(x - w / 2, [sp_norm, sp_shock], width=w, color="#1D4ED8")
    ax2.set_ylabel("AI Credit Spread (bp)", color="#1D4ED8", fontweight="bold")
    ax2.set_ylim(0, max(sp_shock * 1.25, 310))
    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes)
    ax2.set_title("Chart 1B: AI Funding Spread Surge & Theme Drawdown (2010-2026)", fontweight="bold")
    ax2.grid(axis="y")
    for bar in b1:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 6, f"{bar.get_height():.1f}bp", ha="center", fontweight="bold")

    ax2_r = ax2.twinx()
    b2 = ax2_r.bar(x + w / 2, [abs(ret_norm), abs(ret_shock)], width=w, color="#EA580C")
    ax2_r.set_ylabel("AI Neocloud Theme |Avg Return| (%)", color="#EA580C", fontweight="bold")
    ax2_r.set_ylim(0, max(abs(ret_shock) * 1.35, 8.0))
    for bar, raw_v in zip(b2, [ret_norm, ret_shock]):
        ax2_r.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.18, f"{raw_v:+.2f}%", ha="center", fontweight="bold")

    plt.tight_layout()
    p1 = output_dir / "chart_1_black_friday_cpi_nscale_shock_2010_2026.png"
    fig.savefig(p1, dpi=220)
    plt.close(fig)
    saved_files.append(p1)

    # Chart 2: Macro Goldilocks (C03, C04) & ORCL/MU Independent Guidance Elasticity (C05, C06)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    cond_goldi = (df["ppi_surprise"] <= 0.10) & df["retail_sales_surprise"].between(-0.35, 0.15)
    cond_hot = (df["ppi_surprise"] > 0.10) | (df["retail_sales_surprise"] > 0.15)
    cond_cold = (df["retail_sales_surprise"] < -0.35) & (df["ppi_surprise"] <= 0.10)

    def _ann_sh(s: pd.Series) -> float:
        return (s.mean() * 252.0) / (s.std(ddof=1) * np.sqrt(252.0))

    sh_vals = [_ann_sh(df.loc[cond_goldi, "nasdaq_ret"]), _ann_sh(df.loc[cond_hot, "nasdaq_ret"]), _ann_sh(df.loc[cond_cold, "nasdaq_ret"])]
    sh_labels = ["Goldilocks\n(PPI Calm + Mild Retail)", "Overheat / Inflation\n(PPI·Import·CA CPI)", "Sharp Slowdown\n(Retail·IP·Housing)"]
    bars2 = ax1.bar(sh_labels, sh_vals, color=["#059669", "#DC2626", "#475569"], edgecolor="#0F172A", width=0.52)
    ax1.axhline(0, color="#0F172A", linewidth=0.9)
    ax1.set_ylim(min(sh_vals) - 0.85, max(sh_vals) + 0.85)
    ax1.set_title("Chart 2A: Inflation & Real-Economy Regime Sharpe (2010-2026)", fontweight="bold")
    ax1.set_ylabel("Annualized Sharpe Ratio (Nasdaq)", fontweight="bold")
    ax1.grid(axis="y")
    for b, v in zip(bars2, sh_vals):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + (0.15 if v >= 0 else -0.15),
            f"{v:+.2f}",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontweight="bold",
        )

    df_tmp = df.copy()
    df_tmp["mu_q"] = pd.qcut(df_tmp["mu_hbm_guidance_surprise"], 4, labels=["Q1 (Miss)", "Q2 (Soft)", "Q3 (In-Line)", "Q4 (Beat)"])
    df_tmp["orcl_q"] = pd.qcut(df_tmp["orcl_capex_surprise"], 4, labels=["Q1 (Miss)", "Q2 (Soft)", "Q3 (In-Line)", "Q4 (Beat)"])
    mu_means = df_tmp.groupby("mu_q", observed=True)["kr_semi_large_ret"].mean() * 100.0
    orcl_means = df_tmp.groupby("orcl_q", observed=True)["ai_neocloud_theme_ret"].mean() * 100.0
    x2 = np.arange(4)
    ax2.bar(x2 - 0.18, orcl_means.values, width=0.35, color="#2563EB", label="ORCL CAPEX -> AI Infra (%)")
    ax2.bar(x2 + 0.18, mu_means.values, width=0.35, color="#059669", label="MU HBM -> KR Semi Leaders (%)")
    ax2.axhline(0, color="#0F172A", linewidth=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Q1 (Miss)", "Q2 (Soft)", "Q3 (In-Line)", "Q4 (Beat)"])
    ax2.set_title("Chart 2B: ORCL (Mon) & Micron HBM (Thu) Guidance Elasticity", fontweight="bold")
    ax2.set_ylabel("Average Daily Return (%)", fontweight="bold")
    ax2.legend()
    ax2.grid(axis="y")

    plt.tight_layout()
    p2 = output_dir / "chart_2_macro_goldilocks_and_orcl_mu_guidance.png"
    fig.savefig(p2, dpi=220)
    plt.close(fig)
    saved_files.append(p2)

    # Chart 3: BOK/ECB/BOE/BOJ & Quadruple Witching (C07-C09) + 23h & Year-End Flow (C10-C11)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    cats_3a = ["Normal Day", "BOJ Hawkish\n(1.50%)", "Quad Witching", "Super Friday\n(BOJ + QW)"]
    masks_3a = [
        ~(df["is_boj_hawkish"] | df["is_quad_witching"]),
        df["is_boj_hawkish"] & (~df["is_quad_witching"]),
        df["is_quad_witching"] & (~df["is_boj_hawkish"]),
        df["is_super_friday"],
    ]
    ir_vals = [df.loc[m, "intraday_range_pct"].mean() for m in masks_3a]
    cd_vals = [df.loc[m, "closing_distortion_pct"].mean() for m in masks_3a]
    x3 = np.arange(len(cats_3a))
    ax1.bar(x3 - 0.18, ir_vals, width=0.35, color="#1E293B", label="Intraday Range (%)")
    ax1.bar(x3 + 0.18, cd_vals, width=0.35, color="#E11D48", label="Closing Distortion (%)")
    ax1.set_xticks(x3)
    ax1.set_xticklabels(cats_3a)
    ax1.set_ylabel("Volatility / Distortion (%)", fontweight="bold")
    ax1.set_title("Chart 3A: BOJ 1.50% & Quadruple Witching Volatility Spike", fontweight="bold")
    ax1.legend()
    ax1.grid(axis="y")

    ye_div = df.loc[df["is_yearend_tax_div_window"], "div_finance_ret"].mean() * 100.0
    ye_kosdaq = df.loc[df["is_yearend_tax_div_window"], "kosdaq_ret"].mean() * 100.0
    cats_3b = ["US-KR Corr\n(Pre-23h)", "US-KR Corr\n(23h Era)", "Year-End\nDiv/Fin (%/d)", "Year-End\nKOSDAQ (%/d)"]
    vals_3b = [extras["corr_pre_23h"], extras["corr_post_23h"], ye_div, ye_kosdaq]
    bars3b = ax2.bar(cats_3b, vals_3b, color=["#64748B", "#2563EB", "#059669", "#DC2626"], edgecolor="#0F172A", width=0.52)
    ax2.axhline(0, color="#0F172A", linewidth=0.9)
    ax2.set_ylim(min(vals_3b) - 0.16, max(vals_3b) + 0.16)
    ax2.set_title("Chart 3B: 23h Trading Sync & Year-End Dividend vs Tax-Loss Flow", fontweight="bold")
    ax2.set_ylabel("Correlation (r) / Daily Return (%)", fontweight="bold")
    ax2.grid(axis="y")
    for b, v in zip(bars3b, vals_3b):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + (0.03 if v >= 0 else -0.03),
            f"{v:+.2f}",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontweight="bold",
        )

    plt.tight_layout()
    p3 = output_dir / "chart_3_boj_quad_witching_23h_yearend_flow.png"
    fig.savefig(p3, dpi=220)
    plt.close(fig)
    saved_files.append(p3)

    # Chart 4: 6-Strategy & 3-Principles Backtest Comparison (C12-C15)
    fig, ax = plt.subplots(figsize=(14.0, 5.8))
    df_plot = backtest_summary.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(df_plot))
    bar_colors = ["#059669", "#2563EB", "#F59E0B", "#EA580C", "#DC2626", "#64748B"]
    ax.barh(y_pos, df_plot["sharpe_ratio"], height=0.55, color=bar_colors, edgecolor="#0F172A")
    ax.axvline(0, color="#0F172A", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["strategy"], fontweight="bold", fontsize=9.8)
    ax.set_xlabel("Annualized Sharpe Ratio (Risk-Adjusted Return, 2010-2026)", fontweight="bold")
    ax.set_title("Chart 4: Dec W3 Superweek Portfolio & 3-Principles Backtest (2010-2026)", fontweight="bold", fontsize=12)
    ax.set_xlim(-1.05, max(df_plot["sharpe_ratio"].max() + 1.05, 1.9))
    ax.grid(axis="x")

    for i, row in df_plot.iterrows():
        x_text = max(row["sharpe_ratio"], 0.0) + 0.04
        label_txt = f"Sharpe {row['sharpe_ratio']:+.3f} | CAGR {row['cagr_pct']:+.2f}% | MDD {row['max_drawdown_pct']:.2f}%"
        ax.text(x_text, i, label_txt, va="center", ha="left", fontweight="bold", fontsize=9.2)

    plt.tight_layout()
    p4 = output_dir / "chart_4_superweek_portfolio_sharpe_roadmap.png"
    fig.savefig(p4, dpi=220)
    plt.close(fig)
    saved_files.append(p4)

    return saved_files
