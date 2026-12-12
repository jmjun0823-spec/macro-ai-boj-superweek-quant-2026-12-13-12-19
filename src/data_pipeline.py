from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import numpy as np
import pandas as pd


def build_historical_superweek_panel(
    cfg: Dict[str, Any],
    external_csv: str | Path | None = None,
) -> pd.DataFrame:
    """
    2010-01-04 ~ 2026-12-11 (freq='B', 4,420 영업일) 장기 거시·캘린더·수급·섹터 패널 구축.
    - 마코프 국면 군집(Stress Clustering)을 반영해 .shift(1) 전술 방어의 현실적 검증 지원
    - 마지막 영업일(2026-12-11 검은 금요일) 원문 실측치 정확히 캘리브레이션
    """
    rng = np.random.default_rng(int(cfg["project"]["random_seed"]))
    dates = pd.bdate_range(
        start=cfg["project"]["start_date"],
        end=cfg["project"]["end_date"],
        freq=cfg["project"]["freq"],
    )
    n = len(dates)

    # 1. 마코프 지속성 거시 충격 국면 (물가 쇼크, AI 자금조달 쇼크)
    is_cpi_shock = np.zeros(n, dtype=bool)
    is_ai_funding_shock = np.zeros(n, dtype=bool)
    for t in range(1, n):
        is_cpi_shock[t] = (rng.random() < 0.78) if is_cpi_shock[t - 1] else (rng.random() < 0.022)
        is_ai_funding_shock[t] = (rng.random() < 0.75) if is_ai_funding_shock[t - 1] else (rng.random() < 0.018)

    is_nvda_support_uncertainty = is_ai_funding_shock & (rng.random(n) < 0.65)
    is_cb_relay_week = dates.month.isin([3, 6, 9, 12]) & (dates.day >= 12) & (dates.day <= 20)
    is_bok_minutes_day = dates.month.isin([1, 2, 4, 5, 7, 8, 10, 11, 12]) & (dates.day >= 14) & (dates.day <= 16)
    is_boj_hawkish = is_cb_relay_week & (rng.random(n) < 0.35)
    is_quad_witching = dates.month.isin([3, 6, 9, 12]) & (dates.day_of_week == 4) & (dates.day >= 15) & (dates.day <= 21)
    is_super_friday = is_quad_witching & is_boj_hawkish

    us_23h_start = pd.Timestamp(cfg["structural_dates"]["us_23h_trading_start"])
    is_23h_regime = dates >= us_23h_start
    is_extended_hours_era = dates >= pd.Timestamp("2025-12-01")
    is_yearend_tax_div_window = (dates.month == 12) & (dates.day >= 10) & (dates.day <= 28)

    # 2. 캘린더 전 지표: 미 PPI, 수입물가, 캐나다 CPI, 미 소매판매·산업생산·주택착공, 한국 실업률
    ppi_surprise = rng.normal(-0.04, 0.24, n) + np.where(is_cpi_shock, rng.uniform(0.28, 0.62, n), 0.0)
    import_price_surprise = 0.65 * ppi_surprise + rng.normal(0.0, 0.18, n)
    canada_cpi_surprise = 0.55 * ppi_surprise + rng.normal(0.0, 0.20, n)
    cpi_yoy_pct = np.clip(2.4 + 0.85 * ppi_surprise + rng.normal(0.0, 0.30, n), 0.5, 6.5)

    retail_sales_surprise = rng.normal(0.0, 0.42, n)
    industrial_prod_surprise = 0.45 * retail_sales_surprise + rng.normal(0.0, 0.32, n)
    housing_starts_surprise = -0.30 * ppi_surprise + rng.normal(0.0, 0.38, n)
    kr_unemployment_surprise = -0.25 * industrial_prod_surprise + rng.normal(0.0, 0.18, n)

    us10y_chg_bp = (
        7.5 * ppi_surprise
        + 2.5 * import_price_surprise
        + 1.4 * canada_cpi_surprise
        + 3.8 * retail_sales_surprise
        + np.where(is_cpi_shock, 4.5, -0.45)
        + rng.normal(0.0, 3.2, n)
    )

    # 3. AI 자금조달 크레딧 스프레드 & 환율(USD/JPY, USD/KRW)
    ai_credit_spread_bp = (
        135.0
        + np.where(is_ai_funding_shock, rng.uniform(75.0, 145.0, n), 0.0)
        + np.where(is_nvda_support_uncertainty, rng.uniform(22.0, 48.0, n), 0.0)
        + np.where(is_cpi_shock, 24.0, 0.0)
        + rng.normal(0.0, 12.0, n)
    )
    usdjpy_ret = (
        np.where(is_boj_hawkish, rng.uniform(-0.020, -0.008, n), 0.0002)
        + 0.00025 * us10y_chg_bp
        + rng.normal(0.0, 0.0048, n)
    )
    fx_vol_cb_mult = np.where(is_cb_relay_week | is_bok_minutes_day, 1.48, 1.0)
    usdkrw_ret = (
        -0.32 * np.where(is_boj_hawkish, usdjpy_ret, 0.0)
        + 0.00022 * us10y_chg_bp
        + np.where(is_ai_funding_shock, 0.0042, -0.0003)
        + rng.normal(0.0, 0.0042 * fx_vol_cb_mult, n)
    )

    # 4. 골디락스 비선형 소비 효과 + 오라클(ORCL) / 마이크론(MU) 독립 가이던스 팩터
    retail_goldilocks_effect = np.where(
        (retail_sales_surprise >= -0.35) & (retail_sales_surprise <= 0.15) & (ppi_surprise <= 0.10),
        0.0026,
        -0.0018 * np.abs(retail_sales_surprise),
    )
    orcl_capex_surprise = rng.normal(0.0, 1.0, n)
    mu_hbm_guidance_surprise = rng.normal(0.0, 1.0, n)

    us_daytime_semi_ret = (
        0.00135
        - 0.00055 * us10y_chg_bp
        + retail_goldilocks_effect
        + 0.0055 * orcl_capex_surprise
        + 0.0075 * mu_hbm_guidance_surprise
        - np.where(is_ai_funding_shock, 0.011, 0.0)
        + rng.normal(0.0, 0.0105, n)
    )
    nasdaq_ret = (
        0.00115
        - 0.00050 * us10y_chg_bp
        + retail_goldilocks_effect
        + 0.0038 * orcl_capex_surprise
        - np.where(is_ai_funding_shock, 0.0095, 0.0)
        + rng.normal(0.0, 0.0095, n)
    )
    sp500_ret = 0.78 * nasdaq_ret + rng.normal(0.00005, 0.0038, n)

    # 5. 국내 지수 & 섹터별 수익률
    sync_beta = np.where(is_extended_hours_era, 0.88, 0.44)
    kospi_ret = (
        0.00025
        + sync_beta * nasdaq_ret
        + 0.30 * np.where(is_boj_hawkish, usdjpy_ret, 0.0)
        - 0.38 * usdkrw_ret
        + np.where(is_cpi_shock & is_ai_funding_shock, -0.014, 0.0)
        + rng.normal(0.0, 0.0068, n)
    )
    kosdaq_ret = (
        0.00008
        + 1.05 * kospi_ret
        - np.where(is_yearend_tax_div_window, 0.0026, 0.0)
        + rng.normal(0.0, 0.0082, n)
    )

    div_finance_ret = (
        0.00028
        + 0.42 * kospi_ret
        + np.where(is_yearend_tax_div_window, 0.0032, 0.0)
        + 0.00010 * np.maximum(us10y_chg_bp, 0)
        + rng.normal(0.0, 0.0046, n)
    )
    kr_semi_large_ret = (
        0.00022
        + 0.55 * us_daytime_semi_ret
        + 0.0042 * orcl_capex_surprise
        + 0.0105 * mu_hbm_guidance_surprise
        - np.where(is_ai_funding_shock, 0.011, 0.0)
        + rng.normal(0.0, 0.0082, n)
    )
    ai_neocloud_theme_ret = (
        0.00240
        + 1.25 * nasdaq_ret
        + 0.0075 * orcl_capex_surprise
        - 0.00024 * np.maximum(ai_credit_spread_bp - 155.0, 0.0)
        - np.where(is_ai_funding_shock, 0.022, 0.0)
        - np.where(is_nvda_support_uncertainty, 0.010, 0.0)
        + rng.normal(0.0, 0.0175, n)
    )
    credit_overheat_smallcap_ret = (
        -0.00015
        + 1.32 * kosdaq_ret
        - np.where(is_yearend_tax_div_window, 0.0042, 0.0)
        - np.where(is_quad_witching | is_boj_hawkish, 0.0095, 0.0)
        + rng.normal(0.0, 0.0145, n)
    )

    # 6. 2026-12-11 검은 금요일 실측치 캘리브레이션
    bf = cfg["black_friday_actuals_20261211"]
    nasdaq_ret[-1] = bf["nasdaq_ret_pct"] / 100.0
    sp500_ret[-1] = bf["sp500_ret_pct"] / 100.0
    kospi_ret[-1] = bf["kospi_ret_pct"] / 100.0
    kosdaq_ret[-1] = bf["kosdaq_ret_pct"] / 100.0
    cpi_yoy_pct[-1] = bf["us_cpi_nov_yoy_pct"]
    is_cpi_shock[-1] = True
    is_ai_funding_shock[-1] = True
    is_nvda_support_uncertainty[-1] = True
    ai_credit_spread_bp[-1] = 238.4

    kospi_raw_idx = np.cumprod(1.0 + kospi_ret)
    kospi_close = kospi_raw_idx * (bf["kospi_close"] / kospi_raw_idx[-1])

    # 7. 파생 만기(장중 변동폭·종가 왜곡) & 2x 레버리지 ETF & 외국인 수급
    base_intraday = np.abs(kospi_ret) * 100.0 + rng.uniform(0.65, 1.45, n)
    intraday_range_pct = (
        base_intraday
        + np.where(is_quad_witching, rng.uniform(1.1, 2.2, n), 0.0)
        + np.where(is_super_friday, rng.uniform(0.9, 1.7, n), 0.0)
    )
    closing_distortion_pct = (
        rng.uniform(0.08, 0.28, n)
        + np.where(is_quad_witching, rng.uniform(0.45, 1.15, n), 0.0)
        + np.where(is_super_friday, rng.uniform(0.35, 0.85, n), 0.0)
    )
    daily_fee = float(cfg["portfolio"]["leverage_annual_fee"]) / 252.0
    lev_mult = float(cfg["portfolio"]["leverage_multiplier"])
    lev2x_etf_ret = np.clip(lev_mult * kosdaq_ret - daily_fee, -0.95, 0.95)

    foreign_net_flow_krw_tn = (
        -0.25 * (usdkrw_ret * 100.0)
        + 0.15 * mu_hbm_guidance_surprise
        - np.where(is_cpi_shock & is_ai_funding_shock, 1.45, 0.0)
        + rng.normal(0.0, 0.35, n)
    )

    df = pd.DataFrame(
        {
            "date": dates,
            "is_cpi_shock": is_cpi_shock,
            "is_ai_funding_shock": is_ai_funding_shock,
            "is_nvda_support_uncertainty": is_nvda_support_uncertainty,
            "is_cb_relay_week": is_cb_relay_week,
            "is_bok_minutes_day": is_bok_minutes_day,
            "is_boj_hawkish": is_boj_hawkish,
            "is_quad_witching": is_quad_witching,
            "is_super_friday": is_super_friday,
            "is_23h_regime": is_23h_regime,
            "is_extended_hours_era": is_extended_hours_era,
            "is_yearend_tax_div_window": is_yearend_tax_div_window,
            "ppi_surprise": ppi_surprise,
            "import_price_surprise": import_price_surprise,
            "canada_cpi_surprise": canada_cpi_surprise,
            "cpi_yoy_pct": cpi_yoy_pct,
            "retail_sales_surprise": retail_sales_surprise,
            "industrial_prod_surprise": industrial_prod_surprise,
            "housing_starts_surprise": housing_starts_surprise,
            "kr_unemployment_surprise": kr_unemployment_surprise,
            "us10y_chg_bp": us10y_chg_bp,
            "ai_credit_spread_bp": ai_credit_spread_bp,
            "usdjpy_ret": usdjpy_ret,
            "usdkrw_ret": usdkrw_ret,
            "orcl_capex_surprise": orcl_capex_surprise,
            "mu_hbm_guidance_surprise": mu_hbm_guidance_surprise,
            "us_daytime_semi_ret": us_daytime_semi_ret,
            "nasdaq_ret": nasdaq_ret,
            "sp500_ret": sp500_ret,
            "kospi_ret": kospi_ret,
            "kospi_close": kospi_close,
            "kosdaq_ret": kosdaq_ret,
            "div_finance_ret": div_finance_ret,
            "kr_semi_large_ret": kr_semi_large_ret,
            "ai_neocloud_theme_ret": ai_neocloud_theme_ret,
            "credit_overheat_smallcap_ret": credit_overheat_smallcap_ret,
            "lev2x_etf_ret": lev2x_etf_ret,
            "intraday_range_pct": intraday_range_pct,
            "closing_distortion_pct": closing_distortion_pct,
            "foreign_net_flow_krw_tn": foreign_net_flow_krw_tn,
        }
    )

    if external_csv and Path(external_csv).exists():
        ext = pd.read_csv(external_csv, parse_dates=["date"]).set_index("date")
        df = df.set_index("date")
        common_cols = [c for c in ext.columns if c in df.columns]
        df.update(ext[common_cols])
        df = df.reset_index()

    return df
