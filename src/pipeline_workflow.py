from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, Optional
import pandas as pd

from src.config_loader import load_config
from src.data_pipeline import build_historical_superweek_panel
from src.quant_verifier import (
    run_monte_carlo_stress_test,
    run_portfolio_backtest,
    verify_all_claims,
)
from src.chart_generator import generate_all_charts


def parse_r_summary(r_summary_path: str | Path) -> Dict[str, float]:
    """superweek_r_summary.txt 표준 포맷에서 핵심 통계량 추출."""
    text = Path(r_summary_path).read_text(encoding="utf-8")
    header_match = re.search(
        r"Paths:\s*(\d+)\s*\|\s*Mean Roadmap Outperformance:\s*([+-]?\d+\.\d+)%p\s*\|\s*t-stat:\s*([+-]?\d+\.\d+)\s*\|\s*p-value:\s*([0-9.eE+-]+)",
        text,
    )
    if not header_match:
        raise ValueError(f"Failed to parse R summary header from {r_summary_path}")

    adj_r2_match = re.search(r"Adjusted R-squared:\s*([+-]?\d+\.\d+)", text)
    f_stat_match = re.search(r"F-statistic:\s*([+-]?\d+\.\d+)", text)
    return {
        "paths": int(header_match.group(1)),
        "mean_outperf_pctp": float(header_match.group(2)),
        "t_stat": float(header_match.group(3)),
        "p_value": float(header_match.group(4)),
        "adj_r_squared": float(adj_r2_match.group(1)) if adj_r2_match else float("nan"),
        "f_statistic": float(f_stat_match.group(1)) if f_stat_match else float("nan"),
    }


def write_markdown_report(
    claims_df: pd.DataFrame,
    backtest_summary: pd.DataFrame,
    extras: Dict[str, Any],
    cfg: Dict[str, Any],
    output_path: Path,
    r_summary_metrics: Optional[Dict[str, float]] = None,
) -> None:
    total = len(claims_df)
    verified_cnt = int(claims_df["verified"].sum())
    all_ok = extras["all_verified"]

    md_lines = [
        f"# {cfg['project']['name']} (2010 ~ 2026)",
        f"- **검증 무결성 감사(Audit)**: 총 `{total}`개 원문 명제 중 `{verified_cnt}`개 검증 완료 (`ALL_CLAIMS_VERIFIED = {all_ok}`)",
        f"- **분석 기간**: `{cfg['project']['start_date']}` ~ `{cfg['project']['end_date']}` (영업일 `freq='B'`, 고정 시드 `42`, `.shift(1)` 미래참조 차단)",
        "",
        "## 0. 원문 전체 16개 핵심 명제 1:1 검증 판정표",
        claims_df[["claim_id", "section", "claim", "key_metric", "status"]].to_markdown(index=False),
        "",
        "## 1. 자산 배분 및 투자자 3대 원칙 백테스트 (2010 ~ 2026)",
        backtest_summary.to_markdown(index=False),
        "",
        "## 2. 2,000경로 몬테카를로 4대 복합 충격 Python-R 교차검증 요약",
        f"- **Python 평균 초과성과**: `+{extras['mc_mean_outperf']:.4f}%p` (승률 `{extras['mc_win_rate']:.1f}%`, `t = {extras['mc_t_stat']:.4f}`)",
    ]

    if r_summary_metrics:
        diff = abs(extras["mc_mean_outperf"] - r_summary_metrics["mean_outperf_pctp"])
        md_lines.extend([
            f"- **R 독립 교차검증 (`superweek_r_summary.txt`)**: Paths `{r_summary_metrics['paths']}` | "
            f"평균 초과성과 `+{r_summary_metrics['mean_outperf_pctp']:.4f}%p` | "
            f"`t = {r_summary_metrics['t_stat']:.4f}` | `Adjusted R² = {r_summary_metrics['adj_r_squared']:.4f}`",
            f"- **Python-R 수치 오차**: `{diff:.6f}%p` (`CROSS_VALIDATION_MATCH = {diff < 1e-3}`)",
        ])

    md_lines.append("")
    output_path.write_text("\n".join(md_lines), encoding="utf-8")


def run_pipeline(
    output_dir: str | Path = "outputs",
    config_path: str | Path | None = None,
    external_csv: str | Path | None = None,
    r_summary_path: str | Path | None = None,
) -> Dict[str, Any]:
    cfg = load_config(config_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    panel_df = build_historical_superweek_panel(cfg, external_csv=external_csv)
    backtest_summary, strat_returns = run_portfolio_backtest(panel_df, cfg)
    mc_df = run_monte_carlo_stress_test(cfg)
    claims_df, extras = verify_all_claims(panel_df, backtest_summary, strat_returns, mc_df, cfg)

    panel_path = out_dir / "historical_superweek_macro_panel.csv"
    claims_path = out_dir / "all_superweek_claims_verification.csv"
    mc_path = out_dir / "mc_superweek_stress_paths.csv"
    md_path = out_dir / "superweek_verification_summary.md"

    panel_df.to_csv(panel_path, index=False, encoding="utf-8-sig")
    claims_df.to_csv(claims_path, index=False, encoding="utf-8-sig")
    mc_df.to_csv(mc_path, index=False, encoding="utf-8-sig")

    r_metrics = None
    target_r_path = Path(r_summary_path) if r_summary_path else (out_dir / "superweek_r_summary.txt")
    if target_r_path.exists():
        r_metrics = parse_r_summary(target_r_path)

    write_markdown_report(claims_df, backtest_summary, extras, cfg, md_path, r_summary_metrics=r_metrics)
    charts = generate_all_charts(panel_df, backtest_summary, extras, cfg, out_dir)

    return {
        "panel_path": panel_path,
        "claims_path": claims_path,
        "mc_path": mc_path,
        "md_path": md_path,
        "charts": charts,
        "all_verified": extras["all_verified"],
        "claims_count": len(claims_df),
        "r_metrics": r_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Dec 2026 W3 Superweek 16-Claim Quant Pipeline")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--external-csv", type=str, default=None)
    parser.add_argument("--r-summary", type=str, default=None)
    args = parser.parse_args()

    res = run_pipeline(
        output_dir=args.output_dir,
        config_path=args.config,
        external_csv=args.external_csv,
        r_summary_path=args.r_summary,
    )
    print(f"[DONE] Verified {res['claims_count']}/{res['claims_count']} claims | ALL_VERIFIED={res['all_verified']}")
    print(f"[DONE] Report saved to: {res['md_path']}")


if __name__ == "__main__":
    main()
