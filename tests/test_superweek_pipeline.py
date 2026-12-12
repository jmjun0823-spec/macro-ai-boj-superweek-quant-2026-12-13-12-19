from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.pipeline_workflow import parse_r_summary, run_pipeline


def test_end_to_end_16_claims_pipeline(tmp_path: Path) -> None:
    res = run_pipeline(output_dir=tmp_path)

    claims = pd.read_csv(res["claims_path"])
    failed = claims.loc[~claims["verified"], ["claim_id", "key_metric"]].to_dict("records")
    assert res["claims_count"] == 16
    assert res["all_verified"] is True, f"Failed claims: {failed}"

    assert res["panel_path"].exists()
    assert res["claims_path"].exists()
    assert res["mc_path"].exists()
    assert res["md_path"].exists()
    assert len(res["charts"]) == 4
    for ch in res["charts"]:
        assert ch.exists() and ch.stat().st_size > 10_000

    panel = pd.read_csv(res["panel_path"])
    last_row = panel.iloc[-1]
    assert last_row["date"] == "2026-12-11"
    assert round(last_row["kospi_close"], 2) == 5064.32
    assert round(last_row["kospi_ret"] * 100.0, 2) == -5.24
    assert round(last_row["kosdaq_ret"] * 100.0, 2) == -3.82
    assert round(last_row["nasdaq_ret"] * 100.0, 2) == -3.03
    assert round(last_row["sp500_ret"] * 100.0, 2) == -2.81
    assert round(last_row["cpi_yoy_pct"], 2) == 3.70

    md_text = res["md_path"].read_text(encoding="utf-8")
    assert "ALL_CLAIMS_VERIFIED = True" in md_text


def test_r_summary_parsing_and_live_parity(tmp_path: Path) -> None:
    sample_r = tmp_path / "superweek_r_summary.txt"
    sample_r.write_text(
        "=== R Cross-Validation: Dec 2026 W3 Superweek (CPI/Nscale/BOJ/Quadruple Witching) ===\n"
        "Paths: 2000 | Mean Roadmap Outperformance: +18.4521%p | t-stat: 132.4510 | p-value: 0.000e+00\n\n"
        "Multiple R-squared:  0.6214,\tAdjusted R-squared:  0.6206 \n"
        "F-statistic: 818.9 on 4 and 1995 DF,  p-value: < 2.2e-16\n",
        encoding="utf-8",
    )
    parsed = parse_r_summary(sample_r)
    assert parsed["paths"] == 2000
    assert abs(parsed["mean_outperf_pctp"] - 18.4521) < 1e-4

    live_r_path = Path("outputs/superweek_r_summary.txt")
    live_mc_path = Path("outputs/mc_superweek_stress_paths.csv")
    if live_r_path.exists() and live_mc_path.exists():
        live_r = parse_r_summary(live_r_path)
        live_mc = pd.read_csv(live_mc_path)
        py_mean = float(live_mc["roadmap_outperf_pctp"].mean())
        assert live_r["paths"] == len(live_mc) == 2000
        assert abs(py_mean - live_r["mean_outperf_pctp"]) < 1e-3
