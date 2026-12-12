# hyean-dec2026-w3-superweek-quant-2010-2026

2010~2026년(17년, 4,420 영업일) 장기 패널 데이터 및 2,000경로 몬테카를로 시뮬레이션을 통해 **2026년 12월 3주차(12/13~12/19) 주간 증시 전망** 원문의 **16개 핵심 명제(C01~C16)**를 Python과 R로 교차 검증하는 저장소입니다.

## 실행 방법

```bash
pip install -r requirements.txt
python -m src.pipeline_workflow --output-dir outputs
Rscript r_analytics/superweek_cross_validation.R outputs/mc_superweek_stress_paths.csv outputs/superweek_r_summary.txt
python -m src.pipeline_workflow --output-dir outputs --r-summary outputs/superweek_r_summary.txt
pytest -v
