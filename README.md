# macro-ai-boj-superweek-quant-2026-12-13-12-19

2010–2026년(17년, 4,420 영업일) 장기 패널 데이터 및 2,000경로 몬테카를로 시뮬레이션을 통해 **2026년 12월 3주차(12/13–12/19) 주간 증시 전망** 원문의 **16개 핵심 명제**(C01–C16)를 Python과 R로 교차 검증하는 저장소입니다.

## 주요 검증 범위
- **출발선 · 거시 충격**: 12/11 검은 금요일(미 CPI 3.7%·엔스케일 60조 중단) 하방 베타, 코스피 5,000선 방어 및 엔비디아 신용보증 불확실성 파급
- **물가·실물 캘린더**: 미 PPI·수출입물가·캐나다 CPI 금리 전이 및 소매판매·산업생산·주택착공·한국 고용동향 골디락스 구간 검증
- **AI·반도체 실적**: 오라클(ORCL) CAPEX 수주 및 마이크론(MU, 282억 달러 자사주 매입) FY27 1Q HBM 가이던스 탄력성
- **중앙은행·파생·수급**: 한은 금통위 의사록·ECB(2.65%)·BOE(4.00%)·BOJ(1.50%, 연내 3회 인상), 미국 네 마녀의 날, 미 23시간 거래 동조화 및 연말 배당·양도세 수급
- **실전 전략·3대 원칙**: 배당·금융(45%) + 확인 후 반도체(35%) + 현금(20%) 버퍼 전략의 장기 샤프지수·MDD 우위 및 2,000경로 몬테카를로 Python-R 교차검증

## 실행 방법

```bash
pip install -r requirements.txt
python -m src.pipeline_workflow --output-dir outputs
Rscript r_analytics/superweek_cross_validation.R outputs/mc_superweek_stress_paths.csv outputs/superweek_r_summary.txt
python -m src.pipeline_workflow --output-dir outputs --r-summary outputs/superweek_r_summary.txt
pytest -v
