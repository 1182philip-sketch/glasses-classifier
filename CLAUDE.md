
## 14. 데이터 폴더 정리 (2026-11-22)
- 모든 데이터를 프로젝트 폴더의 `data/` 로 모음. 기존 `raw/`, `04_팀플/data`, `04_팀플/data_bal`, `05.데이터 수정후/data` 는 없음
  - `data/raw/celeba-dataset` (CelebA 원본, `/Users/tim/datasets/celeba-dataset` 에서 옮김 — 원래 위치는 빈 폴더만 남음), `data/raw/glasses-or-no-glasses` (Kaggle 원본)
  - `data/before` (라벨 수정 전) · `data/before_bal` (실험 5 균형 데이터, val·test 는 `../before/` 상대 바로가기) · `data/after` (라벨 수정 후)
- 코드: 두 `00_공통함수` 에 `DATA_DIRS` + `data_path()` 추가 → 설정 이름 `'data'` 가 04 에서는 `../data/before`, 05 에서는 `../data/after` 로 연결 (`make_loaders`, `make_test_loader`, `run_experiment`). 01·02·06·00_라벨수정의 경로도 `../data/...` 로 수정. 실험 결과 재사용 키(exp_key)는 그대로
