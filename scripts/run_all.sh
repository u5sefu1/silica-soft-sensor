#!/usr/bin/env bash
# Полный воспроизводимый прогон: данные -> эксперименты -> рисунки -> отчёт.
# На 4 ядрах CPU занимает около 1.5 часов (основное время - PatchTST и нейросетевые эксперименты 12 и 17).
set -euo pipefail
cd "$(dirname "$0")/.."
export FSS_THREADS=${FSS_THREADS:-2} FSS_LGB_THREADS=${FSS_LGB_THREADS:-1}

python scripts/00_download_data.py
python -m pytest -q
python scripts/01_eda.py
python scripts/02_alignment.py
python scripts/03_leakage_ladder.py
python scripts/04_baselines.py
python scripts/05_neural.py LSTM,TCN &
python scripts/05_neural.py PatchTST &
wait
python scripts/06_conformal.py
python scripts/07_drift.py
python scripts/08_simulation.py
python scripts/09_shap.py
python scripts/10_summary.py
# расширения: технологические знания, дефицит меток, область применимости, практические метрики, отказы, интерпретация по состояниям, адаптация сети
python scripts/11_process_knowledge.py
python scripts/12_label_efficiency.py
python scripts/13_applicability.py
python scripts/14_decision_metrics.py
python scripts/15_faults_and_stress.py
python scripts/16_shap_states.py
python scripts/17_nn_adaptation.py
