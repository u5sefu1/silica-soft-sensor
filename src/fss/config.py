"""Параметры, общие для всех экспериментов."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

LAB_DELAY = 2          # L, часы: основная задержка лаборатории (остальные значения - в sweep)
ALIGN_DELTA = 4        # сдвиг меток цели, часы; подтверждается scripts/02_alignment.py
ALPHA = 0.10           # уровень значимости интервалов: номинальное покрытие 90 %
SEED = 20170310
SPLIT_FRACS = (0.50, 0.15, 0.35)
