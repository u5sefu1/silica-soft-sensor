"""Загрузка сырых данных и почасовая агрегация.

Что внутри сырого файла (подробнее в записке, раздел 2):
  * 737 453 строки с шагом 20 с, но метка времени одна на час: 4097 часов по 180 строк;
  * лабораторные показатели питания обновляются раз в 6-9 часов, концентрата - раз в час;
  * между 2017-03-16 05:00 и 2017-03-29 12:00 данных нет (13 суток).
Поэтому естественная единица анализа - час.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "MiningProcess_Flotation_Plant_Database.csv"
PROCESSED = ROOT / "data" / "processed" / "hourly.parquet"

RENAME = {
    "% Iron Feed": "fe_feed",
    "% Silica Feed": "si_feed",
    "Starch Flow": "starch",
    "Amina Flow": "amina",
    "Ore Pulp Flow": "pulp_flow",
    "Ore Pulp pH": "ph",
    "Ore Pulp Density": "density",
    "% Iron Concentrate": "fe_conc",
    "% Silica Concentrate": "si_conc",
}
for i in range(1, 8):
    RENAME[f"Flotation Column {i:02d} Air Flow"] = f"air{i}"
    RENAME[f"Flotation Column {i:02d} Level"] = f"level{i}"

TARGET = "si_conc"
# Лабораторный выход, измеряемый одновременно с целью. В реальном времени его нет,
# поэтому он никогда не попадает в признаки (проверяется в tests/test_no_leakage.py).
LEAK_COLS = ["fe_conc"]
# Лабораторные анализы питания: приходят с задержкой, обрабатываются как лаборатория.
LAB_FEED = ["fe_feed", "si_feed"]
# Датчики технологического процесса, доступные онлайн.
PROCESS = (
    ["starch", "amina", "pulp_flow", "ph", "density"]
    + [f"air{i}" for i in range(1, 8)]
    + [f"level{i}" for i in range(1, 8)]
)

GROUPS = {
    "Реагенты": ["starch", "amina"],
    "Пульпа": ["pulp_flow", "ph", "density"],
    "Расход воздуха": [f"air{i}" for i in range(1, 8)],
    "Уровни в колоннах": [f"level{i}" for i in range(1, 8)],
}


def load_raw(path: Path = RAW) -> pd.DataFrame:
    """Читает исходный CSV (десятичная запятая) и переименовывает столбцы."""
    df = pd.read_csv(path, decimal=",", parse_dates=["date"])
    return df.rename(columns=RENAME).rename(columns={"date": "hour"})


def to_hourly(raw: pd.DataFrame) -> pd.DataFrame:
    """180 строк за час -> одна строка: mean/std/last по датчикам, цель и лаборатория.

    Цель берём как среднее за час: в 310 часах она внутри часа линейно
    интерполирована между соседними анализами (артефакт подготовки датасета),
    в остальных константна.
    """
    g = raw.groupby("hour", sort=True)
    parts = [
        g[PROCESS].mean().add_suffix("_mean"),
        g[PROCESS].std().add_suffix("_std"),
        g[PROCESS].last().add_suffix("_last"),
        g[LAB_FEED].first(),
        g[[TARGET] + LEAK_COLS].mean(),
        g.size().rename("n_rows").to_frame(),
    ]
    h = pd.concat(parts, axis=1)
    # полная часовая сетка: пропуск в 13 суток становится явными NaN-строками,
    # поэтому сдвиги (лаги) не могут "перепрыгнуть" через разрыв
    full = pd.date_range(h.index.min(), h.index.max(), freq="h", name="hour")
    return h.reindex(full)


def load_hourly(rebuild: bool = False) -> pd.DataFrame:
    if PROCESSED.exists() and not rebuild:
        return pd.read_parquet(PROCESSED)
    h = to_hourly(load_raw())
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    h.to_parquet(PROCESSED)
    return h


def realign(h: pd.DataFrame, delta: int) -> pd.DataFrame:
    """Переставляет метки лабораторных показателей концентрата на delta часов вперёд.

    Оказалось, что часовая метка пробы концентрата опережает реальное время пробы:
    цель часа t лучше всего объясняется датчиками часов t+2...t+5 (см. записку, 3.2).
    Физически концентрат не может зависеть от будущего, поэтому метку цели переносим:
    новое значение в момент tau равно исходному значению с меткой tau - delta.
    delta подбирается только по обучающей выборке (scripts/02_alignment.py).
    """
    out = h.copy()
    for c in [TARGET] + LEAK_COLS:
        out[c] = h[c].shift(delta)
    return out
