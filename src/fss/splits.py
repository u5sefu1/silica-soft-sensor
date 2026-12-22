"""Хронологические разбиения без утечки.

Три выборки идут строго друг за другом по времени:
    train  -> обучение и подбор гиперпараметров (внутри - скользящая кросс-валидация);
    calib  -> калибровка интервалов (конформное прогнозирование);
    test   -> одноразовая итоговая оценка.
Случайного перемешивания нет нигде: ряд автокоррелирован (r = 0.78 при лаге 1 ч),
и случайное разбиение отдало бы модели соседние часы тестовых точек.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Split:
    train: np.ndarray  # булевы маски над полной часовой сеткой
    calib: np.ndarray
    test: np.ndarray
    bounds: dict

    def describe(self, index: pd.DatetimeIndex) -> pd.DataFrame:
        rows = []
        for name in ("train", "calib", "test"):
            m = getattr(self, name)
            rows.append({"выборка": name, "часов": int(m.sum()),
                         "с": index[m].min(), "по": index[m].max()})
        return pd.DataFrame(rows)


def chrono_split(index: pd.DatetimeIndex, valid: np.ndarray,
                 fracs=(0.50, 0.15, 0.35), snap="D") -> Split:
    """Делит валидные часы по времени в заданных долях; границы - на начало суток."""
    vi = index[valid]
    n = len(vi)
    cut1 = vi[int(n * fracs[0])].floor(snap)
    cut2 = vi[int(n * (fracs[0] + fracs[1]))].floor(snap)
    train = valid & (index < cut1)
    calib = valid & (index >= cut1) & (index < cut2)
    test = valid & (index >= cut2)
    return Split(train, calib, test, {"cut_train_calib": cut1, "cut_calib_test": cut2})


def rolling_origin(index: pd.DatetimeIndex, mask: np.ndarray, n_folds: int = 4,
                   val_frac: float = 0.12, purge: int = 32):
    """Скользящая (расширяющаяся) кросс-валидация по времени внутри обучающей выборки.

    Фолд k: обучение на всём, что раньше границы, валидация - следующий блок.
    purge - зазор в часах между обучением и валидацией, чтобы окна признаков
    последних обучающих строк не перекрывались с валидационными.
    """
    pos = np.flatnonzero(mask)
    n = len(pos)
    v = int(n * val_frac)
    folds = []
    for k in range(n_folds):
        end = n - (n_folds - 1 - k) * v
        start = end - v
        tr = pos[: max(start - purge, 0)]
        va = pos[start:end]
        folds.append((tr, va))
    return folds
