"""Метрики точности и интервалов, доверительные интервалы для рядов с автокорреляцией."""
from __future__ import annotations

import numpy as np


def mae(y, p):  return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))
def rmse(y, p): return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def r2(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def point_report(y, p) -> dict:
    return {"MAE": mae(y, p), "RMSE": rmse(y, p), "R2": r2(y, p)}


def coverage(y, lo, hi) -> float:
    y = np.asarray(y)
    return float(np.mean((y >= lo) & (y <= hi)))


def mean_width(lo, hi) -> float:
    return float(np.mean(np.asarray(hi) - np.asarray(lo)))


def interval_score(y, lo, hi, alpha: float) -> float:
    """Winkler-score: ширина + штраф 2/alpha за выход за границы. Меньше - лучше."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    pen = (2 / alpha) * ((lo - y) * (y < lo) + (y - hi) * (y > hi))
    return float(np.mean(hi - lo + pen))


def rolling_coverage(y, lo, hi, window: int = 168) -> np.ndarray:
    """Покрытие в скользящем окне (168 ч = неделя): показывает, где интервалы "проваливаются"."""
    hit = ((np.asarray(y) >= lo) & (np.asarray(y) <= hi)).astype(float)
    c = np.convolve(hit, np.ones(window) / window, mode="valid")
    return c


def block_bootstrap(stat_fn, n: int, block: int = 24, n_boot: int = 1000, seed: int = 0):
    """Скользящий блочный бутстреп индексов: сохраняет автокорреляцию внутри блока.

    stat_fn(idx) -> число. Возвращает массив значений статистики по бутстреп-выборкам.
    Блок 24 ч выбран по автокорреляции цели: при лаге 24 ч она уже ~0.2.
    """
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    out = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        out[b] = stat_fn(idx)
    return out


def paired_diff_ci(y, p_a, p_b, metric=mae, block: int = 24, n_boot: int = 1000, seed: int = 0):
    """Разность метрик A - B с 95% ДИ блочным бутстрепом. Отрицательная -> A лучше."""
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    d = block_bootstrap(lambda i: metric(y[i], p_a[i]) - metric(y[i], p_b[i]),
                        len(y), block, n_boot, seed)
    point = metric(y, p_a) - metric(y, p_b)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return point, float(lo), float(hi)
