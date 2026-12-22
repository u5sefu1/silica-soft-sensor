"""Конформные интервалы для временного ряда с задержкой обратной связи.

Все методы - вариации split conformal prediction (Vovk; Lei et al., 2018):
    интервал = центр +/- q * масштаб, где q - выборочный квантиль оценок
    несоответствия (nonconformity scores) на калибровочных данных.
Для ряда с автокорреляцией и дрейфом классическая гарантия покрытия (обменяемость
наблюдений) не выполняется, поэтому рядом реализованы адаптивные варианты:

    static    - квантиль по фиксированной калибровочной выборке;
    rolling   - квантиль по скользящему окну последних W часов;
    aci       - Adaptive Conformal Inference (Gibbs & Candes, 2021): уровень alpha_t
                подстраивается по фактическим промахам;
    normalized- оценка несоответствия делится на недавний масштаб ошибок (интервал "дышит");
    cqr       - Conformalized Quantile Regression (Romano et al., 2019).

Важная деталь: результат лаборатории по часу s известен только в час s + L, поэтому при
построении интервала на час t в калибровке участвуют оценки не позже t - L. Это относится
и к скользящему окну, и к обратной связи ACI.
"""
from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Квантиль уровня ceil((n+1)(1-alpha))/n; при малом n - +inf (интервал бесконечный)."""
    s = np.sort(scores[np.isfinite(scores)])
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return float(s[k - 1]) if 1 <= k <= n else np.inf


def _quantile_level(scores: np.ndarray, level: float) -> float:
    s = np.sort(scores[np.isfinite(scores)])
    if len(s) == 0:
        return np.inf
    if level >= 1:
        return float(s[-1]) * 2.0           # alpha_t <= 0: практическая замена бесконечности
    k = max(math.ceil((len(s) + 1) * level), 1)
    return float(s[min(k, len(s)) - 1])


def run_multiplicative(y, center, scale, n_cal, L, alpha, *, window=None, gamma=0.0, clip_lo=0.0, fixed=False):
    """Интервалы center +/- q*scale с оценкой |y-center|/scale; индексы 0..n_cal-1 - калибровка.

    fixed=True - классический split conformal: только калибровочные оценки, без обновлений.
    Для ACI промахи считаются последовательно (интервал на t зависит от промахов <= t-L,
    а они - от уже построенных интервалов), поэтому цикл идёт по часам по порядку.
    """
    n = len(y)
    score = np.abs(y - center) / scale
    q = np.full(n, np.nan)
    miss = np.zeros(n)
    a_t = np.full(n, alpha)
    for t in range(n_cal, n):
        hi = t - L
        lo = 0 if window is None else max(0, hi - window + 1)
        avail = score[:n_cal] if fixed else score[lo:hi + 1]
        a = alpha
        if gamma > 0:
            a = float(np.clip(alpha + gamma * np.sum(alpha - miss[n_cal:hi + 1]), 0.0, 0.5)) if hi >= n_cal else alpha
            q[t] = _quantile_level(avail, 1 - a)
        else:
            q[t] = conformal_quantile(avail, alpha)
        a_t[t] = a
        miss[t] = float(score[t] > q[t])
    lo_b = np.maximum(center - q * scale, clip_lo)
    hi_b = center + q * scale
    return lo_b[n_cal:], hi_b[n_cal:], a_t[n_cal:]


def run_cqr(y, q_lo, q_hi, n_cal, L, alpha, *, window=None, gamma=0.0, clip_lo=0.0, fixed=False):
    """CQR: оценка E = max(q_lo - y, y - q_hi), интервал [q_lo - Q, q_hi + Q]. Аддитивная поправка."""
    n = len(y)
    score = np.maximum(q_lo - y, y - q_hi)
    Q = np.full(n, np.nan)
    miss = np.zeros(n)
    a_t = np.full(n, alpha)
    for t in range(n_cal, n):
        hi = t - L
        lo = 0 if window is None else max(0, hi - window + 1)
        avail = score[:n_cal] if fixed else score[lo:hi + 1]
        a = alpha
        if gamma > 0:
            a = float(np.clip(alpha + gamma * np.sum(alpha - miss[n_cal:hi + 1]), 0.0, 0.5)) if hi >= n_cal else alpha
            Q[t] = _quantile_level(avail, 1 - a)
        else:
            Q[t] = conformal_quantile(avail, alpha)
        a_t[t] = a
        miss[t] = float(score[t] > Q[t])
    return np.maximum(q_lo - Q, clip_lo)[n_cal:], (q_hi + Q)[n_cal:], a_t[n_cal:]


def trailing_scale(resid_abs: np.ndarray, L: int, span: int = 24, floor: float = 0.15) -> np.ndarray:
    """Недавний масштаб ошибок: среднее |остатка| за последние span часов, известных к моменту t (<= t-L)."""
    n = len(resid_abs)
    out = np.full(n, np.nan)
    for t in range(n):
        hi = t - L
        if hi >= span - 1:
            out[t] = max(np.nanmean(resid_abs[hi - span + 1: hi + 1]), floor)
    return out
