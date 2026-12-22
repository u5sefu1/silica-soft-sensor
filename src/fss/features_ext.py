"""Дополнительные признаки «с позиции технолога»: скорость изменения, стабильность, режим.

Как и в features.py, всё считается только по прошлому (окна заканчиваются в час t).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PROCESS


def rate_features(h: pd.DataFrame, short: int = 3, long: int = 24) -> pd.DataFrame:
    """Скорость изменения: разность с часом t-short и отклонение от среднего за последние long часов."""
    cols = {}
    for v in PROCESS:
        m = h[f"{v}_mean"]
        cols[f"{v}_slope{short}"] = (m - m.shift(short)) / short
        cols[f"{v}_dev{long}"] = m - m.rolling(long, min_periods=long).mean()
    return pd.DataFrame(cols)


def stability_features(h: pd.DataFrame, windows=(6, 24)) -> pd.DataFrame:
    """Стабильность: стандартное отклонение часовых средних за последние w часов."""
    cols = {}
    for v in PROCESS:
        m = h[f"{v}_mean"]
        for w in windows:
            cols[f"{v}_sd{w}"] = m.rolling(w, min_periods=w).std()
    return pd.DataFrame(cols)


def lagged_best(h: pd.DataFrame, best_lag: dict[str, int]) -> pd.DataFrame:
    """Значение датчика на его собственном «лучшем» лаге (лаг >= 0, то есть из прошлого)."""
    return pd.DataFrame({f"{v}_best{k}": h[f"{v}_mean"].shift(k) for v, k in best_lag.items() if k > 0})


def regime_inputs(h: pd.DataFrame, window: int = 24) -> pd.DataFrame:
    """Вход для выделения режимов: скользящие средние за сутки по всем датчикам."""
    return pd.DataFrame({v: h[f"{v}_mean"].rolling(window, min_periods=window).mean() for v in PROCESS})
