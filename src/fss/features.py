"""Построение признаков с явной моделью информации, доступной в момент прогноза.

Сценарий эксплуатации (его предполагают все эксперименты):

    Час t закончился. Датчики процесса за все часы <= t известны.
    Лабораторный результат по пробе часа s приходит в систему в час s + L
    (L - задержка лаборатории: отбор, доставка, анализ, ввод результата).
    Значит, при прогнозе часа t известны лабораторные значения до часа t - L.

Датасет не говорит, какова реальная задержка, поэтому L - параметр, по умолчанию 2 ч,
а чувствительность к нему исследуется отдельно (experiments: sweep по L).

Признаки строятся только из прошлого: сдвиги (shift) и скользящие окна, заканчивающиеся в t.
Центрированных окон нет, "будущего" нет, лаборатория сдвинута на L.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import LAB_FEED, LEAK_COLS, PROCESS, TARGET

MAX_HISTORY = 32  # часов непрерывной истории, нужных любому набору признаков при L <= 8


@dataclass(frozen=True)
class FeatureConfig:
    lab_delay: int = 2          # L, часы
    use_ar: bool = True         # авторегрессия по лабораторной цели (y_{t-L}, ...)
    use_feed_lab: bool = True   # лаборатория по питанию (si_feed, fe_feed), тоже с задержкой L
    proc_lags: tuple[int, ...] = (1, 2, 3)
    roll_windows: tuple[int, ...] = (6, 12, 24)

    def tag(self) -> str:
        return f"L{self.lab_delay}_ar{int(self.use_ar)}_feed{int(self.use_feed_lab)}"


def valid_rows(h: pd.DataFrame) -> pd.Series:
    """Часы, для которых есть цель и MAX_HISTORY непрерывных часов истории.

    Одно и то же множество строк для всех моделей и всех L <= 8:
    модели сравниваются на одинаковых примерах.
    """
    # нужны и цель, и показания датчиков (после realign цель может "заехать" в пропуск)
    present = (h[TARGET].notna() & h["n_rows"].notna()).astype(int)
    window = present.rolling(MAX_HISTORY + 1, min_periods=MAX_HISTORY + 1).sum()
    return window == MAX_HISTORY + 1


def build_features(h: pd.DataFrame, cfg: FeatureConfig = FeatureConfig()) -> pd.DataFrame:
    L = cfg.lab_delay
    cols: dict[str, pd.Series] = {}

    # 1. Срез текущего часа: mean/std/last по каждому датчику
    for v in PROCESS:
        for stat in ("mean", "std", "last"):
            cols[f"{v}_{stat}"] = h[f"{v}_{stat}"]

    # 2. Предыстория: часовые средние с лагом и скользящие средние
    for v in PROCESS:
        m = h[f"{v}_mean"]
        for k in cfg.proc_lags:
            cols[f"{v}_mean_lag{k}"] = m.shift(k)
        for w in cfg.roll_windows:
            cols[f"{v}_mean_r{w}"] = m.rolling(w, min_periods=w).mean()

    # 3. Лаборатория по питанию: известна с задержкой L
    if cfg.use_feed_lab:
        for v in LAB_FEED:
            cols[f"{v}_lab"] = h[v].shift(L)
        # возраст анализа: часов с последнего изменения значения (в датасете анализ
        # питания "зависает" на сутки и недели, см. записку 2.3)
        cols["feed_age"] = _hours_since_change(h["si_feed"]).shift(L)

    # 4. Авторегрессия по лабораторной цели: только значения не позже t - L
    if cfg.use_ar:
        y = h[TARGET]
        for k in range(4):
            cols[f"y_lag{L + k}"] = y.shift(L + k)
        cols["y_rm6"] = y.shift(L).rolling(6, min_periods=6).mean()
        cols["y_rm24"] = y.shift(L).rolling(24, min_periods=24).mean()

    X = pd.DataFrame(cols)
    assert not set(LEAK_COLS) & {c.split("_lag")[0] for c in X.columns}, "утечка: fe_conc в признаках"
    return X


def _hours_since_change(s: pd.Series) -> pd.Series:
    """Сколько часов значение ряда не менялось (причинно: смотрит только назад)."""
    changed = s.diff().ne(0) & s.notna()
    stamp = pd.Series(np.where(changed, np.arange(len(s)), np.nan), index=s.index).ffill()
    age = pd.Series(np.arange(len(s)), index=s.index) - stamp
    return age.where(s.notna())


def build_target(h: pd.DataFrame) -> pd.Series:
    return h[TARGET]


def feature_group(name: str) -> str:
    """Технологическая группа признака (для агрегирования SHAP)."""
    if name.startswith(("y_lag", "y_rm")):
        return "Лаб. анализ концентрата (AR)"
    if name.endswith("_lab") or name == "feed_age":
        return "Лаб. анализ питания"
    base = name.split("_")[0]
    if base in ("starch", "amina"):
        return "Реагенты"
    if base in ("pulp", "ph", "density"):
        return "Пульпа"
    if base.startswith("air"):
        return "Расход воздуха"
    if base.startswith("level"):
        return "Уровни в колоннах"
    return "Прочее"


def feature_variable(name: str) -> str:
    """Имя исходного датчика, из которого получен признак."""
    if name.startswith("y_"):
        return "si_conc (лаб.)"
    if name.endswith("_lab"):
        return name.replace("_lab", "") + " (лаб.)"
    if name == "feed_age":
        return "возраст анализа питания"
    if name.startswith("pulp_flow"):
        return "pulp_flow"
    return name.split("_")[0]


# ---------- последовательности для нейросетей ----------

def build_sequences(
    h: pd.DataFrame, cfg: FeatureConfig, window: int = 24
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Тензор [N, window, C]: окно из `window` последних часов, заканчивающееся в t.

    Каналы: mean и std по каждому из 19 датчиков; при use_ar - y_{τ-L};
    при use_feed_lab - si_feed, fe_feed со сдвигом L. Информация та же, что у GBM
    (кроме лагов/скользящих, которые сеть выводит из окна сама).
    """
    L = cfg.lab_delay
    chan = {f"{v}_mean": h[f"{v}_mean"] for v in PROCESS}
    chan |= {f"{v}_std": h[f"{v}_std"] for v in PROCESS}
    if cfg.use_ar:
        chan["y_ar"] = h[TARGET].shift(L)
    if cfg.use_feed_lab:
        for v in LAB_FEED:
            chan[f"{v}_lab"] = h[v].shift(L)
    C = pd.DataFrame(chan)
    A = C.to_numpy(dtype=np.float32)
    N = len(A)
    idx = np.arange(N)[:, None] - np.arange(window - 1, -1, -1)[None, :]  # [N, window]
    ok_idx = idx >= 0
    seq = np.full((N, window, A.shape[1]), np.nan, dtype=np.float32)
    seq[ok_idx] = A[idx[ok_idx]]
    return seq, h.index, list(C.columns)
