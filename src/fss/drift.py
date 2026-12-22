"""Обнаружение дрейфа: входные данные, качество прогноза.

Три уровня сигнала, от самого раннего к самому надёжному:
  1. дрейф входов (PSI по каждому датчику; классификатор «эталон или сейчас»):
     не требует лабораторных меток, срабатывает первым, но не всякий дрейф входов
     ухудшает прогноз;
  2. дрейф ошибки (Page-Hinkley по остаткам): нужен лабораторный результат, приходит
     с задержкой L, зато реагирует именно на потерю точности;
  3. дрейф покрытия интервалов (доля промахов в скользящем окне) - см. conformal.py.

Пороги не берутся «из учебника»: статистики сравниваются с эмпирической нулевой
картиной - распределением тех же статистик на недельных окнах внутри обучающего периода.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index. Границы - квантили эталона; <0.1 стабильно, >0.25 заметный сдвиг."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_table(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.Series:
    return pd.Series({c: psi(ref[c].to_numpy(), cur[c].to_numpy()) for c in ref.columns})


def domain_auc(ref: pd.DataFrame, cur: pd.DataFrame, n_blocks: int = 3, seed: int = 0) -> float:
    """AUC классификатора «эталон / текущее окно» на отложенных блоках (0.5 - различий нет).

    Блоки идут подряд по времени (не перемешиваются), иначе соседние часы
    окна попали бы и в обучение, и в проверку.
    """
    n_ref = min(len(ref), 6 * len(cur))
    ref = ref.iloc[np.linspace(0, len(ref) - 1, n_ref).astype(int)]    # равномерная подвыборка эталона
    X = pd.concat([ref, cur]).to_numpy()
    y = np.r_[np.zeros(len(ref)), np.ones(len(cur))]
    fold = np.r_[np.arange(len(ref)) * n_blocks // len(ref), np.arange(len(cur)) * n_blocks // len(cur)]
    oof = np.full(len(y), np.nan)
    for f in range(n_blocks):
        tr, te = fold != f, fold == f
        m = lgb.LGBMClassifier(n_estimators=60, num_leaves=4, learning_rate=0.1, min_child_samples=10,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                               n_jobs=1, random_state=seed, class_weight="balanced")
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, oof))


class PageHinkley:
    """Page-Hinkley: сигнал о росте среднего стандартизованной ошибки.

    x_t = (|r_t| - mu0) / sigma0, где mu0, sigma0 - по эталонному периоду.
    m_t = sum(x_s - delta); тревога, если m_t - min(m) > lam. После тревоги - сброс.
    delta - допустимый «шум» (в сигмах), lam - порог (в сигмах x числе наблюдений).
    """

    def __init__(self, delta: float = 0.25, lam: float = 40.0):
        self.delta, self.lam = delta, lam
        self.reset()

    def reset(self):
        self.m, self.m_min = 0.0, 0.0

    def update(self, x: float) -> bool:
        self.m += x - self.delta
        self.m_min = min(self.m_min, self.m)
        if self.m - self.m_min > self.lam:
            self.reset()
            return True
        return False


def standardized_error(abs_res: np.ndarray, ref_abs_res: np.ndarray) -> np.ndarray:
    mu, sd = np.mean(ref_abs_res), np.std(ref_abs_res)
    return (abs_res - mu) / sd


def weekly_null(X: pd.DataFrame, stat_fn, win: int = 168, n: int = 30, guard: int = 168, seed: int = 0) -> np.ndarray:
    """Нулевое распределение статистики: недельное окно внутри X против «остального» X.

    Окно и соседние guard часов с обеих сторон из эталона исключаются.
    """
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(X) - win, size=n)
    out = []
    for s in starts:
        cur = X.iloc[s:s + win]
        ref = pd.concat([X.iloc[: max(s - guard, 0)], X.iloc[s + win + guard:]])
        if len(ref) < 300:
            continue
        out.append(stat_fn(ref, cur))
    return np.array(out)
