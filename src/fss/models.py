"""Табличные модели: градиентный бустинг, Ridge, наивные базовые линии + подбор по CV."""
from __future__ import annotations

import os
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import mae
from .splits import rolling_origin

# Таблицы маленькие (~2000 строк): один поток быстрее и не конфликтует с параллельными заданиями
GBM_BASE = dict(learning_rate=0.03, subsample=0.8, subsample_freq=1, verbose=-1,
                n_jobs=int(os.environ.get("FSS_LGB_THREADS", "1")))


def gbm_candidates(n: int, seed: int) -> list[dict]:
    """Случайный поиск по небольшому пространству; первый кандидат - разумное умолчание."""
    rng = np.random.default_rng(seed)
    out = [dict(n_estimators=300, num_leaves=15, min_child_samples=30, colsample_bytree=0.5, reg_lambda=5.0)]
    for _ in range(n - 1):
        out.append(dict(
            n_estimators=int(rng.choice([100, 200, 300, 500])),
            num_leaves=int(rng.choice([4, 8, 15, 31])),
            min_child_samples=int(rng.choice([20, 50, 100])),
            colsample_bytree=float(rng.choice([0.3, 0.5, 0.8])),
            reg_lambda=float(rng.choice([1.0, 10.0, 50.0])),
        ))
    return out


def make_gbm(params: dict, seed: int = 0) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**GBM_BASE, **params, random_state=seed)


def tune_gbm(X: pd.DataFrame, y: np.ndarray, index, train_mask: np.ndarray,
             n_iter: int = 14, seed: int = 0):
    """Выбор параметров по MAE на скользящей CV внутри train. Возвращает (best, таблица)."""
    folds = rolling_origin(index, train_mask)
    rows = []
    for i, params in enumerate(gbm_candidates(n_iter, seed)):
        errs = [mae(y[va], make_gbm(params, seed).fit(X.iloc[tr], y[tr]).predict(X.iloc[va]))
                for tr, va in folds]
        rows.append({**params, "cv_mae": np.mean(errs), "cv_mae_sd": np.std(errs)})
    tab = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
    best = {k: tab.loc[0, k] for k in ("n_estimators", "num_leaves", "min_child_samples",
                                       "colsample_bytree", "reg_lambda")}
    best["n_estimators"] = int(best["n_estimators"]); best["num_leaves"] = int(best["num_leaves"])
    best["min_child_samples"] = int(best["min_child_samples"])
    return best, tab


class GBMEnsemble:
    """Усреднение GBM по нескольким зёрнам: убирает случайность subsample/colsample."""

    def __init__(self, params: dict, n_seeds: int = 5):
        self.params, self.n_seeds = params, n_seeds
        self.models: list[lgb.LGBMRegressor] = []

    def fit(self, X, y):
        self.models = [make_gbm(self.params, s).fit(X, y) for s in range(self.n_seeds)]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], axis=0)


class RidgeCV_TS:
    """Ridge со стандартизацией; alpha выбирается на скользящей CV по времени."""

    def __init__(self, alphas=(1, 10, 100, 1e3, 1e4, 1e5)):
        self.alphas = alphas

    def tune(self, X, y, index, train_mask):
        Xv = np.nan_to_num(X.to_numpy())
        folds = rolling_origin(index, train_mask)
        sc = {}
        for a in self.alphas:
            sc[a] = np.mean([mae(y[va], make_pipeline(StandardScaler(), Ridge(alpha=a))
                                 .fit(Xv[tr], y[tr]).predict(Xv[va])) for tr, va in folds])
        self.alpha = min(sc, key=sc.get)
        self.cv = sc
        return self

    def fit(self, X, y):
        self.pipe = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(np.nan_to_num(X.to_numpy()), y)
        return self

    def predict(self, X):
        return self.pipe.predict(np.nan_to_num(X.to_numpy()))


def persistence(h_target: pd.Series, L: int) -> np.ndarray:
    """Наивный прогноз: «последнее известное лабораторное значение» y_{t-L}."""
    return h_target.shift(L).to_numpy()
