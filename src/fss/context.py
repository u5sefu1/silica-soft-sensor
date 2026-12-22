"""Общая подготовка для скриптов 11-17: данные, разбиение, признаки A/D, обученные ансамбли.

Гиперпараметры берутся из results/tuned_params.json (их подбирал scripts/04_baselines.py
по скользящей кросс-валидации внутри train), поэтому повторного подбора здесь нет.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ALIGN_DELTA, LAB_DELAY, RESULTS, SPLIT_FRACS
from .data import PROCESS, TARGET, load_hourly, realign
from .features import FeatureConfig, build_features, valid_rows
from .models import GBMEnsemble
from .splits import Split, chrono_split

CFG = {"A": FeatureConfig(lab_delay=LAB_DELAY, use_ar=False, use_feed_lab=False),
       "D": FeatureConfig(lab_delay=LAB_DELAY, use_ar=True, use_feed_lab=True)}


@dataclass
class Ctx:
    h: pd.DataFrame
    y: np.ndarray
    valid: np.ndarray
    sp: Split
    tuned: dict
    X: dict

    @property
    def L(self) -> int:
        return LAB_DELAY

    @property
    def sensors(self) -> pd.DataFrame:
        """Часовые средние 19 датчиков: «срез режима» для оценки области применимости."""
        return self.h[[f"{v}_mean" for v in PROCESS]]

    def pos(self, name: str) -> np.ndarray:
        return np.flatnonzero(getattr(self.sp, name))

    def fit(self, key: str, X: pd.DataFrame | None = None, n_seeds: int = 5, rows: np.ndarray | None = None):
        X = self.X[key] if X is None else X
        rows = self.pos("train") if rows is None else rows
        return GBMEnsemble(self.tuned[key]["gbm"], n_seeds=n_seeds).fit(X.iloc[rows], self.y[rows])


def load_context(delta: int = ALIGN_DELTA) -> Ctx:
    h = realign(load_hourly(), delta)
    valid = valid_rows(h).to_numpy()
    sp = chrono_split(h.index, valid, SPLIT_FRACS)
    tuned = json.loads((RESULTS / "tuned_params.json").read_text())
    return Ctx(h, h[TARGET].to_numpy(), valid, sp, tuned, {k: build_features(h, c) for k, c in CFG.items()})


def cqr_bands(ctx: Ctx, key: str, alpha: float, skip: int = 26, n_seeds: int = 3, preds: np.ndarray | None = None):
    """CQR + скользящая калибровка (336 ч) + ACI, как в scripts/06_conformal.py.

    Возвращает словарь с позициями тестовых часов и их интервалами; pos - индексы в часовой сетке.
    """
    import lightgbm as lgb

    from . import conformal as C
    from .models import GBM_BASE

    comb = np.r_[ctx.pos("calib"), ctx.pos("test")][skip:]
    n_cal = int(ctx.sp.calib.sum()) - skip
    X = ctx.X[key]
    q = {}
    for qa, nm in ((alpha / 2, "lo"), (1 - alpha / 2, "hi")):
        ms = [lgb.LGBMRegressor(**GBM_BASE, **ctx.tuned[key]["gbm"], objective="quantile", alpha=qa, random_state=s)
              .fit(X.iloc[ctx.pos("train")], ctx.y[ctx.pos("train")]) for s in range(n_seeds)]
        q[nm] = np.mean([m.predict(X.iloc[comb]) for m in ms], axis=0)
    q_lo, q_hi = np.minimum(q["lo"], q["hi"]), np.maximum(q["lo"], q["hi"])
    lo, hi, _ = C.run_cqr(ctx.y[comb], q_lo, q_hi, n_cal, ctx.L, alpha, window=336, gamma=0.005)
    return {"pos": comb[n_cal:], "lo": lo, "hi": hi, "q_lo": q_lo[n_cal:], "q_hi": q_hi[n_cal:],
            "comb": comb, "n_cal": n_cal, "q_lo_all": q_lo, "q_hi_all": q_hi}
