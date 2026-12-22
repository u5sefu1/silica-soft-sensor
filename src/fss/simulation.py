"""Ретроспективная симуляция эксплуатации виртуального датчика.

Идём по тестовому периоду сутки за сутками, как это было бы на заводе:
  * на начало каждых суток решаем, переобучать ли модель (по стратегии);
  * для переобучения доступны только часы s <= T - L (результат лаборатории приходит через L часов);
  * весь день работает та модель, которая стояла в момент решения;
  * ошибки "прихожих" прогнозов копятся с задержкой L и питают детекторы дрейфа.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import drift as D
from .models import GBMEnsemble


@dataclass
class Strategy:
    name: str
    every_days: int | None = None        # периодическое переобучение
    window_days: int | None = None       # None - расширяющееся окно, иначе скользящее
    trigger_error: bool = False          # Page-Hinkley по ошибке
    trigger_input: bool = False          # дрейф входов (PSI / классификатор)
    cooldown_h: int = 72                 # минимальный интервал между переобучениями по триггеру
    ph_lam: float = 0.0
    thr: dict = field(default_factory=dict)


def simulate(strategy: Strategy, X: pd.DataFrame, y: np.ndarray, valid: np.ndarray, h_means: pd.DataFrame,
             init_model, init_ref_pos: np.ndarray, op_pos: np.ndarray, L: int, params: dict,
             err_ref: tuple[float, float], n_seeds: int = 3, win: int = 168):
    """Возвращает (прогнозы на op_pos, журнал переобучений)."""
    model = init_model
    ref_pos = init_ref_pos                      # строки, на которых обучена текущая модель
    pred = np.full(len(y), np.nan)
    ph = D.PageHinkley(delta=0.25, lam=strategy.ph_lam) if strategy.trigger_error else None
    ph_ptr = op_pos[0] - L                      # до этого часа ошибки уже "потрачены"
    last_retrain_h = -10 ** 9
    log = []
    n_days = len(op_pos) // 24
    for d in range(n_days):
        day = op_pos[d * 24:(d + 1) * 24]
        T = int(day[0])
        reason = None
        if strategy.every_days and d % strategy.every_days == 0:
            reason = "plan"
        if ph is not None:                      # корм детектору ошибками, ставшими известными
            while ph_ptr <= T - L:
                if valid[ph_ptr] and not np.isnan(pred[ph_ptr]):
                    z = (abs(y[ph_ptr] - pred[ph_ptr]) - err_ref[0]) / err_ref[1]
                    if ph.update(z) and T - last_retrain_h >= strategy.cooldown_h and reason is None:
                        reason = "ошибка"
                ph_ptr += 1
        if strategy.trigger_input and reason is None and T - last_retrain_h >= strategy.cooldown_h and d > 0:
            cur = h_means.iloc[T - win:T]
            ref = h_means.iloc[ref_pos]
            if D.psi_table(ref, cur).max() > strategy.thr["max_psi"] or D.domain_auc(ref, cur) > strategy.thr["auc"]:
                reason = "вход"
        if reason:
            avail = np.flatnonzero(valid & (np.arange(len(y)) <= T - L))
            if strategy.window_days:
                avail = avail[avail > T - strategy.window_days * 24]
            model = GBMEnsemble(params, n_seeds=n_seeds).fit(X.iloc[avail], y[avail])
            ref_pos, last_retrain_h = avail, T
            if ph is not None:
                ph.reset()
            log.append({"day": d, "pos": T, "reason": reason, "n_train": len(avail)})
        ok = valid[day]
        pred[day[ok]] = model.predict(X.iloc[day[ok]])
    return pred, pd.DataFrame(log)
