"""Симуляция эксплуатации на тестовом периоде: сравнение стратегий переобучения.

Стратегии: заморожена; плановое раз в 30 / 7 / 1 сутки (расширяющееся окно); еженедельно на
скользящем окне 60 суток; по триггеру ошибки (Page-Hinkley); по триггеру входов (PSI/AUC);
по любому из двух. Метрики: точность за весь период и число переобучений.
Конформный интервал для обслуживаемых прогнозов: скользящая калибровка + ACI.
"""
import json

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fss import conformal as C
from fss import plotting as P
from fss.config import ALIGN_DELTA, ALPHA, LAB_DELAY, RESULTS, SEED, SPLIT_FRACS
from fss.data import PROCESS, TARGET, load_hourly, realign
from fss.features import FeatureConfig, build_features, valid_rows
from fss.metrics import coverage, interval_score, mae, mean_width, paired_diff_ci, point_report
from fss.models import GBMEnsemble
from fss.simulation import Strategy, simulate
from fss.splits import chrono_split

P.setup()
L = LAB_DELAY
h = realign(load_hourly(), ALIGN_DELTA)
y = h[TARGET].to_numpy()
valid = valid_rows(h).to_numpy()
sp = chrono_split(h.index, valid, SPLIT_FRACS)
tuned = json.loads((RESULTS / "tuned_params.json").read_text())
thr = json.loads((RESULTS / "drift_thresholds.json").read_text())
MEANS = h[[f"{v}_mean" for v in PROCESS]]
op_pos = np.flatnonzero(sp.test)
op_pos = op_pos[: (len(op_pos) // 24) * 24]
calib_pos = np.flatnonzero(sp.calib)
train_pos = np.flatnonzero(sp.train)
cfgs = {"A": FeatureConfig(lab_delay=L, use_ar=False, use_feed_lab=False),
        "D": FeatureConfig(lab_delay=L, use_ar=True, use_feed_lab=True)}

all_rows, curves, logs = [], {}, {}
for key in ("A", "D"):
    X = build_features(h, cfgs[key])
    params = tuned[key]["gbm"]
    init = GBMEnsemble(params, n_seeds=3).fit(X.iloc[train_pos], y[train_pos])
    # эталонный уровень ошибки: калибровочный период, начальная модель
    e_cal = np.abs(y[calib_pos] - init.predict(X.iloc[calib_pos]))
    err_ref = (e_cal.mean(), e_cal.std())
    # порог PH: чтобы на калибровке тревоги не было
    ph_m, mn, mx = 0.0, 0.0, 0.0
    for e in (e_cal - err_ref[0]) / err_ref[1]:
        ph_m += e - 0.25; mn = min(mn, ph_m); mx = max(mx, ph_m - mn)
    lam = mx
    strategies = [
        Strategy("заморожена"),
        Strategy("раз в 30 сут", every_days=30),
        Strategy("раз в 7 сут", every_days=7),
        Strategy("раз в сутки", every_days=1),
        Strategy("раз в 7 сут, окно 60 сут", every_days=7, window_days=60),
        Strategy("триггер: ошибка (PH)", trigger_error=True, ph_lam=lam),
        Strategy("триггер: входы (PSI/AUC)", trigger_input=True, thr=thr),
        Strategy("триггер: ошибка или входы", trigger_error=True, trigger_input=True, ph_lam=lam, thr=thr),
    ]
    frozen_pred = None
    for st in strategies:
        pred, log = simulate(st, X, y, valid, MEANS, init, train_pos, op_pos, L, params, err_ref)
        if st.name == "заморожена":
            frozen_pred = pred
        yt, pt = y[op_pos], pred[op_pos]
        # интервалы: калибровка по остаткам начальной модели на calib, затем остатки обслуживаемых прогнозов
        yc = np.r_[y[calib_pos], yt]
        pc = np.r_[init.predict(X.iloc[calib_pos]), pt]
        lo, hi, _ = C.run_multiplicative(yc, pc, np.ones_like(pc), len(calib_pos), L, ALPHA, window=336, gamma=0.005)
        d, dlo, dhi = paired_diff_ci(yt, pt, frozen_pred[op_pos], mae, block=24, n_boot=1000, seed=SEED)
        row = {"model": key, "strategy": st.name, "retrains": len(log), **point_report(yt, pt),
               "dMAE_vs_frozen": d, "ci_lo": dlo, "ci_hi": dhi,
               "coverage": coverage(yt, lo, hi), "width": mean_width(lo, hi), "interval_score": interval_score(yt, lo, hi, ALPHA)}
        all_rows.append(row); curves[(key, st.name)] = pt; logs[(key, st.name)] = log
        print(key, st.name, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items() if k not in ("model", "strategy")}, flush=True)
res = pd.DataFrame(all_rows)
res.round(4).to_csv(RESULTS / "simulation.csv", index=False)
pd.concat([l.assign(model=k[0], strategy=k[1]) for k, l in logs.items() if len(l)]).to_csv(RESULTS / "simulation_retrain_log.csv", index=False)
print(res.round(3).to_string(index=False))

# ---------------- рисунки
idx = h.index[op_pos]
yt = y[op_pos]
roll = lambda p: pd.Series(np.abs(yt - p), index=idx).rolling(168).mean()   # noqa: E731
fig, axs = plt.subplots(2, 2, figsize=(9.8, 5.6), sharex="col", gridspec_kw={"height_ratios": [1.2, 1]})
for j, key in enumerate(("A", "D")):
    fz = roll(curves[(key, "заморожена")])
    axs[0, j].plot(idx, fz, color=P.INK, lw=1.5)
    axs[0, j].set_title({"A": "Модель A (только датчики)", "D": "Модель D (датчики + лаборатория)"}[key])
    ends = []
    for name, col, lab in (("раз в 7 сут", P.BLUE, "раз в 7 сут"), ("триггер: ошибка или входы", P.ORANGE, "по триггеру"),
                           ("раз в 7 сут, окно 60 сут", P.VIOLET, "окно 60 сут")):
        diff = roll(curves[(key, name)]) - fz
        axs[1, j].plot(idx, diff, color=col, lw=1.4)
        ends.append((diff.dropna().iloc[-1], col, lab))
    for (val, col, lab), dy in zip(sorted(ends, reverse=True), (11, 0, -11)):   # подписи не налезают друг на друга
        P.label_end(axs[1, j], idx[-1], val, lab, col, dy=dy, fontsize=8.3)
    axs[1, j].axhline(0, color=P.MUTE, lw=0.8)
    axs[1, j].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2))
    axs[1, j].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    axs[1, j].set_xlim(idx[0], idx[-1] + pd.Timedelta(days=11))
axs[0, 0].set_ylabel("MAE замороженной\nмодели, 7 сут")
axs[1, 0].set_ylabel("MAE стратегии минус\nMAE замороженной\n(< 0 — лучше)")
fig.suptitle("Рисунок 13. Ошибка меняется от режима к режиму; переобучение сдвигает её на сотые доли процента", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig13_simulation_mae")

fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.9), sharey=True)
order = [s_.name for s_ in strategies][1:]
for ax, key in zip(axs, ("A", "D")):
    t = res[res.model == key].set_index("strategy").loc[order]
    yy = np.arange(len(order))[::-1]
    ax.hlines(yy, t.ci_lo, t.ci_hi, color="#6f9fd8", lw=2)
    ax.scatter(t.dMAE_vs_frozen, yy, color=P.BLUE, s=34, zorder=3)
    ax.axvline(0, color=P.INK, lw=0.9, ls=":")
    ax.set_yticks(yy); ax.set_yticklabels([f"{n} ({int(r)})" for n, r in zip(order, t.retrains)], fontsize=8.3)
    ax.set_title(f"Модель {key}"); ax.set_xlabel("ΔMAE к замороженной, % SiO₂ (< 0 — лучше), 95 % ДИ")
fig.suptitle("Рисунок 14. Выигрыш от переобучения (в скобках — число переобучений за 59 суток)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig14_retrain_tradeoff")
