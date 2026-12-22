"""Базовые модели: среднее, «последнее лаб. значение», Ridge, градиентный бустинг.

Четыре набора признаков показывают, откуда берётся точность:
    A  только датчики процесса                       (чистый виртуальный датчик)
    B  датчики + лаборатория по питанию
    C  датчики + авторегрессия по цели (y_{t-L}, ...)
    D  датчики + лаборатория по питанию + авторегрессия
Гиперпараметры подбираются на скользящей CV внутри train. Тест открывается один раз.
Затем: чувствительность к задержке лаборатории L и к сдвигу меток delta.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fss import plotting as P
from fss.config import ALIGN_DELTA, LAB_DELAY, RESULTS, SEED, SPLIT_FRACS
from fss.data import TARGET, load_hourly, realign
from fss.features import FeatureConfig, build_features, valid_rows
from fss.metrics import paired_diff_ci, point_report, mae
from fss.models import GBMEnsemble, RidgeCV_TS, persistence, tune_gbm
from fss.splits import chrono_split

P.setup()
SETS = {"A": (False, False), "B": (False, True), "C": (True, False), "D": (True, True)}
SET_NAME = {"A": "A: датчики", "B": "B: датчики + лаб. питания", "C": "C: датчики + AR по цели",
            "D": "D: датчики + лаб. питания + AR"}


def prepare(delta=ALIGN_DELTA):
    h = realign(load_hourly(), delta)
    valid = valid_rows(h).to_numpy()
    return h, h[TARGET].to_numpy(), valid, chrono_split(h.index, valid, SPLIT_FRACS)


h, y, valid, sp = prepare()
print(sp.describe(h.index).to_string(index=False))
yt = y[sp.test]
preds = pd.DataFrame(index=h.index)
preds["y"] = y
preds["split"] = np.where(sp.train, "train", np.where(sp.calib, "calib", np.where(sp.test, "test", "")))
rows, tuned = [], {}

# --- наивные базовые линии
mean_tr = y[sp.train].mean()
rows.append({"model": "Среднее", "set": "-", **point_report(yt, np.full_like(yt, mean_tr))})
for L in (LAB_DELAY,):
    p = persistence(h[TARGET], L)
    preds["persistence"] = p
    rows.append({"model": "Последнее лаб. значение", "set": "-", **point_report(yt, p[sp.test])})

# --- Ridge и GBM на четырёх наборах признаков
for key, (ar, feed) in SETS.items():
    cfg = FeatureConfig(lab_delay=LAB_DELAY, use_ar=ar, use_feed_lab=feed)
    X = build_features(h, cfg)
    assert np.isfinite(X.to_numpy()[valid]).all()
    rg = RidgeCV_TS().tune(X, y, h.index, sp.train).fit(X[sp.train], y[sp.train])
    best, tab = tune_gbm(X, y, h.index, sp.train, n_iter=14, seed=SEED)
    tab.round(4).to_csv(RESULTS / f"gbm_tuning_{key}.csv", index=False)
    tuned[key] = {"gbm": best, "ridge_alpha": rg.alpha, "n_features": X.shape[1]}
    gb = GBMEnsemble(best, n_seeds=5).fit(X[sp.train], y[sp.train])
    for name, m in (("Ridge", rg), ("GBM", gb)):
        p = np.full(len(h), np.nan); mk = valid
        p[mk] = m.predict(X[mk])
        preds[f"{name}_{key}"] = p
        rows.append({"model": name, "set": key, **point_report(yt, p[sp.test])})
        print(key, name, {k: round(v, 3) for k, v in rows[-1].items() if k in ("MAE", "RMSE", "R2")})

main = pd.DataFrame(rows)
# доверительные интервалы разности MAE относительно "последнего лаб. значения" (блочный бутстреп)
ref = preds["persistence"].to_numpy()[sp.test]
for i, r in main.iterrows():
    col = {"Среднее": None, "Последнее лаб. значение": "persistence"}.get(r.model, f"{r.model}_{r.set}")
    if col is None:
        p = np.full_like(yt, mean_tr)
    elif col == "persistence":
        continue
    else:
        p = preds[col].to_numpy()[sp.test]
    d, lo, hi = paired_diff_ci(yt, p, ref, mae, block=24, n_boot=2000, seed=SEED)
    main.loc[i, ["dMAE_vs_persist", "ci_lo", "ci_hi"]] = d, lo, hi
main.round(4).to_csv(RESULTS / "baselines_test.csv", index=False)
preds.to_parquet(RESULTS / "preds_baselines.parquet")
(RESULTS / "tuned_params.json").write_text(json.dumps(tuned, indent=1, default=float))
print(main.round(3).to_string(index=False))

# --- чувствительность к задержке лаборатории L
sweep = []
Ls = [1, 2, 4, 8]
for L in Ls:
    for key in ("A", "D"):
        ar, feed = SETS[key]
        X = build_features(h, FeatureConfig(lab_delay=L, use_ar=ar, use_feed_lab=feed))
        if key == "A" and L != Ls[0]:
            p_te = sweep[0]["_p"]               # набор A не зависит от L: не пересчитываем
        else:
            gb = GBMEnsemble(tuned[key]["gbm"], n_seeds=5).fit(X[sp.train], y[sp.train])
            p_te = gb.predict(X[sp.test])
        sweep.append({"L": L, "model": f"GBM {key}", **point_report(yt, p_te), "_p": p_te})
    p = persistence(h[TARGET], L)[sp.test]
    sweep.append({"L": L, "model": "persistence", **point_report(yt, p), "_p": p})
sw = pd.DataFrame(sweep).drop(columns="_p")
sw.round(4).to_csv(RESULTS / "sweep_L.csv", index=False)
print(sw.round(3).to_string(index=False))

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.6))
OFFSET = {"MAE": {"persistence": 0, "GBM D": 9, "GBM A": -9}, "R2": {"persistence": 0, "GBM D": -9, "GBM A": 9}}
for ax, met, ttl in ((axs[0], "MAE", "MAE, % SiO₂ (меньше — лучше)"), (axs[1], "R2", "R² (больше — лучше)")):
    for name, col, lab in (("persistence", P.GRAY, "последнее\nлаб. значение"),
                           ("GBM D", P.BLUE, "GBM: датчики\n+ лаборатория"),
                           ("GBM A", P.ORANGE, "GBM: только\nдатчики")):
        s = sw[sw.model == name]
        ax.plot(s.L, s[met], marker="o", ms=4, color=col)
        P.label_end(ax, s.L.iloc[-1], s[met].iloc[-1], lab, col, dy=OFFSET[met][name], fontsize=8.3)
    ax.set_xscale("log", base=2); ax.set_xticks(Ls); ax.set_xticklabels(Ls)
    ax.set_xlim(0.9, 26); ax.set_xlabel("задержка лаборатории L, ч"); ax.set_title(ttl)
axs[1].set_ylim(-0.55, 0.72)
fig.suptitle("Рисунок 6. Чем дольше ждём лабораторию, тем меньше стоит «последнее значение»", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig06_lab_delay")

# --- чувствительность к сдвигу меток delta (параметры бустинга те же)
rob = []
for d in (0, 2, 3, 4, 5, 6):
    hd, yd, vd, spd = prepare(d)
    for key in ("A", "D"):
        ar, feed = SETS[key]
        X = build_features(hd, FeatureConfig(lab_delay=LAB_DELAY, use_ar=ar, use_feed_lab=feed))
        gb = GBMEnsemble(tuned[key]["gbm"], n_seeds=3).fit(X[spd.train], yd[spd.train])
        rob.append({"delta": d, "set": key, **point_report(yd[spd.test], gb.predict(X[spd.test]))})
rb = pd.DataFrame(rob)
rb.round(4).to_csv(RESULTS / "robustness_delta.csv", index=False)
print(rb.round(3).to_string(index=False))
