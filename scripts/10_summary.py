"""Сводка: все модели на одном тесте, доверительные интервалы, рисунок 7 и готовые таблицы для записки."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fss import plotting as P
from fss.config import ALIGN_DELTA, LAB_DELAY, RESULTS, SEED, SPLIT_FRACS
from fss.data import TARGET, load_hourly, realign
from fss.features import valid_rows
from fss.metrics import block_bootstrap, mae, paired_diff_ci, point_report, rmse
from fss.splits import chrono_split

P.setup()
h = realign(load_hourly(), ALIGN_DELTA)
y = h[TARGET].to_numpy()
sp = chrono_split(h.index, valid_rows(h).to_numpy(), SPLIT_FRACS)
te = np.flatnonzero(sp.test)
yt = y[te]
base = pd.read_parquet(RESULTS / "preds_baselines.parquet")
nn1 = pd.read_parquet(RESULTS / "preds_nn_LSTM_TCN.parquet")
nn2 = pd.read_parquet(RESULTS / "preds_nn_PatchTST.parquet")
seeds = pd.concat([pd.read_csv(RESULTS / "nn_seeds_LSTM_TCN.csv"), pd.read_csv(RESULTS / "nn_seeds_PatchTST.csv")])

P_ = {"Среднее": np.full(len(te), y[sp.train].mean()), "Последнее лаб. значение": base["persistence"].to_numpy()[te]}
for k in "AD":
    P_[("Ridge", k)] = base[f"Ridge_{k}"].to_numpy()[te]
    P_[("GBM", k)] = base[f"GBM_{k}"].to_numpy()[te]
    for m in ("LSTM", "TCN", "PatchTST"):
        src = nn1 if m != "PatchTST" else nn2
        P_[(m, k)] = src[f"{m}_{k}"].to_numpy()[te]
ref = P_["Последнее лаб. значение"]

rows = []
for key, p in P_.items():
    name, st = (key, "-") if isinstance(key, str) else key
    r = {"model": name, "set": st, **point_report(yt, p)}
    mb = block_bootstrap(lambda i: mae(yt[i], p[i]), len(yt), 24, 1000, SEED)
    r["MAE_lo"], r["MAE_hi"] = np.percentile(mb, [2.5, 97.5])
    if name != "Последнее лаб. значение":
        for nm, fn in (("MAE", mae), ("RMSE", rmse)):
            d, lo, hi = paired_diff_ci(yt, p, ref, fn, 24, 1000, SEED)
            r[f"d{nm}_vs_persist"], r[f"d{nm}_lo"], r[f"d{nm}_hi"] = d, lo, hi
    if name in ("LSTM", "TCN", "PatchTST"):
        s = seeds[(seeds.model == name) & (seeds.set == st)]
        r["MAE_seed_mean"], r["MAE_seed_sd"] = s.MAE.mean(), s.MAE.std()
        r["MAE_seed_min"], r["MAE_seed_max"] = s.MAE.min(), s.MAE.max()
    rows.append(r)
tab = pd.DataFrame(rows)
tab.round(4).to_csv(RESULTS / "summary_models.csv", index=False)
print(tab.round(3).to_string(index=False))

# --- GBM против нейросетей: прямые разности
cmp = []
for k in "AD":
    for m in ("LSTM", "TCN", "PatchTST", "Ridge"):
        d, lo, hi = paired_diff_ci(yt, P_[(m, k)], P_[("GBM", k)], mae, 24, 1000, SEED)
        cmp.append({"set": k, "model": m, "dMAE_vs_GBM": d, "lo": lo, "hi": hi})
pd.DataFrame(cmp).round(4).to_csv(RESULTS / "summary_vs_gbm.csv", index=False)
print(pd.DataFrame(cmp).round(3).to_string(index=False))

# --- рисунок 7
order = ["Среднее", "Ridge", "GBM", "LSTM", "TCN", "PatchTST"]
fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.8), sharex=True)
for ax, k, ttl in ((axs[0], "A", "A: только датчики процесса"), (axs[1], "D", "D: датчики + лабораторные данные с задержкой 2 ч")):
    rows_k = [("Среднее", "-")] + [(m, k) for m in order[1:]]
    yy = np.arange(len(rows_k))[::-1]
    for yi, (m, st) in zip(yy, rows_k):
        r = tab[(tab.model == m) & (tab.set == st)].iloc[0]
        col = P.MODEL_COLOR[m]
        ax.hlines(yi, r.MAE_lo, r.MAE_hi, color=col, lw=2.2, alpha=0.8)
        ax.scatter(r.MAE, yi, color=col, s=40, zorder=3)
        if m in ("LSTM", "TCN", "PatchTST"):
            s = seeds[(seeds.model == m) & (seeds.set == st)]
            ax.scatter(s.MAE, np.full(len(s), yi) + np.linspace(-0.18, 0.18, len(s)), s=9, color=col, alpha=0.45, zorder=2)
    pr = tab[tab.model == "Последнее лаб. значение"].iloc[0]
    if k == "D":
        ax.axvline(pr.MAE, color=P.GRAY, lw=1.1, ls="--")
        ax.text(pr.MAE, len(rows_k) - 0.35, " последнее\\n лаб. значение", color=P.MUTE, fontsize=8, va="top")
    ax.set_yticks(yy); ax.set_yticklabels([m for m, _ in rows_k]); ax.set_ylim(-0.7, len(rows_k) - 0.4)
    ax.set_title(ttl, fontsize=9.5); ax.set_xlabel("MAE на тесте, % SiO₂ (меньше — лучше)"); ax.grid(axis="y", visible=False)
fig.suptitle("Рисунок 7. Все модели на одном тесте (точка — ансамбль/модель, линия — 95 % ДИ, малые точки — отдельные зёрна)", x=0.01, ha="left", fontsize=10.5)
fig.tight_layout()
P.save(fig, "fig07_models")

# --- рисунок 8: нейросети по зёрнам
fig, ax = plt.subplots(figsize=(7.8, 3.4))
gb = {k: tab[(tab.model == "GBM") & (tab.set == k)].MAE.iloc[0] for k in "AD"}
x0 = {"A": 0, "D": 1}
for j, m in enumerate(("LSTM", "TCN", "PatchTST")):
    for k in "AD":
        s = seeds[(seeds.model == m) & (seeds.set == k)]
        xx = x0[k] * 4 + j + np.linspace(-0.12, 0.12, len(s))
        ax.scatter(xx, s.MAE, color=P.MODEL_COLOR[m], s=18, label=m if k == "A" else None)
for k in "AD":
    ax.hlines(gb[k], x0[k] * 4 - 0.4, x0[k] * 4 + 2.4, color=P.BLUE, lw=1.6)
    ax.text(x0[k] * 4 + 2.45, gb[k], "GBM", color=P.BLUE, va="center", fontsize=8.5)
ax.set_xticks([1, 5]); ax.set_xticklabels(["A: только датчики", "D: датчики + лаборатория"])
ax.set_ylabel("MAE на тесте, % SiO₂"); ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
fig.suptitle("Рисунок 8. Разброс нейросетей по зёрнам инициализации", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig08_nn_seeds")
