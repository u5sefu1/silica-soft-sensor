"""Дефицит лабораторных результатов: помогают ли предобучение и аугментация?

Датасет содержит лабораторные значения для всех часов, поэтому дефицит имитируем: из обучающей выборки
оставляем случайную долю часов с известной целью (5, 10, 25, 50, 100 %). Показания датчиков остаются у всех часов:
именно по ним предобучается нейросеть. Оценка всегда на полном тесте.
Варианты (модель A, только датчики):
    бустинг            на отобранных часах;
    LSTM с нуля        на отобранных часах;
    LSTM + аугментация сдвиг/масштаб/шум окна;
    LSTM + предобучение восстановление потерянных часов по всем окнам train, затем дообучение;
    LSTM + оба.
Число шагов обучения сети подгоняется под размер выборки (фиксировано заранее, без валидационных меток).
Вторая часть: сколько часов истории нужно LSTM (окно 6, 12, 24, 32 часа).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from fss import nn as N
from fss import plotting as P
from fss.config import RESULTS, SEED
from fss.context import CFG, load_context
from fss.features import build_sequences
from fss.metrics import mae
from fss.models import GBMEnsemble
from fss.pretrain import make_augment, pretrain_lstm

P.setup()
ctx = load_context()
h, y = ctx.h, ctx.y
tr, te = ctx.pos("train"), ctx.pos("test")
FRACS, SEEDS, WIDTH = (0.05, 0.10, 0.25, 0.50, 1.0), (0, 1, 2), 48
ym, ys = y[tr].mean(), y[tr].std()
ystd = ((y - ym) / ys).astype(np.float32)


def prep(window):
    seq, _, _ = build_sequences(h, CFG["A"], window)
    mu = np.nanmean(seq[tr], axis=(0, 1)); sd = np.nanstd(seq[tr], axis=(0, 1)) + 1e-6
    return np.nan_to_num((seq - mu) / sd).astype(np.float32)


def epochs_for(n, bs=64):
    return int(np.clip(round(300 / np.ceil(n / bs)), 10, 150))


def run_lstm(S, idx, seed, pre=None, aug=False):
    kw = dict(width=WIDTH, dropout=0.2, bs=64, seed=seed, fixed_epochs=epochs_for(len(idx)))
    if pre is not None:
        kw.update(init_state=pre, lr=1e-3)
    if aug:
        kw["augment"] = make_augment(seed=seed)
    r = N.train("LSTM", S[idx], ystd[idx], **kw)
    return N.predict(r.model, S[te]) * ys + ym


S24 = prep(24)
yt = y[te]
rows = []
pre_cache = {}
for seed in SEEDS:
    pre_cache[seed] = pretrain_lstm(S24[tr], width=WIDTH, epochs=20, seed=seed)   # целиком по train, цель не используется
    for f in FRACS:
        rng = np.random.default_rng(SEED + seed)
        idx = np.sort(rng.choice(tr, max(int(round(f * len(tr))), 30), replace=False))
        res = {"бустинг": mae(yt, GBMEnsemble(ctx.tuned["A"]["gbm"], n_seeds=3).fit(ctx.X["A"].iloc[idx], y[idx]).predict(ctx.X["A"].iloc[te])),
               "LSTM с нуля": mae(yt, run_lstm(S24, idx, seed)),
               "LSTM + аугментация": mae(yt, run_lstm(S24, idx, seed, aug=True)),
               "LSTM + предобучение": mae(yt, run_lstm(S24, idx, seed, pre=pre_cache[seed])),
               "LSTM + предобучение + аугментация": mae(yt, run_lstm(S24, idx, seed, pre=pre_cache[seed], aug=True))}
        for k, v in res.items():
            rows.append({"frac": f, "n_labels": len(idx), "model": k, "seed": seed, "MAE": v})
        print(seed, f, {k: round(v, 3) for k, v in res.items()}, flush=True)
tab = pd.DataFrame(rows)
tab.to_csv(RESULTS / "label_efficiency_seeds.csv", index=False)
agg = tab.groupby(["frac", "n_labels", "model"]).MAE.agg(["mean", "std"]).reset_index()
agg.round(3).to_csv(RESULTS / "label_efficiency.csv", index=False)
print(agg.pivot(index="frac", columns="model", values="mean").round(3).to_string())

# ---------- длина окна для LSTM (все метки)
hrows = []
for w in (6, 12, 24, 32):
    S = prep(w)
    for seed in SEEDS:
        hrows.append({"window_h": w, "seed": seed, "MAE": mae(yt, run_lstm(S, tr, seed))})
hw = pd.DataFrame(hrows).groupby("window_h").MAE.agg(["mean", "std"]).reset_index()
hw.round(3).to_csv(RESULTS / "nn_history_window.csv", index=False)
print(hw.round(3).to_string(index=False))

# ---------- рисунок
fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axs[0]
sty = {"бустинг": (P.BLUE, "-"), "LSTM с нуля": (P.ORANGE, "-"), "LSTM + аугментация": (P.AQUA, "--"),
       "LSTM + предобучение": (P.VIOLET, "-"), "LSTM + предобучение + аугментация": (P.MAGENTA, "--")}
for k, (c, ls) in sty.items():
    d = agg[agg.model == k]
    ax.errorbar(d.frac * 100, d["mean"], yerr=d["std"], color=c, ls=ls, marker="o", ms=3.5, lw=1.3, capsize=2, label=k)
ax.set_xscale("log"); ax.set_xticks([5, 10, 25, 50, 100]); ax.set_xticklabels(["5 %", "10 %", "25 %", "50 %", "100 %"])
ax.set_xlabel("доля обучающих часов с известным лабораторным результатом"); ax.set_ylabel("MAE на тесте, % SiO₂")
ax.legend(fontsize=7.5); ax.set_title("Мало меток: что помогает (среднее ± SD по 3 запускам)")
ax = axs[1]
ax.errorbar(hw.window_h, hw["mean"], yerr=hw["std"], color=P.ORANGE, marker="o", capsize=2)
ax.set_xlabel("окно LSTM, ч"); ax.set_ylabel("MAE на тесте"); ax.set_title("Сколько истории нужно LSTM")
fig.suptitle("Рисунок 22. Дефицит лабораторных результатов: предобучение и аугментация", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig22_label_efficiency")
