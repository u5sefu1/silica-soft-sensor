"""Адаптация нейросети: заморозить, дообучить или переобучить?

Симуляция на тестовом периоде, шаг неделя (59 суток = 8 недель). Модель A (LSTM, только датчики).
К началу недели T доступны результаты лаборатории по часам не позже T - L.
    заморожена   обучена на train, больше не меняется;
    дообучение   веса предыдущей недели + 5 эпох с малой скоростью (1/4 от исходной) на последних 60 сутках;
    переобучение с нуля на всех доступных данных (те же 10 эпох);
    бустинг: для сравнения берутся результаты scripts/08_simulation.py (заморожен / раз в 7 суток).
3 зерна инициализации. Гиперпараметры не пересматриваются.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from fss import nn as N
from fss import plotting as P
from fss.config import RESULTS, SEED
from fss.context import CFG, load_context
from fss.features import build_sequences
from fss.metrics import mae, paired_diff_ci

P.setup()
ctx = load_context()
h, y, L = ctx.h, ctx.y, ctx.L
tr, te = ctx.pos("train"), ctx.pos("test")
op = te[: (len(te) // 24) * 24]
seq, _, _ = build_sequences(h, CFG["A"], 24)
mu, sd = np.nanmean(seq[tr], axis=(0, 1)), np.nanstd(seq[tr], axis=(0, 1)) + 1e-6
S = np.nan_to_num((seq - mu) / sd).astype(np.float32)
ym, ys = y[tr].mean(), y[tr].std()
ystd = ((y - ym) / ys).astype(np.float32)
KW = dict(width=48, dropout=0.2, bs=64)
EP, FT_EP, FT_DAYS = 10, 5, 60
weeks = [op[i:i + 168] for i in range(0, len(op), 168) if len(op[i:i + 168]) > 0]
valid = ctx.valid
res = {k: np.full(len(y), np.nan) for k in ("заморожена", "дообучение", "переобучение с нуля")}
preds_seed = {k: [] for k in res}
for seed in (0, 1, 2):
    frozen = N.train("LSTM", S[tr], ystd[tr], seed=seed, fixed_epochs=EP, **KW)
    cur_ft = frozen
    p = {k: np.full(len(y), np.nan) for k in res}
    for wk in weeks:
        T = int(wk[0])
        avail = np.flatnonzero(valid & (np.arange(len(y)) <= T - L))
        p["заморожена"][wk] = N.predict(frozen.model, S[wk]) * ys + ym
        if T != int(weeks[0][0]):
            recent = avail[avail > T - FT_DAYS * 24]
            cur_ft = N.train("LSTM", S[recent], ystd[recent], seed=seed, fixed_epochs=FT_EP, lr=5e-4,
                             init_state=cur_ft.model.state_dict(), **KW)
            full = N.train("LSTM", S[avail], ystd[avail], seed=seed, fixed_epochs=EP, **KW)
        else:
            full = frozen
        p["дообучение"][wk] = N.predict(cur_ft.model, S[wk]) * ys + ym
        p["переобучение с нуля"][wk] = N.predict(full.model, S[wk]) * ys + ym
    for k in res:
        preds_seed[k].append(p[k][op])
    print(seed, {k: round(mae(y[op], p[k][op]), 3) for k in res}, flush=True)
yt = y[op]
rows = []
frz = np.mean(preds_seed["заморожена"], axis=0)
for k in res:
    pm = np.mean(preds_seed[k], axis=0)
    d, lo, hi = paired_diff_ci(yt, pm, frz, mae, 24, 1000, SEED)
    rows.append({"strategy": k, "MAE_ensemble": mae(yt, pm), "MAE_seed_mean": np.mean([mae(yt, q) for q in preds_seed[k]]),
                 "MAE_seed_sd": np.std([mae(yt, q) for q in preds_seed[k]]), "dMAE_vs_frozen": d, "lo": lo, "hi": hi})
sim = pd.read_csv(RESULTS / "simulation.csv")
for st in ("заморожена", "раз в 7 сут"):
    r = sim[(sim.model == "A") & (sim.strategy == st)].iloc[0]
    rows.append({"strategy": f"бустинг A: {st}", "MAE_ensemble": r.MAE, "dMAE_vs_frozen": r.dMAE_vs_frozen, "lo": r.ci_lo, "hi": r.ci_hi})
out = pd.DataFrame(rows)
out.round(4).to_csv(RESULTS / "nn_adaptation.csv", index=False)
print(out.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(7.4, 3.2))
d = out.iloc[::-1]
cols = [P.BLUE if "бустинг" in s else P.ORANGE for s in d.strategy]
ax.barh(d.strategy, d.MAE_ensemble, color=cols, height=0.55)
for i, v in enumerate(d.MAE_ensemble):
    ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
ax.set_xlim(0.6, 0.9); ax.set_xlabel("MAE на тесте, % SiO₂"); ax.grid(axis="y", visible=False)
ax.set_title("Как адаптировать модель A: LSTM (оранжевый) и бустинг (синий)")
fig.tight_layout(); P.save(fig, "fig24_nn_adaptation")
