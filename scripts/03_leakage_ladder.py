"""Лестница утечек: одна и та же модель, пять протоколов, R^2 от 0.9 до 0.1.

Показывает, откуда берутся «впечатляющие» результаты в открытых ноутбуках по этому
датасету, и сколько стоит честный протокол. Модель везде одна и та же (LightGBM,
умеренные параметры); меняется только то, как поделены данные и какие столбцы разрешены.
"""
import json

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fss import plotting as P
from fss.config import ALIGN_DELTA, RESULTS, SEED, SPLIT_FRACS
from fss.data import LAB_FEED, PROCESS, TARGET, load_hourly, load_raw, realign
from fss.features import FeatureConfig, build_features, valid_rows
from fss.metrics import point_report
from fss.splits import chrono_split

P.setup()


def gbm():
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=30,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5,
                             verbose=-1, n_jobs=1, random_state=SEED)


def random_split(n, frac=0.7, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    k = int(n * frac)
    return idx[:k], idx[k:]


res = []
# --- 1-2. Исходные 20-секундные строки, случайное разбиение
raw = load_raw()
feats = PROCESS + LAB_FEED
y = raw[TARGET].to_numpy()
tr, te = random_split(len(raw))
for name, cols in (("20-секундные строки, случайное разбиение, + Fe в концентрате", feats + ["fe_conc"]),
                   ("20-секундные строки, случайное разбиение", feats)):
    m = gbm().fit(raw.loc[tr, cols], y[tr])
    res.append({"scenario": name, **point_report(y[te], m.predict(raw.loc[te, cols]))})
    print(res[-1])

# --- 3-5. Почасовые данные, выровненные метки
h = realign(load_hourly(), ALIGN_DELTA)
yh = h[TARGET].to_numpy()
valid = valid_rows(h).to_numpy()
X = build_features(h, FeatureConfig(use_ar=False, use_feed_lab=True))
pos = np.flatnonzero(valid)
tr_i, te_i = random_split(len(pos))
tr_i, te_i = pos[tr_i], pos[te_i]
m = gbm().fit(X.iloc[tr_i], yh[tr_i])
res.append({"scenario": "почасовые данные, случайное разбиение", **point_report(yh[te_i], m.predict(X.iloc[te_i]))})
print(res[-1])

sp = chrono_split(h.index, valid, SPLIT_FRACS)
Xl = X.assign(fe_conc=h["fe_conc"])
m = gbm().fit(Xl[sp.train], yh[sp.train])
res.append({"scenario": "почасовые, хронологическое разбиение, + Fe в концентрате",
            **point_report(yh[sp.test], m.predict(Xl[sp.test]))})
print(res[-1])
m = gbm().fit(X[sp.train], yh[sp.train])
res.append({"scenario": "почасовые, хронологическое разбиение (честный протокол)",
            **point_report(yh[sp.test], m.predict(X[sp.test]))})
print(res[-1])

df = pd.DataFrame(res)
df.to_csv(RESULTS / "leakage_ladder.csv", index=False)

# ---- рисунок
fig, ax = plt.subplots(figsize=(8.4, 3.6))
yy = np.arange(len(df))[::-1]
colors = [P.GRAY] * (len(df) - 1) + [P.BLUE]
ax.barh(yy, df.R2.clip(lower=0), color=colors, height=0.6)
for yi, r in zip(yy, df.R2):
    ax.text(max(r, 0) + 0.012, yi, f"{r:.2f}", va="center", fontsize=9.5, color=P.INK)
ax.set_yticks(yy)
ax.set_yticklabels([s.replace(", ", ",\n", 1) if len(s) > 42 else s for s in df.scenario], fontsize=8.8)
ax.set_xlim(0, 1.08)
ax.set_xlabel("R² на отложенной части")
ax.grid(axis="y", visible=False)
ax.set_title("Одна и та же модель; меняется только протокол")
fig.suptitle("Рисунок 5. Лестница утечек", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig05_leakage_ladder")
print(df.round(3).to_string(index=False))
