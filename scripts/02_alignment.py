"""Выравнивание меток времени: на сколько часов метка цели опережает процесс.

Идея: подбираем сдвиг delta (часы), при котором датчики часа t+delta лучше всего
объясняют цель с меткой t. Критерий - корреляция прогноза и факта и MAE на
скользящей кросс-валидации ВНУТРИ ОБУЧАЮЩЕЙ ВЫБОРКИ. Тест не используется.
Для контроля показан результат на calib (модель обучена на train).
"""
import json

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fss import plotting as P
from fss.config import ALIGN_DELTA, RESULTS, SEED, SPLIT_FRACS
from fss.data import PROCESS, TARGET, load_hourly
from fss.features import valid_rows
from fss.metrics import mae
from fss.splits import chrono_split, rolling_origin

P.setup()
h = load_hourly()
y = h[TARGET].to_numpy()
valid = valid_rows(h).to_numpy()
sp = chrono_split(h.index, valid, SPLIT_FRACS)
base = pd.DataFrame({f"{v}_{s}": h[f"{v}_{s}"] for v in PROCESS for s in ("mean", "std")})


def model():
    return lgb.LGBMRegressor(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=30,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5,
                             verbose=-1, n_jobs=1, random_state=SEED)


rows = []
for d in range(-2, 11):
    X = base.shift(-d)                      # датчики часа t+d для цели часа t
    ok = np.isfinite(X.to_numpy()).all(1) & valid
    trm = sp.train & ok
    cors, maes = [], []
    for tr, va in rolling_origin(h.index, trm):
        p = model().fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
        cors.append(np.corrcoef(p, y[va])[0, 1]); maes.append(mae(y[va], p))
    m = model().fit(X[trm], y[trm])
    c = sp.calib & ok
    pc = m.predict(X[c])
    rows.append({"delta": d, "cv_corr": np.mean(cors), "cv_corr_sd": np.std(cors),
                 "cv_mae": np.mean(maes), "calib_corr": np.corrcoef(pc, y[c])[0, 1]})
res = pd.DataFrame(rows)
best = int(res.loc[res.cv_corr.idxmax(), "delta"])
res.round(4).to_csv(RESULTS / "alignment_scan.csv", index=False)
(RESULTS / "alignment.json").write_text(json.dumps({"best_delta_by_train_cv": best, "used_in_config": ALIGN_DELTA}))
print(res.round(3).to_string(index=False))
print("argmax по train-CV:", best, "| в config.py:", ALIGN_DELTA)
assert best == ALIGN_DELTA, "обновите ALIGN_DELTA в config.py"

fig, ax = plt.subplots(figsize=(7.8, 3.9))
ax.errorbar(res.delta, res.cv_corr, yerr=res.cv_corr_sd, color=P.BLUE, marker="o", ms=4, capsize=2,
            label="кросс-валидация на train (среднее ± SD по 4 фолдам)")
ax.plot(res.delta, res.calib_corr, color=P.ORANGE, marker="s", ms=4, label="calib (модель обучена на train)")
ax.axvline(best, color=P.MUTE, ls=":", lw=1)
ax.set_xlabel("δ: берём датчики часа t+δ для цели с меткой t, ч")
ax.set_ylabel("корреляция прогноза и факта")
ax.set_title("Датчики объясняют цель лучше всего при сдвиге +3…+5 ч")
ax.set_ylim(-0.3, 0.85)
ax.legend(loc="upper left", fontsize=8.5)
ax.set_xticks(range(-2, 11))
fig.suptitle("Рисунок 4. Подбор сдвига меток времени", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig04_alignment")
