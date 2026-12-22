"""Нейросети для временных рядов (LSTM, TCN, PatchTST) против бустинга.

Условия честности:
  * те же строки, тот же хронологический split, те же сценарии информации (наборы A и D);
  * окно 24 ч; каналы - те же датчики и лаборатория со сдвигом L, что у бустинга;
  * подбор гиперпараметров: 6 случайных конфигураций на архитектуру по валидации
    (последние 15 % train, с зазором 32 ч); у бустинга - 14 конфигураций на скользящей CV;
  * итог - 5 зёрен; после выбора числа эпох сеть переобучается на ВСЁМ train;
  * для набора D добавлена skip-связь «y_{t-L} + поправка» как гиперпараметр.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from fss import nn as N
from fss.config import ALIGN_DELTA, LAB_DELAY, RESULTS, SEED, SPLIT_FRACS
from fss.data import TARGET, load_hourly, realign
from fss.features import FeatureConfig, build_sequences, valid_rows
from fss.metrics import point_report
from fss.splits import chrono_split

SETS = {"A": (False, False), "D": (True, True)}
N_CONFIGS, N_SEEDS = 6, 5
ARCH_LIST = sys.argv[1].split(",") if len(sys.argv) > 1 else ["LSTM", "TCN", "PatchTST"]

h = realign(load_hourly(), ALIGN_DELTA)
y = h[TARGET].to_numpy()
valid = valid_rows(h).to_numpy()
sp = chrono_split(h.index, valid, SPLIT_FRACS)
tr_pos = np.flatnonzero(sp.train)
cut = int(len(tr_pos) * 0.85)
fit_pos, val_pos = tr_pos[: cut - 32], tr_pos[cut:]
test_pos, calib_pos = np.flatnonzero(sp.test), np.flatnonzero(sp.calib)
ym, ys = y[tr_pos].mean(), y[tr_pos].std()

rng = np.random.default_rng(SEED)
space = lambda skip_ok: dict(  # noqa: E731
    width=int(rng.choice([32, 64])), dropout=float(rng.choice([0.1, 0.3])),
    lr=float(rng.choice([5e-4, 2e-3])), wd=float(rng.choice([1e-3, 1e-2, 1e-1])),
    skip=bool(rng.choice([False, True])) if skip_ok else False)

records, preds = [], {}
for key, (ar, feed) in SETS.items():
    seq, _, cols = build_sequences(h, FeatureConfig(lab_delay=LAB_DELAY, use_ar=ar, use_feed_lab=feed))
    mu = np.nanmean(seq[tr_pos], axis=(0, 1)); sd = np.nanstd(seq[tr_pos], axis=(0, 1)) + 1e-6
    ar_ch = cols.index("y_ar") if ar else None
    if ar:                       # канал y_ar стандартизуем так же, как цель, чтобы skip был точным
        mu[ar_ch], sd[ar_ch] = ym, ys
    S = ((seq - mu) / sd).astype(np.float32)
    ystd = ((y - ym) / ys).astype(np.float32)
    for arch in ARCH_LIST:
        t0 = time.time()
        cfgs = [space(ar) for _ in range(N_CONFIGS)]
        scored = []
        for c in cfgs:
            r = N.train(arch, S[fit_pos], ystd[fit_pos], S[val_pos], ystd[val_pos], width=c["width"],
                        dropout=c["dropout"], lr=c["lr"], wd=c["wd"], epochs=40, patience=6, bs=128, seed=0,
                        skip_channel=ar_ch if c["skip"] else None)
            scored.append((r.val_mae * ys, c))
        val_mae, best = min(scored, key=lambda t: t[0])
        print(f"[{key} {arch}] лучшая конфигурация {best}  val MAE {val_mae:.3f}  ({time.time()-t0:.0f} с)", flush=True)
        p_te, p_ca = [], []
        for seed in range(N_SEEDS):
            kw = dict(width=best["width"], dropout=best["dropout"], lr=best["lr"], wd=best["wd"], bs=128,
                      skip_channel=ar_ch if best["skip"] else None)
            r1 = N.train(arch, S[fit_pos], ystd[fit_pos], S[val_pos], ystd[val_pos], epochs=40, patience=6,
                         seed=seed, **kw)
            r2 = N.train(arch, S[tr_pos], ystd[tr_pos], seed=seed, fixed_epochs=max(r1.best_epoch, 3), **kw)
            p_te.append(N.predict(r2.model, S[test_pos]) * ys + ym)
            p_ca.append(N.predict(r2.model, S[calib_pos]) * ys + ym)
            m = point_report(y[test_pos], p_te[-1])
            records.append({"model": arch, "set": key, "seed": seed, "epochs": r2.best_epoch, **m, **{"cfg": json.dumps(best)}})
            print(f"   seed {seed}: epochs {r2.best_epoch:>2}  MAE {m['MAE']:.3f}  R2 {m['R2']:.3f}", flush=True)
        preds[f"{arch}_{key}"] = (np.mean(p_te, axis=0), np.mean(p_ca, axis=0))
        pd.DataFrame(records).to_csv(RESULTS / f"nn_seeds_{'_'.join(ARCH_LIST)}.csv", index=False)

# предсказания ансамбля зёрен
out = pd.DataFrame(index=h.index)
for name, (pt, pc) in preds.items():
    col = np.full(len(h), np.nan)
    col[test_pos], col[calib_pos] = pt, pc
    out[name] = col
out.to_parquet(RESULTS / f"preds_nn_{'_'.join(ARCH_LIST)}.parquet")
rec = pd.DataFrame(records)
summary = rec.groupby(["model", "set"])[["MAE", "RMSE", "R2"]].agg(["mean", "std"]).round(3)
ens = [{"model": n.split("_")[0], "set": n.split("_")[1], **point_report(y[test_pos], pt)} for n, (pt, _) in preds.items()]
pd.DataFrame(ens).round(4).to_csv(RESULTS / f"nn_ensemble_{'_'.join(ARCH_LIST)}.csv", index=False)
print(summary.to_string()); print(pd.DataFrame(ens).round(3).to_string(index=False))
