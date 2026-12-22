"""Конформные интервалы для двух базовых моделей: A (только датчики) и D (датчики + лаборатория).

Номинальное покрытие 90 %. Все методы видят одни и те же калибровочные данные;
онлайн-методам доступны оценки только до часа t - L (задержка лаборатории).
"""
import json

import lightgbm as lgb
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fss import conformal as C
from fss import plotting as P
from fss.config import ALIGN_DELTA, ALPHA, LAB_DELAY, RESULTS, SEED, SPLIT_FRACS
from fss.data import TARGET, load_hourly, realign
from fss.features import FeatureConfig, build_features, valid_rows
from fss.metrics import block_bootstrap, coverage, interval_score, mean_width, rolling_coverage
from fss.models import GBM_BASE
from fss.splits import chrono_split

P.setup()
L, alpha = LAB_DELAY, ALPHA
h = realign(load_hourly(), ALIGN_DELTA)
y = h[TARGET].to_numpy()
valid = valid_rows(h).to_numpy()
sp = chrono_split(h.index, valid, SPLIT_FRACS)
preds = pd.read_parquet(RESULTS / "preds_baselines.parquet")
tuned = json.loads((RESULTS / "tuned_params.json").read_text())

SKIP = 26   # первые часы калибровки нужны для расчёта "недавнего масштаба" (24 ч + L)
comb = np.concatenate([np.flatnonzero(sp.calib), np.flatnonzero(sp.test)])
assert np.all(np.diff(comb) == 1), "calib и test должны идти непрерывно"
comb = comb[SKIP:]
n_cal = int(sp.calib.sum()) - SKIP
idx_test = h.index[comb[n_cal:]]
yc = y[comb]
y_test = yc[n_cal:]
FEATS = {"A": FeatureConfig(lab_delay=L, use_ar=False, use_feed_lab=False),
         "D": FeatureConfig(lab_delay=L, use_ar=True, use_feed_lab=True)}


def evaluate(name, model, lo, hi, store):
    cov = coverage(y_test, lo, hi)
    boot = block_bootstrap(lambda i: coverage(y_test[i], lo[i], hi[i]), len(y_test), 24, 1000, SEED)
    rc = rolling_coverage(y_test, lo, hi, 168)
    row = {"model": model, "method": name, "coverage": cov,
           "cov_ci_lo": np.percentile(boot, 2.5), "cov_ci_hi": np.percentile(boot, 97.5),
           "width": mean_width(lo, hi), "interval_score": interval_score(y_test, lo, hi, alpha),
           "min_week_cov": rc.min(), "weeks_below_80": float(np.mean(rc < 0.80))}
    store.append(row)
    return row


rows, bands, alphas = [], {}, {}
for key in ("A", "D"):
    p_all = preds[f"GBM_{key}"].to_numpy()
    pc = p_all[comb]
    res_abs = np.abs(yc - pc)
    # --- 0. наивный интервал: нормальное приближение по остатку на обучающей выборке
    sd_train = np.std((y - p_all)[sp.train])
    lo = np.maximum(pc[n_cal:] - 1.645 * sd_train, 0); hi = pc[n_cal:] + 1.645 * sd_train
    evaluate("наивный (σ по train)", key, lo, hi, rows); bands[(key, "naive")] = (lo, hi)
    # --- 1-4. абсолютные остатки
    ones = np.ones_like(pc)
    for name, kw in (("static", dict(fixed=True)),
                     ("rolling W=336", dict(window=336)),
                     ("ACI γ=0.005", dict(fixed=True, gamma=0.005)),
                     ("rolling + ACI", dict(window=336, gamma=0.005))):
        lo, hi, a_t = C.run_multiplicative(yc, pc, ones, n_cal, L, alpha, **kw)
        evaluate(name, key, lo, hi, rows); bands[(key, name)] = (lo, hi); alphas[(key, name)] = a_t
    # --- 5. нормированные оценки (недавний масштаб ошибок)
    sc = C.trailing_scale(res_abs, L)
    lo, hi, _ = C.run_multiplicative(yc, pc, sc, n_cal, L, alpha, window=336)
    evaluate("normalized, rolling", key, lo, hi, rows); bands[(key, "normalized, rolling")] = (lo, hi)
    # --- 6. CQR: квантильные модели на train
    X = build_features(h, FEATS[key])
    qs = {}
    for qa, nm in ((alpha / 2, "lo"), (1 - alpha / 2, "hi")):
        ms = [lgb.LGBMRegressor(**GBM_BASE, **tuned[key]["gbm"], objective="quantile", alpha=qa, random_state=s)
              .fit(X[sp.train], y[sp.train]) for s in range(3)]
        qs[nm] = np.mean([m.predict(X.iloc[comb]) for m in ms], axis=0)
    q_lo, q_hi = np.minimum(qs["lo"], qs["hi"]), np.maximum(qs["lo"], qs["hi"])
    for name, kw in (("CQR static", dict(fixed=True)), ("CQR rolling", dict(window=336)),
                     ("CQR rolling + ACI", dict(window=336, gamma=0.005))):
        lo, hi, _ = C.run_cqr(yc, q_lo, q_hi, n_cal, L, alpha, **kw)
        evaluate(name, key, lo, hi, rows); bands[(key, name)] = (lo, hi)

tab = pd.DataFrame(rows)
tab.round(4).to_csv(RESULTS / "conformal_main.csv", index=False)
print(tab.round(3).to_string(index=False))

# --- чувствительность ACI/rolling к параметрам (модель D)
sens = []
pc = preds["GBM_D"].to_numpy()[comb]
ones = np.ones_like(pc)
for W in (168, 336, 720):
    lo, hi, _ = C.run_multiplicative(yc, pc, ones, n_cal, L, alpha, window=W)
    evaluate(f"rolling W={W}", "D", lo, hi, sens)
for g in (0.001, 0.005, 0.02, 0.05):
    lo, hi, _ = C.run_multiplicative(yc, pc, ones, n_cal, L, alpha, fixed=True, gamma=g)
    evaluate(f"ACI γ={g}", "D", lo, hi, sens)
for a in (0.2, 0.1, 0.05):
    lo, hi, _ = C.run_multiplicative(yc, pc, ones, n_cal, L, a, window=336)
    r = evaluate(f"rolling, α={a}", "D", lo, hi, sens)
pd.DataFrame(sens).round(4).to_csv(RESULTS / "conformal_sensitivity.csv", index=False)
print(pd.DataFrame(sens).round(3).to_string(index=False))

# --- условное покрытие: по тертилям прогноза и по месяцам (модель D)
cond = []
for method in ("static", "rolling + ACI", "normalized, rolling", "CQR rolling", "CQR rolling + ACI"):
    lo, hi = bands[("D", method)]
    hit = (y_test >= lo) & (y_test <= hi)
    pt = pc[n_cal:]
    terc = pd.qcut(pt, 3, labels=["низкий прогноз", "средний", "высокий"])
    for g in ("низкий прогноз", "средний", "высокий"):
        cond.append({"method": method, "group": g, "coverage": hit[terc == g].mean(), "width": (hi - lo)[terc == g].mean()})
    month = pd.Series(idx_test.month, index=idx_test)
    for mth in sorted(month.unique()):
        mk = (month == mth).to_numpy()
        cond.append({"method": method, "group": f"месяц {mth}", "coverage": hit[mk].mean(), "width": (hi - lo)[mk].mean()})
cond = pd.DataFrame(cond)
cond.round(3).to_csv(RESULTS / "conformal_conditional.csv", index=False)
print(cond.round(3).to_string(index=False))

# --- практическая польза: «гарантированно в норме» / «гарантированно вне нормы» по порогу 3 % SiO2
# Порог 3.0 % - иллюстрация (верхний квартиль цели), а не заводская спецификация.
thr = 3.0
spec = []
for key in ("A", "D"):
    for method in ("static", "rolling + ACI", "CQR rolling + ACI"):
        lo, hi = bands[(key, method)]
        ok, bad = hi < thr, lo > thr
        spec.append({"model": key, "method": method,
                     "share_certified_ok": ok.mean(), "precision_ok": float((y_test[ok] < thr).mean()) if ok.any() else np.nan,
                     "share_certified_bad": bad.mean(), "precision_bad": float((y_test[bad] > thr).mean()) if bad.any() else np.nan,
                     "share_undecided": 1 - ok.mean() - bad.mean(), "base_rate_bad": float((y_test > thr).mean())})
pd.DataFrame(spec).round(3).to_csv(RESULTS / "conformal_spec.csv", index=False)
print(pd.DataFrame(spec).round(3).to_string(index=False))

# ---------------- рисунки
# 7. фрагмент теста: static против rolling + ACI
sl = slice(24 * 24, 24 * 24 + 24 * 10)
fig, axs = plt.subplots(2, 1, figsize=(8.6, 5.6), sharex=True, sharey=True)
for ax, method, ttl in ((axs[0], "static", "Фиксированная калибровка (split conformal)"),
                        (axs[1], "CQR rolling + ACI", "CQR + скользящая калибровка + ACI")):
    lo, hi = bands[("D", method)]
    ax.fill_between(idx_test[sl], lo[sl], hi[sl], color=P.BLUE, alpha=0.22, lw=0)
    ax.plot(idx_test[sl], pc[n_cal:][sl], color=P.BLUE, lw=1.3)
    miss = (y_test < lo) | (y_test > hi)
    ax.plot(idx_test[sl], y_test[sl], color=P.INK, lw=0, marker="o", ms=2.8, alpha=0.75)
    ax.plot(idx_test[sl][miss[sl]], y_test[sl][miss[sl]], color=P.RED, lw=0, marker="o", ms=4.5)
    ax.set_title(f"{ttl}: покрытие на этом фрагменте {np.mean(~miss[sl]):.0%}")
    ax.set_ylabel("% SiO₂")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
fig.suptitle("Рисунок 9. Интервалы 90 % для модели D (синяя линия — прогноз, точки — лаборатория, красные — промахи)", x=0.01, ha="left", fontsize=10.5)
fig.tight_layout()
P.save(fig, "fig09_intervals_slice")

# 8. скользящее покрытие
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True)
colors = {"static": P.GRAY, "rolling W=336": P.AQUA, "ACI γ=0.005": P.ORANGE, "rolling + ACI": P.BLUE}
for ax, key in zip(axs, ("A", "D")):
    for m, c in colors.items():
        lo, hi = bands[(key, m)]
        rc = rolling_coverage(y_test, lo, hi, 168)
        ax.plot(idx_test[167:], rc, color=c, lw=1.5, label=m)
    ax.axhline(0.9, color=P.INK, lw=0.9, ls=":")
    ax.set_title({"A": "Модель A (только датчики)", "D": "Модель D (датчики + лаборатория)"}[key])
    ax.set_ylim(0.5, 1.02)
    ax.tick_params(axis="x", labelrotation=30)
axs[0].set_ylabel("покрытие за 7 суток")
axs[1].legend(loc="lower left", fontsize=8.5)
fig.suptitle("Рисунок 10. Покрытие в скользящем окне; пунктир — номинал 90 %", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig10_rolling_coverage")

# 9. покрытие (с 95 % ДИ) и ширина по методам
order = ["наивный (σ по train)", "static", "rolling W=336", "ACI γ=0.005", "rolling + ACI",
         "normalized, rolling", "CQR static", "CQR rolling", "CQR rolling + ACI"]
fig, axs = plt.subplots(2, 2, figsize=(9.4, 6.0), sharey="row", gridspec_kw={"width_ratios": [1.5, 1]})
for r, key in enumerate(("A", "D")):
    t = tab[tab.model == key].set_index("method").loc[order]
    yy = np.arange(len(order))[::-1]
    ax = axs[r, 0]
    colr = [P.GRAY if m.startswith("наивный") else (P.BLUE if m == "CQR rolling + ACI" else "#6f9fd8") for m in order]
    ax.hlines(yy, t.cov_ci_lo, t.cov_ci_hi, color=colr, lw=2)
    ax.scatter(t.coverage, yy, color=colr, s=36, zorder=3)
    ax.axvline(0.9, color=P.INK, lw=0.9, ls=":")
    ax.set_yticks(yy); ax.set_yticklabels(order, fontsize=8.8)
    ax.set_xlim(0.62, 0.99)
    ax.set_title(f"Модель {key}: покрытие на тесте (точка) и 95 % ДИ")
    ax = axs[r, 1]
    ax.barh(yy, t.width, color=colr, height=0.6)
    for yi, w in zip(yy, t.width):
        ax.text(w + 0.03, yi, f"{w:.2f}", va="center", fontsize=8.5)
    ax.set_xlim(0, 4.0); ax.grid(axis="y", visible=False)
    ax.set_title("средняя ширина, % SiO₂")
axs[1, 0].set_xlabel("доля часов, когда лаборатория попала в интервал")
fig.suptitle("Рисунок 11. Покрытие и ширина интервалов (номинал 90 %, пунктир)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig11_coverage_width")
