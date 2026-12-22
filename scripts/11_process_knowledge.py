"""Помогает ли знание технологии? Четыре проверки на модели A (только датчики) и D.

  1. Задержки по датчикам. Для каждого из 19 датчиков ищем лаг, на котором он лучше всего связан с целью
     (только по train). Разные ли они? Поможет ли признак «датчик на своём лучшем лаге»?
  2. Длина истории: сколько часов предыстории нужно модели (только текущий час ... 168 часов).
  3. Скорость изменения и стабильность: разности, отклонение от суточного среднего, разброс за 6 и 24 часа.
  4. Режимы работы: k-средних по суточным средним датчиков (по train), режим как признак; ошибка по режимам.
Каждая добавка сравнивается с базовой моделью на одних и тех же тестовых часах, интервал - блочный бутстреп.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from fss import plotting as P
from fss.config import RESULTS, SEED
from fss.context import CFG, load_context
from fss.data import PROCESS
from fss.features import FeatureConfig, build_features
from fss.features_ext import lagged_best, rate_features, regime_inputs, stability_features
from fss.metrics import mae, paired_diff_ci, point_report
from fss.models import GBMEnsemble
from fss.splits import rolling_origin

P.setup()
ctx = load_context()
h, y, L = ctx.h, ctx.y, ctx.L
tr, ca, te = ctx.pos("train"), ctx.pos("calib"), ctx.pos("test")

# ---------- 1. задержки по датчикам
hp = lambda s: s - s.rolling(24, min_periods=24).mean()          # убираем медленный дрейф: смотрим на динамику   # noqa: E731
yh = hp(h["si_conc"])
K = np.arange(0, 25)
chunks = np.array_split(tr, 4)
heat, best_rows = {}, []
for v in PROCESS:
    m = h[f"{v}_mean"]
    for kind, sig, tgt in (("динамика", hp(m), yh), ("уровень", m, h["si_conc"])):
        c = np.array([[pd.concat([sig.shift(k).iloc[ch], tgt.iloc[ch]], axis=1).dropna().corr().iloc[0, 1] for k in K] for ch in chunks])
        mu, sd = c.mean(0), c.std(0)
        if kind == "динамика":
            heat[v] = mu
        kb = int(K[np.nanargmax(np.abs(mu))])
        best_rows.append({"sensor": v, "signal": kind, "best_lag_h": kb, "corr_at_best": mu[kb], "sd_over_chunks": sd[kb], "corr_at_lag0": mu[0]})
lags = pd.DataFrame(best_rows)
lags.round(3).to_csv(RESULTS / "process_lags.csv", index=False)
dyn = lags[lags.signal == "динамика"].set_index("sensor")
print(dyn.round(3).to_string())
best_lag = {v: int(dyn.loc[v, "best_lag_h"]) for v in PROCESS}

# ---------- общая функция оценки: GBM A или D с заданными признаками
def evaluate(key, X, seeds=3):
    ens = ctx.fit(key, X=X, n_seeds=seeds)
    p = ens.predict(X.iloc[te])
    return p


FOLDS = rolling_origin(h.index, ctx.sp.train)


def cv_mae(key, X):
    """MAE на скользящей кросс-валидации внутри train (так можно выбирать длину истории, не глядя в тест)."""
    errs = []
    for a, b in FOLDS:
        ens = GBMEnsemble(ctx.tuned[key]["gbm"], n_seeds=1).fit(X.iloc[a], y[a])
        errs.append(mae(y[b], ens.predict(X.iloc[b])))
    return float(np.mean(errs))


base_p = {k: evaluate(k, ctx.X[k]) for k in ("A", "D")}
yt = y[te]
print({k: round(mae(yt, p), 3) for k, p in base_p.items()})

# ---------- 2. длина истории
hist_rows = []
HIST = [("только текущий час", (), ()), ("+ лаги 1–3 ч", (1, 2, 3), ()), ("+ среднее за 6 ч", (1, 2, 3), (6,)),
        ("+ 12 ч", (1, 2, 3), (6, 12)), ("+ 24 ч (базовая)", (1, 2, 3), (6, 12, 24)), ("+ 48 ч", (1, 2, 3), (6, 12, 24, 48)),
        ("+ 72 ч", (1, 2, 3), (6, 12, 24, 48, 72)), ("+ 168 ч", (1, 2, 3), (6, 12, 24, 48, 72, 168))]
for name, pl, rw in HIST:
    for key in ("A", "D"):
        cfg = FeatureConfig(lab_delay=L, use_ar=CFG[key].use_ar, use_feed_lab=CFG[key].use_feed_lab, proc_lags=pl, roll_windows=rw)
        Xh = build_features(h, cfg)
        p = evaluate(key, Xh)
        d, lo, hi = paired_diff_ci(yt, p, base_p[key], mae, 24, 500, SEED)
        hist_rows.append({"model": key, "history": name, "max_window_h": max(rw) if rw else (3 if pl else 0), "MAE": mae(yt, p),
                          "cv_MAE_train": cv_mae(key, Xh),
                          "dMAE_vs_base": d, "lo": lo, "hi": hi})
hist = pd.DataFrame(hist_rows)
hist.round(4).to_csv(RESULTS / "process_history.csv", index=False)
print(hist.round(3).to_string(index=False))

# ---------- 3-4. скорость изменения, стабильность, лучшие лаги, режимы
R = regime_inputs(h)
Rtr = R.iloc[tr].dropna()
mu, sd = Rtr.mean(), Rtr.std() + 1e-9
Rz = ((R - mu) / sd)
sil = {}
for k in range(2, 7):
    lab = KMeans(k, n_init=10, random_state=SEED).fit_predict(Rz.iloc[tr].dropna().to_numpy())
    sil[k] = silhouette_score(Rz.iloc[tr].dropna().to_numpy(), lab, sample_size=1500, random_state=SEED)
print("силуэт по числу режимов:", {k: round(v, 3) for k, v in sil.items()})
K_REG = max(sil, key=sil.get)
km = KMeans(K_REG, n_init=10, random_state=SEED).fit(Rz.iloc[tr].dropna().to_numpy())
reg = pd.Series(np.nan, index=h.index)
ok = Rz.notna().all(axis=1).to_numpy()
reg[ok] = km.predict(Rz[ok].to_numpy())
dist = pd.Series(np.nan, index=h.index)
dist[ok] = km.transform(Rz[ok].to_numpy()).min(axis=1)

EXTRA = {
    "скорость изменения": rate_features(h),
    "стабильность": stability_features(h),
    "лучшие лаги датчиков": lagged_best(h, best_lag),
    "режим (номер)": pd.DataFrame({"regime": reg}),
}
EXTRA["скорость + стабильность"] = pd.concat([EXTRA["скорость изменения"], EXTRA["стабильность"]], axis=1)
EXTRA["всё вместе"] = pd.concat([EXTRA["скорость + стабильность"], EXTRA["лучшие лаги датчиков"], EXTRA["режим (номер)"]], axis=1)
ex_rows = []
for name, E in EXTRA.items():
    for key in ("A", "D"):
        X = pd.concat([ctx.X[key], E], axis=1)
        p = evaluate(key, X)
        d, lo, hi = paired_diff_ci(yt, p, base_p[key], mae, 24, 500, SEED)
        ex_rows.append({"model": key, "added": name, "n_features_added": E.shape[1], "MAE": mae(yt, p), "dMAE_vs_base": d, "lo": lo, "hi": hi})
exd = pd.DataFrame(ex_rows)
exd.round(4).to_csv(RESULTS / "process_extra_features.csv", index=False)
print(exd.round(3).to_string(index=False))

# режимы: доли и ошибка
shares = {nm: pd.Series(reg.iloc[pos].dropna()).value_counts(normalize=True).sort_index() for nm, pos in (("train", tr), ("calib", ca), ("test", te))}
rg = pd.DataFrame(shares).fillna(0)
for key in ("A", "D"):
    e = np.abs(yt - base_p[key])
    rg[f"MAE_{key}_test"] = pd.Series(e).groupby(reg.iloc[te].to_numpy()).mean()
rg["target_mean_train"] = h["si_conc"].iloc[tr].groupby(reg.iloc[tr].to_numpy()).mean()
rg["target_mean_test"] = h["si_conc"].iloc[te].groupby(reg.iloc[te].to_numpy()).mean()
rg.index.name = "regime"
rg.round(3).to_csv(RESULTS / "process_regimes.csv")
print(rg.round(3).to_string())
dtr = dist.iloc[tr].dropna(); dte = dist.iloc[te].dropna()
print(f"расстояние до ближайшего центра режима: train медиана {dtr.median():.2f}, test медиана {dte.median():.2f}")
# средние датчиков по режимам (для описания режимов технологом)
desc = h[[f"{v}_mean" for v in PROCESS]].assign(regime=reg).iloc[tr].groupby("regime").mean()
desc.columns = PROCESS
(desc.T).round(1).to_csv(RESULTS / "process_regime_profile.csv")

# ---------- рисунок
fig, axs = plt.subplots(1, 3, figsize=(12.4, 4.2), gridspec_kw={"width_ratios": [1.15, 1, 1.15]})
ax = axs[0]
order = sorted(PROCESS, key=lambda v: (best_lag[v], v))
Hm = np.array([heat[v] for v in order])
im = ax.imshow(Hm, aspect="auto", cmap="RdBu_r", vmin=-0.3, vmax=0.3, extent=[-0.5, 24.5, len(order) - 0.5, -0.5])
ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=7); ax.set_xlabel("лаг датчика относительно цели, ч")
for i, v in enumerate(order):
    ax.plot(best_lag[v], i, marker="o", ms=3, color="white", mec=P.INK, mew=0.6)
ax.set_title("Корреляция динамики датчика с целью"); ax.grid(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=7)
ax = axs[1]
for key, c in (("A", P.ORANGE), ("D", P.BLUE)):
    d = hist[hist.model == key]
    ax.plot(range(len(d)), d.MAE, marker="o", ms=3.5, color=c, label=f"модель {key}")
    ax.fill_between(range(len(d)), d.MAE + d.lo - d.dMAE_vs_base, d.MAE + d.hi - d.dMAE_vs_base, color=c, alpha=0.0)
ax.set_xticks(range(len(HIST))); ax.set_xticklabels([n.replace(" (базовая)", "*") for n, _, _ in HIST], rotation=60, ha="right", fontsize=7)
ax.set_ylabel("MAE на тесте, % SiO₂"); ax.set_title("Сколько истории нужно"); ax.legend(fontsize=8)
ax = axs[2]
e = exd[exd.model == "A"].iloc[::-1]
yy = np.arange(len(e))
ax.errorbar(e.dMAE_vs_base, yy, xerr=[e.dMAE_vs_base - e.lo, e.hi - e.dMAE_vs_base], fmt="o", color=P.ORANGE, ms=4, lw=1.2)
ax.axvline(0, color=P.MUTE, lw=0.8); ax.set_yticks(yy); ax.set_yticklabels(e.added, fontsize=8)
ax.set_xlabel("ΔMAE к базовой модели A (< 0 — лучше)"); ax.set_title("Добавки к модели A, 95 % ДИ"); ax.grid(axis="y", visible=False)
fig.suptitle("Рисунок 21. Знание технологии: задержки, история, скорость изменения, режимы (* — базовая модель)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig21_process_knowledge")
