"""Интерпретация: какие параметры процесса влияют на SiO2 в концентрате (с позиции технолога).

Модель A (только датчики): единственная, из которой технолог может что-то вынести о процессе;
в модели D доминирует «последнее лабораторное значение».
SHAP считается TreeSHAP по ансамблю из 5 бустингов (значения усредняются).
Три проверки, чтобы не принять шум за закономерность:
  1) важность по датчикам и по технологическим группам (SHAP);
  2) устойчивость: ранги важности при обучении на разных периодах;
  3) независимая проверка - групповая перестановочная важность на тесте (рост MAE).
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from fss import plotting as P
from fss.config import ALIGN_DELTA, LAB_DELAY, RESULTS, SEED, SPLIT_FRACS
from fss.data import GROUPS, PROCESS, TARGET, load_hourly, realign
from fss.features import FeatureConfig, build_features, feature_group, feature_variable, valid_rows
from fss.metrics import mae
from fss.models import GBMEnsemble
from fss.splits import chrono_split

P.setup()
h = realign(load_hourly(), ALIGN_DELTA)
y = h[TARGET].to_numpy()
valid = valid_rows(h).to_numpy()
sp = chrono_split(h.index, valid, SPLIT_FRACS)
tuned = json.loads((RESULTS / "tuned_params.json").read_text())
cfg = {"A": FeatureConfig(lab_delay=LAB_DELAY, use_ar=False, use_feed_lab=False),
       "D": FeatureConfig(lab_delay=LAB_DELAY, use_ar=True, use_feed_lab=True)}


def shap_values(ens: GBMEnsemble, X: pd.DataFrame) -> np.ndarray:
    return np.mean([shap.TreeExplainer(m).shap_values(X) for m in ens.models], axis=0)


def var_importance(sv: np.ndarray, cols) -> pd.Series:
    s = pd.Series(np.abs(sv).mean(0), index=cols)
    return s.groupby([feature_variable(c) for c in cols]).sum().sort_values(ascending=False)


out = {}
for key in ("A", "D"):
    X = build_features(h, cfg[key])
    ens = GBMEnsemble(tuned[key]["gbm"], n_seeds=5).fit(X[sp.train], y[sp.train])
    Xte = X[sp.test]
    sv = shap_values(ens, Xte)
    imp_var = var_importance(sv, X.columns)
    grp = pd.Series(np.abs(sv).mean(0), index=X.columns).groupby([feature_group(c) for c in X.columns]).sum().sort_values(ascending=False)
    # по горизонту: «сейчас» / лаги 1-3 ч / окна 6-24 ч
    def horizon(c):
        if "_lag" in c and not c.startswith("y_lag"): return "лаги 1–3 ч"
        if "_r6" in c or "_r12" in c or "_r24" in c: return "окна 6–24 ч"
        if c.startswith(("y_", "feed")) or c.endswith("_lab"): return "лаборатория"
        return "текущий час"
    hor = pd.Series(np.abs(sv).mean(0), index=X.columns).groupby([horizon(c) for c in X.columns]).sum()
    # устойчивость: другие периоды обучения
    tr_pos = np.flatnonzero(sp.train)
    halves = {"train, 1-я половина": tr_pos[: len(tr_pos) // 2], "train, 2-я половина": tr_pos[len(tr_pos) // 2:],
              "train + calib": np.flatnonzero(sp.train | sp.calib)}
    imps = {"train (основная)": imp_var}
    for nm, pos in halves.items():
        e2 = GBMEnsemble(tuned[key]["gbm"], n_seeds=3).fit(X.iloc[pos], y[pos])
        imps[nm] = var_importance(shap_values(e2, Xte), X.columns)
    imp_tab = pd.DataFrame(imps).loc[imp_var.index]
    imp_tab.round(4).to_csv(RESULTS / f"shap_importance_{key}.csv")
    ranks = imp_tab.rank(ascending=False)
    rho = pd.DataFrame({a: {b: spearmanr(ranks[a], ranks[b]).statistic for b in ranks} for a in ranks})
    rho.round(2).to_csv(RESULTS / f"shap_rank_corr_{key}.csv")
    # перестановочная важность по группам (MAE на тесте); 10 повторов
    base = mae(y[sp.test], ens.predict(Xte))
    rng = np.random.default_rng(SEED)
    gcols = {g: [c for c in X.columns if feature_group(c) == g] for g in sorted(set(map(feature_group, X.columns)))}
    perm = {}
    for g, cols in gcols.items():
        d = []
        for _ in range(10):
            Xp = Xte.copy()
            Xp[cols] = Xp[cols].iloc[rng.permutation(len(Xp))].to_numpy()
            d.append(mae(y[sp.test], ens.predict(Xp)) - base)
        perm[g] = (np.mean(d), np.std(d))
    perm = pd.DataFrame(perm, index=["dMAE", "sd"]).T.sort_values("dMAE", ascending=False)
    perm.round(4).to_csv(RESULTS / f"perm_importance_{key}.csv")
    grp.round(4).to_csv(RESULTS / f"shap_groups_{key}.csv")
    hor.round(4).to_csv(RESULTS / f"shap_horizon_{key}.csv")
    out[key] = dict(X=X, sv=sv, Xte=Xte, imp_var=imp_var, grp=grp, perm=perm, rho=rho, imp_tab=imp_tab, hor=hor)
    print(f"=== модель {key}: MAE теста {base:.3f}")
    print(imp_var.head(10).round(3).to_string()); print(grp.round(3).to_string()); print(hor.round(3).to_string())
    print(perm.round(3).to_string()); print(rho.round(2).to_string())

# ---- связь датчиков друг с другом (чтобы не путать причину и режим управления)
means = h[[f"{v}_mean" for v in PROCESS]].assign(si_feed=h["si_feed"], si_conc=h[TARGET])
cr = means.corr()
pd.DataFrame({"corr_with_si_conc": cr["si_conc"], "corr_with_si_feed": cr["si_feed"]}).round(3).to_csv(RESULTS / "sensor_correlations.csv")

# ---------------- рисунки
A = out["A"]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
top = A["imp_var"].head(12)[::-1]
grp_col = {v: P.BLUE for v in top.index}
palette = {"Реагенты": P.ORANGE, "Пульпа": P.AQUA, "Расход воздуха": P.BLUE, "Уровни в колоннах": P.VIOLET}
vg = {v: g for g, vs in GROUPS.items() for v in vs}
axs[0].barh(range(len(top)), top.values, color=[palette[vg[v]] for v in top.index], height=0.65)
axs[0].set_yticks(range(len(top))); axs[0].set_yticklabels(top.index)
axs[0].set_xlabel("средний |вклад SHAP|, % SiO₂"); axs[0].grid(axis="y", visible=False)
axs[0].set_title("Датчики (все признаки датчика сложены)")
from matplotlib.patches import Patch
axs[0].legend(handles=[Patch(color=c, label=l) for l, c in palette.items()], loc="lower right", fontsize=8.5)
g = A["grp"]
g = g[g.index != "Прочее"]
axs[1].barh(range(len(g))[::-1], g.values, color=[palette.get(i, P.GRAY) for i in g.index], height=0.6)
axs[1].set_yticks(range(len(g))[::-1]); axs[1].set_yticklabels(g.index)
axs[1].set_xlabel("сумма |SHAP|"); axs[1].grid(axis="y", visible=False)
axs[1].set_title("Технологические группы")
fig.suptitle("Рисунок 15. Что использует модель A (только датчики)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig15_shap_importance")

# зависимости SHAP от значения датчика (по основному признаку {v}_mean)
vars_top = [v for v in A["imp_var"].index if v in PROCESS][:6]
fig, axs = plt.subplots(2, 3, figsize=(9.6, 5.6))
for ax, v in zip(axs.ravel(), vars_top):
    c = f"{v}_mean"
    ax.scatter(A["Xte"][c], A["sv"][:, list(A["X"].columns).index(c)], s=5, color=P.BLUE, alpha=0.35, lw=0)
    ax.axhline(0, color=P.MUTE, lw=0.8)
    ax.set_xlabel(f"{v}, среднее за час"); ax.set_title(v)
for ax in axs[:, 0]:
    ax.set_ylabel("вклад SHAP, % SiO₂")
fig.suptitle("Рисунок 16. Как прогноз зависит от датчика (SHAP по признаку «среднее за час»)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig16_shap_dependence")

# устойчивость и перестановочная важность
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.8))
t = A["imp_tab"].head(10)
x = np.arange(len(t))
for i, col in enumerate(t.columns):
    axs[0].scatter(x, t[col], s=28, label=col, color=[P.BLUE, P.ORANGE, P.AQUA, P.VIOLET][i])
axs[0].set_xticks(x); axs[0].set_xticklabels(t.index, rotation=40, ha="right")
axs[0].set_ylabel("средний |SHAP|"); axs[0].set_title("Важность при обучении на разных периодах")
axs[0].legend(fontsize=7.8)
p = A["perm"]
axs[1].barh(range(len(p))[::-1], p.dMAE, xerr=p.sd, color=[palette.get(i, P.GRAY) for i in p.index], height=0.6)
axs[1].set_yticks(range(len(p))[::-1]); axs[1].set_yticklabels(p.index)
axs[1].set_xlabel("рост MAE при перемешивании группы"); axs[1].grid(axis="y", visible=False)
axs[1].set_title("Перестановочная важность на тесте")
fig.suptitle("Рисунок 17. Проверка устойчивости выводов интерпретации", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig17_shap_stability")
