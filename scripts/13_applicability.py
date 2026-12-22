"""Область применимости: может ли виртуальный датчик заранее сказать, что его прогноз ненадёжен?

Три вопроса:
  1. Предсказывает ли оценка «незнакомости режима» (PCA, Махаланобис, kNN, изолирующий лес,
     разброс ансамбля, ширина квантильного интервала) величину реальной ошибки?
  2. Что будет, если модель отказывается от прогноза в самых сомнительных часах
     (кривая «риск - охват», selective prediction)?
  3. Видит ли оценка необычные СОЧЕТАНИЯ датчиков, каждый из которых по отдельности в норме?
     Для этого строятся «химеры»: группы датчиков (реагенты, пульпа, воздух, уровни)
     берутся из разных реальных часов обучающей выборки.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from fss import plotting as P
from fss.config import ALPHA, RESULTS, SEED
from fss.context import cqr_bands, load_context
from fss.data import GROUPS, PROCESS
from fss.domain import DomainScorer, blocked_oof_scores
from fss.metrics import block_bootstrap

P.setup()
ctx = load_context()
y, L = ctx.y, ctx.L
tr, te = ctx.pos("train"), ctx.pos("test")
Z = ctx.sensors.to_numpy()
KINDS = ("range", "pca", "maha", "knn", "iforest")
NAME = {"range": "диапазон по каждому датчику", "pca": "PCA (ошибка восстановления)", "maha": "Махаланобис",
        "knn": "kNN (ближайшие режимы)", "iforest": "изолирующий лес", "ens": "разброс ансамбля (5 моделей)",
        "width": "ширина квантильного интервала", "width_adj": "ширина с поправкой на уровень"}
COL = {"range": P.GRAY, "pca": P.BLUE, "maha": P.VIOLET, "knn": P.AQUA, "iforest": P.MAGENTA, "ens": P.ORANGE,
       "width": P.RED, "width_adj": "#b5179e"}

# ---------- 1. оценки на тесте
scorers = {k: DomainScorer(k).fit(Z[tr]) for k in KINDS}
S = {k: scorers[k].score(Z[te]) for k in KINDS}
models, err, S_unc = {}, {}, {}
for key in ("A", "D"):
    ens = ctx.fit(key, n_seeds=5)
    X = ctx.X[key].iloc[te]
    per = np.stack([m.predict(X) for m in ens.models])
    pred = per.mean(0)
    err[key] = np.abs(y[te] - pred)
    bands = cqr_bands(ctx, key, ALPHA)
    assert np.array_equal(bands["pos"], te[-len(bands["pos"]):]) or len(bands["pos"]) == len(te)
    S_unc[key] = {"ens": per.std(0), "width": np.full(len(te), np.nan)}
    off = len(te) - len(bands["pos"])
    S_unc[key]["width"][off:] = bands["q_hi"] - bands["q_lo"]
    models[key] = (pred, bands, off)
    # ширина с поправкой на уровень: вычитаем «при таком прогнозе интервал всегда шире».
    # Линейная связь ширины с прогнозом подбирается на калибровочных часах; на тесте ничего не подстраивается.
    wid_all = bands["q_hi_all"] - bands["q_lo_all"]
    pred_all = ens.predict(ctx.X[key].iloc[bands["comb"]])
    n_cal = bands["n_cal"]
    coef = np.polyfit(pred_all[:n_cal], wid_all[:n_cal], 1)
    S_unc[key]["width_adj"] = np.full(len(te), np.nan)
    S_unc[key]["width_adj"][off:] = wid_all[n_cal:] - np.polyval(coef, pred_all[n_cal:])

rows = []
for key in ("A", "D"):
    pred, bands, off = models[key]
    e = err[key]
    big = e > np.percentile(e, 80)
    for k in (*KINDS, "ens", "width", "width_adj"):
        s = S[k] if k in S else S_unc[key][k]
        ok = np.isfinite(s)
        rows.append({"model": key, "score": NAME[k], "spearman_with_abs_error": spearmanr(s[ok], e[ok]).statistic,
                     "auroc_top20pct_errors": roc_auc_score(big[ok], s[ok])})
tab1 = pd.DataFrame(rows)
tab1.round(3).to_csv(RESULTS / "applicability_ranking.csv", index=False)
print(tab1.round(3).to_string(index=False))

# ---------- 2. кривая «риск - охват»
KEEP = (1.0, 0.9, 0.8, 0.7, 0.5)


def risk_at(score, e, keep):
    ok = np.isfinite(score)
    s, ee = score[ok], e[ok]
    thr = np.quantile(s, keep)
    return ee[s <= thr].mean()


rc_rows, curves = [], {}
grid = np.linspace(0.3, 1.0, 36)
for key in ("A", "D"):
    e = err[key]
    sc = {k: (S[k] if k in S else S_unc[key][k]) for k in (*KINDS, "ens", "width", "width_adj")}
    sc["оракул"] = e
    for k, s in sc.items():
        curves[(key, k)] = [risk_at(s, e, g) for g in grid]
        if k in ("range", "оракул") or True:
            for g in KEEP:
                rc_rows.append({"model": key, "score": NAME.get(k, k), "keep": g, "MAE_kept": risk_at(s, e, g)})
    # доверительный интервал разности MAE (80 % лучших часов по лучшей оценке минус все часы)
    best = max((k for k in (*KINDS, "ens", "width", "width_adj")), key=lambda k: -risk_at(sc[k], e, 0.8))
    s = sc[best]
    ok = np.isfinite(s)
    ee, ss = e[ok], s[ok]

    def stat(i, ee=ee, ss=ss):
        return ee[i][ss[i] <= np.quantile(ss[i], 0.8)].mean() - ee[i].mean()
    boot = block_bootstrap(stat, len(ee), 24, 1000, SEED)
    print(f"модель {key}: лучшая оценка по MAE при охвате 80 % - {NAME[best]}: "
          f"{stat(np.arange(len(ee))):.3f} [{np.percentile(boot, 2.5):.3f}; {np.percentile(boot, 97.5):.3f}]")
    rc_rows.append({"model": key, "score": "лучшая оценка: " + NAME[best], "keep": "0.8-all",
                    "MAE_kept": stat(np.arange(len(ee))), "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5)})
rc = pd.DataFrame(rc_rows)
rc.round(4).to_csv(RESULTS / "applicability_risk_coverage.csv", index=False)
print(rc[rc.keep.isin([1.0, 0.8])].round(3).to_string(index=False))

# покрытие интервалов в оставленных часах
cov_rows = []
for key in ("A", "D"):
    pred, bands, off = models[key]
    yt = y[bands["pos"]]
    inside = (yt >= bands["lo"]) & (yt <= bands["hi"])
    for k in ("pca", "maha", "knn"):
        s = S[k][off:]
        for g in (0.9, 0.8, 0.5):
            m = s <= np.quantile(s, g)
            cov_rows.append({"model": key, "score": NAME[k], "keep": g, "coverage_kept": inside[m].mean(),
                             "coverage_dropped": inside[~m].mean(), "width_kept": (bands["hi"] - bands["lo"])[m].mean()})
pd.DataFrame(cov_rows).round(3).to_csv(RESULTS / "applicability_coverage.csv", index=False)
print(pd.DataFrame(cov_rows).round(3).to_string(index=False))

# цена отказа: не выбрасываем ли мы заодно самые опасные часы (высокий SiO2)?
THR = 3.0
cost_rows = []
for key in ("A", "D"):
    pred, bands, off = models[key]
    yt, pt = y[bands["pos"]], pred[off:]
    for wname in ("width", "width_adj"):
        w = S_unc[key][wname][off:]
        for g in (0.9, 0.8, 0.5):
            kept = w <= np.quantile(w, g)
            cost_rows.append({"model": key, "score": NAME[wname], "keep": g,
                              "share_high_among_kept": (yt[kept] > THR).mean(),
                              "share_high_among_dropped": (yt[~kept] > THR).mean(), "share_high_all": (yt > THR).mean(),
                              "mean_prediction_kept": pt[kept].mean(), "mean_prediction_dropped": pt[~kept].mean(),
                              "spearman_score_vs_prediction": spearmanr(w, pt).statistic,
                              "MAE_kept": np.abs(yt - pt)[kept].mean(), "MAE_dropped": np.abs(yt - pt)[~kept].mean()})
cost = pd.DataFrame(cost_rows)
cost.round(3).to_csv(RESULTS / "applicability_cost.csv", index=False)
print(cost.round(3).to_string(index=False))

# ---------- 3. незнакомые сочетания: естественные (тест) и искусственные (химеры)
oof = {k: blocked_oof_scores(k, Z[tr]) for k in ("pca", "maha", "knn")}
thr95 = {k: np.nanpercentile(oof[k], 95) for k in oof}
in_range = S["range"] == 0
nat_rows = []
pred, bands, off = models["A"]
for k in ("pca", "maha", "knn"):
    flag = S[k] > thr95[k]
    nat_rows.append({"score": NAME[k], "threshold_oof95": thr95[k], "share_flagged_test": flag.mean(),
                     "share_flagged_among_in_range": flag[in_range].mean(),
                     "n_in_range_flagged": int((flag & in_range).sum()),
                     "MAE_A_flagged_in_range": err["A"][flag & in_range].mean() if (flag & in_range).any() else np.nan,
                     "MAE_A_not_flagged": err["A"][~flag].mean(), "MAE_D_flagged_in_range": err["D"][flag & in_range].mean() if (flag & in_range).any() else np.nan,
                     "MAE_D_not_flagged": err["D"][~flag].mean()})
nat = pd.DataFrame(nat_rows)
nat.round(3).to_csv(RESULTS / "applicability_natural.csv", index=False)
print(nat.round(3).to_string(index=False))

# Честный тест на «химерах»: каждая проверка изымает ДВА далёких друг от друга блока обучающего периода.
# Оценщик обучается на остальных данных. «Настоящие» часы - сами изъятые блоки; «химеры» собраны из
# групп датчиков тех же изъятых блоков, но взятых из разных часов. И те и другие для оценщика новы;
# отличие одно: у химер порвана связь между группами датчиков.
rng = np.random.default_rng(SEED)
col = {v: i for i, v in enumerate(PROCESS)}
grp_idx = [[col[v] for v in vs] for vs in GROUPS.values()]
NB, GUARD, PER_FOLD = 10, 48, 400
edges = np.linspace(0, len(tr), NB + 1).astype(int)
blocks = [np.arange(a, b) for a, b in zip(edges[:-1], edges[1:])]
ZT = Z[tr]
ch_rows, ch_scores = [], {}
for n_sw, label in ((1, "1 группа из другого часа"), (2, "2 группы"), (3, "3 группы")):
    real_s = {k: [] for k in KINDS}; ch_s = {k: [] for k in KINDS}; in_rng = []
    for b in range(NB // 2):
        held = np.r_[blocks[b], blocks[b + NB // 2]]
        lo1, hi1 = blocks[b][0] - GUARD, blocks[b][-1] + GUARD
        lo2, hi2 = blocks[b + NB // 2][0] - GUARD, blocks[b + NB // 2][-1] + GUARD
        fit = np.array([i for i in range(len(tr)) if not (lo1 <= i <= hi1 or lo2 <= i <= hi2)])
        C = np.empty((PER_FOLD, Z.shape[1]))
        for r in range(PER_FOLD):
            base = rng.choice(held)
            C[r] = ZT[base]
            for g in rng.choice(len(grp_idx), n_sw, replace=False):
                C[r, grp_idx[g]] = ZT[rng.choice(held), grp_idx[g]]
        for k in KINDS:
            sc = DomainScorer(k).fit(ZT[fit])
            real_s[k].append(sc.score(ZT[held])); ch_s[k].append(sc.score(C))
        in_rng.append((DomainScorer("range").fit(ZT[fit]).score(C) == 0).mean())
    for k in KINDS:
        r_, c_ = np.concatenate(real_s[k]), np.concatenate(ch_s[k])
        auc = roc_auc_score(np.r_[np.zeros(len(r_)), np.ones(len(c_))], np.r_[r_, c_])
        ch_rows.append({"chimera": label, "score": NAME[k], "auroc": auc,
                        "detected_at_5pct_false_alarm": (c_ > np.percentile(r_, 95)).mean(),
                        "share_chimeras_all_sensors_in_range": float(np.mean(in_rng))})
ch = pd.DataFrame(ch_rows)
ch.round(3).to_csv(RESULTS / "applicability_chimeras.csv", index=False)
print(ch.round(3).to_string(index=False))

# ---------- рисунки
fig, axs = plt.subplots(1, 3, figsize=(11.4, 3.7), gridspec_kw={"width_ratios": [1, 1, 1.15]})
for ax, key in zip(axs[:2], ("A", "D")):
    for k in ("range", "pca", "maha", "knn", "ens", "width", "width_adj"):
        ax.plot(grid, curves[(key, k)], color=COL[k], lw=1.3, label=NAME[k] if key == "A" else None)
    ax.plot(grid, curves[(key, "оракул")], color=P.INK, lw=1.0, ls=":", label="идеальный отбор (по факту)" if key == "A" else None)
    ax.axhline(curves[(key, "range")][-1], color=P.MUTE, lw=0.8)
    ax.set_title(f"Модель {key}"); ax.set_xlabel("доля часов, по которым выдаём прогноз"); ax.invert_xaxis()
axs[0].set_ylabel("MAE выданных прогнозов, % SiO₂")
ax = axs[2]
sub = ch[ch.chimera == "3 группы"].copy()
y_ = np.arange(len(sub))
ax.barh(y_, sub.auroc, color=[COL[[k for k in NAME if NAME[k] == s][0]] for s in sub.score], height=0.55)
ax.set_yticks(y_); ax.set_yticklabels(sub.score, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0.4, 1.0)
for i, v in enumerate(sub.auroc):
    ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=8)
ax.axvline(0.5, color=P.MUTE, lw=0.8); ax.set_xlabel("AUROC: настоящий час или «химера»"); ax.set_title("Сочетания, которых не было")
ax.grid(axis="y", visible=False)
fig.suptitle("Рисунок 18. Область применимости: отказ от сомнительных прогнозов и поиск незнакомых сочетаний", x=0.01, ha="left", fontsize=11)
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.36, -0.01))
fig.tight_layout(rect=[0, 0.1, 1, 0.95])
P.save(fig, "fig18_applicability")
