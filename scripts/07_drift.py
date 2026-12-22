"""Обнаружение дрейфа.

Часть 1. Реальный рабочий период (calib + test): как меняются статистики дрейфа и ошибка
         замороженной модели; пороги берутся из недельных окон внутри обучающего периода.
Часть 2. Валидация детекторов: в датчики тестового периода вносится сдвиг известной
         величины в известный момент; смотрим долю обнаружений, задержку и ложные срабатывания.
"""
import json

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fss import drift as D
from fss import plotting as P
from fss.config import ALIGN_DELTA, LAB_DELAY, RESULTS, SEED, SPLIT_FRACS
from fss.data import PROCESS, TARGET, load_hourly, realign
from fss.features import FeatureConfig, build_features, valid_rows
from fss.models import GBMEnsemble
from fss.splits import chrono_split

P.setup()
L, WIN = LAB_DELAY, 168
h = realign(load_hourly(), ALIGN_DELTA)
y = h[TARGET].to_numpy()
valid = valid_rows(h).to_numpy()
sp = chrono_split(h.index, valid, SPLIT_FRACS)
tuned = json.loads((RESULTS / "tuned_params.json").read_text())
MEANS = [f"{v}_mean" for v in PROCESS]
cfgs = {"A": FeatureConfig(lab_delay=L, use_ar=False, use_feed_lab=False),
        "D": FeatureConfig(lab_delay=L, use_ar=True, use_feed_lab=True)}

# замороженные модели (обучены на train)
models = {k: GBMEnsemble(tuned[k]["gbm"], n_seeds=3).fit(build_features(h, cfgs[k])[sp.train], y[sp.train]) for k in cfgs}


def predict_all(hh, key):
    X = build_features(hh, cfgs[key])
    p = np.full(len(hh), np.nan)
    p[valid] = models[key].predict(X[valid])
    return p


pred = {k: predict_all(h, k) for k in cfgs}
ref = h.loc[sp.train, MEANS]
op_idx = np.flatnonzero(sp.calib | sp.test)
op_hours = h.index[op_idx]
Xop = h[MEANS]

# ---------------- нулевая картина: недельные окна внутри train
max_psi = lambda r, c: float(D.psi_table(r, c).max())            # noqa: E731
mean_psi = lambda r, c: float(D.psi_table(r, c).mean())          # noqa: E731
null_maxpsi = D.weekly_null(ref, max_psi, n=40, seed=SEED)
null_meanpsi = D.weekly_null(ref, mean_psi, n=40, seed=SEED)
null_auc = D.weekly_null(ref, lambda r, c: D.domain_auc(r, c, seed=SEED), n=30, seed=SEED)
thr = {"max_psi": float(np.percentile(null_maxpsi, 95)), "mean_psi": float(np.percentile(null_meanpsi, 95)),
       "auc": float(np.percentile(null_auc, 95))}
(RESULTS / "drift_thresholds.json").write_text(json.dumps(thr))
print("пороги (95-й процентиль нуля):", {k: round(v, 3) for k, v in thr.items()})
print("нуль AUC: медиана %.3f, 5-95%%: %.3f-%.3f" % (np.median(null_auc), *np.percentile(null_auc, [5, 95])))

# ---------------- часть 1: ежесуточная оценка на реальном рабочем периоде
rows = []
for end in range(WIN, len(op_idx), 24):
    pos = op_idx[end - WIN:end]
    cur = Xop.iloc[pos]
    pt = D.psi_table(ref, cur)
    r = {"time": h.index[pos[-1]], "max_psi": pt.max(), "mean_psi": pt.mean(), "share_psi_gt_025": (pt > 0.25).mean(),
         "top_feature": pt.idxmax(), "auc": D.domain_auc(ref, cur, seed=SEED)}
    for k in cfgs:
        r[f"mae_{k}"] = float(np.mean(np.abs(y[pos] - pred[k][pos])))
    rows.append(r)
real = pd.DataFrame(rows)
real.to_csv(RESULTS / "drift_real.csv", index=False)
sp_a = spearmanr(real.auc, real.mae_A)
sp_p = spearmanr(real.mean_psi, real.mae_A)
sp_d = spearmanr(real.auc, real.mae_D)
print(f"Spearman(AUC, MAE_A) = {sp_a.statistic:.2f} (p={sp_a.pvalue:.3f}); (mean PSI, MAE_A) = {sp_p.statistic:.2f}; (AUC, MAE_D) = {sp_d.statistic:.2f}")
print(real[["time", "max_psi", "mean_psi", "auc", "top_feature", "mae_A", "mae_D"]].iloc[::7].to_string(index=False))

# ---------------- часть 2: искусственный дрейф
# Известный сдвиг (в SD датчика по обучающему периоду) в известный час. Естественная нестационарность
# тоже вызывает срабатывания, поэтому засчитываем только "атрибутируемые" обнаружения: детектор
# сработал на данных со сдвигом и НЕ сработал на тех же данных без сдвига (для PH: не позже
# чем за 24 ч до естественной тревоги). Так мерим именно чувствительность к внесённому сдвигу.
sd_train = ref.std()
scen = [(v, k) for v in ("ph", "amina", "level4", "air1") for k in (1.0, 2.0, 3.0)]
onsets = pd.to_datetime(["2017-07-20", "2017-07-27", "2017-08-03", "2017-08-10", "2017-08-17", "2017-08-24"])
H_DAYS = 10

ref_err = {k: np.abs(y - pred[k])[sp.calib] for k in cfgs}
ph_cfg = {}
for k in cfgs:
    z = D.standardized_error(ref_err[k], ref_err[k])
    m, mn, mx = 0.0, 0.0, 0.0
    for v in z:
        m += v - 0.25; mn = min(mn, m); mx = max(mx, m - mn)
    ph_cfg[k] = {"lam": mx, "mu": ref_err[k].mean(), "sd": ref_err[k].std()}   # без тревог на калибровке
print("порог PH (λ, в σ·часах):", {k: round(v["lam"], 1) for k, v in ph_cfg.items()})


def ph_first_alarm(err_stream, k, start_pos):
    """Первый час тревоги Page-Hinkley; ошибка за час s известна в час s + L."""
    ph = D.PageHinkley(delta=0.25, lam=ph_cfg[k]["lam"])
    for s_ in start_pos:
        if ph.update((err_stream[s_] - ph_cfg[k]["mu"]) / ph_cfg[k]["sd"]):
            return s_ + L
    return None


def input_scores(hh, t0):
    out = []
    for d in range(1, H_DAYS + 1):
        te = t0 + pd.Timedelta(days=d)
        win = hh.loc[te - pd.Timedelta(hours=WIN - 1): te, MEANS]
        out.append((D.psi_table(ref, win).max(), D.domain_auc(ref, win, seed=SEED)))
    return np.array(out)


clean_cache = {t0: input_scores(h, t0) for t0 in onsets}
res = []
for (var, k_sd) in scen:
    for t0 in onsets:
        hh = h.copy()
        post = hh.index >= t0
        for suf in ("mean", "last"):
            hh.loc[post, f"{var}_{suf}"] += k_sd * sd_train[f"{var}_mean"]
        c_sc, i_sc = clean_cache[t0], input_scores(hh, t0)
        pos_t0 = int(np.flatnonzero(h.index == t0)[0])
        start = np.arange(pos_t0 - WIN, pos_t0 + 24 * H_DAYS)
        start = start[valid[start]]
        row = {"var": var, "k_sd": k_sd, "onset": t0}
        for j, (name, th) in enumerate((("psi", thr["max_psi"]), ("auc", thr["auc"]))):
            inj_a, cl_a = i_sc[:, j] > th, c_sc[:, j] > th
            attributable = inj_a & ~cl_a
            row[f"{name}_detect_day"] = float(np.argmax(attributable) + 1) if attributable.any() else np.nan
            row[f"{name}_score_shift"] = float(np.mean(i_sc[:, j] - c_sc[:, j]))
        post_pos = start[start >= pos_t0]
        for k in cfgs:
            p_inj = predict_all(hh, k)
            # вредит ли сдвиг модели: MAE на горизонте после начала сдвига, со сдвигом минус без
            row[f"dmae_{k}"] = float(np.mean(np.abs(y - p_inj)[post_pos]) - np.mean(np.abs(y - pred[k])[post_pos]))
            fa_c = ph_first_alarm(np.abs(y - pred[k]), k, start)
            fa_i = ph_first_alarm(np.abs(y - p_inj), k, start)
            ok = fa_i is not None and fa_i >= pos_t0 and (fa_c is None or fa_i <= fa_c - 24)
            row[f"ph{k}_detect_h"] = (fa_i - pos_t0) if ok else np.nan
            row[f"ph{k}_natural_alarm"] = float(fa_c is not None and fa_c >= pos_t0)
        res.append(row)
    print(var, k_sd, "готово", flush=True)
inj = pd.DataFrame(res)
inj.to_csv(RESULTS / "drift_injection.csv", index=False)


def summ(g):
    return pd.Series({
        "PSI: доля обнаружений": g.psi_detect_day.notna().mean(), "PSI: сутки (медиана)": g.psi_detect_day.median(),
        "AUC: доля обнаружений": g.auc_detect_day.notna().mean(), "AUC: сутки (медиана)": g.auc_detect_day.median(),
        "PH(A): доля обнаружений": g.phA_detect_h.notna().mean(), "PH(A): часы (медиана)": g.phA_detect_h.median(),
        "PH(D): доля обнаружений": g.phD_detect_h.notna().mean(), "PH(D): часы (медиана)": g.phD_detect_h.median(),
        "вред модели A, ΔMAE": g.dmae_A.mean(), "вред модели D, ΔMAE": g.dmae_D.mean()})


sm = inj.groupby(["var", "k_sd"]).apply(summ, include_groups=False)
sm.round(2).to_csv(RESULTS / "drift_injection_summary.csv")
nat = inj.drop_duplicates("onset")[["onset", "phA_natural_alarm", "phD_natural_alarm"]]
print("естественные тревоги PH на чистых данных (доля окон):", nat[["phA_natural_alarm", "phD_natural_alarm"]].mean().round(2).to_dict())
print(sm.round(2).T.to_string())

# ---------------- рисунки
fig, axs = plt.subplots(3, 1, figsize=(8.6, 7.6), sharex=True)
axs[0].plot(real.time, real.mean_psi, color=P.BLUE, label="средний PSI по 19 датчикам")
axs[0].axhline(thr["mean_psi"], color=P.MUTE, ls=":", lw=1)
axs[0].set_title("Средний PSI: окно 7 суток против обучающего периода (пунктир — порог из недельных окон train)")
axs[1].plot(real.time, real.auc, color=P.VIOLET)
axs[1].axhline(thr["auc"], color=P.MUTE, ls=":", lw=1)
axs[1].set_title("Классификатор «эталон или сейчас», AUC (0.5 — различий нет)")
axs[2].plot(real.time, real.mae_A, color=P.ORANGE, label="модель A")
axs[2].plot(real.time, real.mae_D, color=P.BLUE, label="модель D")
P.label_end(axs[2], real.time.iloc[-1], real.mae_A.iloc[-1], "A", P.ORANGE)
P.label_end(axs[2], real.time.iloc[-1], real.mae_D.iloc[-1], "D", P.BLUE)
axs[2].set_title("MAE замороженных моделей в том же окне, % SiO₂")
cut = pd.Timestamp(sp.test.nonzero()[0][0] and h.index[sp.test][0])
for a in axs:
    a.axvline(cut, color=P.GRAY, lw=0.9)
axs[0].text(cut, axs[0].get_ylim()[1], " test →", va="top", fontsize=8.5, color=P.MUTE)
axs[2].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
fig.suptitle("Рисунок 12. Дрейф входов и ошибка замороженной модели в рабочем периоде", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig12_drift_real")
