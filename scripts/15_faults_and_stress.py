"""Что происходит с виртуальным датчиком, когда эксплуатация идёт не по плану.

Часть 1. Возраст последнего лабораторного результата. Модель D обучена при L = 2 ч. Если лаборатория
        задерживается (или молчит), модель получает «устаревшие» лабораторные признаки. Когда выгоднее
        перейти на модель A (только датчики)? Как ведёт себя интервал?
Часть 2. Неисправности датчика: пропажа показаний (NaN), «залипание» (значение стоит, std = 0),
        смещение на 2 SD. Как растёт ошибка и кто это замечает: простая проверка качества данных,
        проверка диапазона, оценка области применимости.
Часть 3. Стресс-тест: тестовый период проигрывается с набором неисправностей сразу; сравниваются
        «наивная» работа (всегда модель D) и «управляемая» (переход на A по возрасту лаборатории,
        отказ от прогноза при подозрении на неисправный датчик).
Модель и интервалы фиксированы (обучены на train/calib), чтобы изолировать эффект самих неисправностей.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fss import plotting as P
from fss.config import ALPHA, RESULTS, SEED
from fss.context import CFG, load_context
from fss.conformal import conformal_quantile
from fss.data import PROCESS
from fss.domain import DomainScorer, blocked_oof_scores
from fss.features import FeatureConfig, build_features
from fss.metrics import mae

P.setup()
ctx = load_context()
h, y, L = ctx.h, ctx.y, ctx.L
te, ca, tr = ctx.pos("test"), ctx.pos("calib"), ctx.pos("train")
ensA, ensD = ctx.fit("A", n_seeds=3), ctx.fit("D", n_seeds=3)
XA, XD = ctx.X["A"], ctx.X["D"]
qA = conformal_quantile(np.abs(y[ca] - ensA.predict(XA.iloc[ca])), ALPHA)
qD = conformal_quantile(np.abs(y[ca] - ensD.predict(XD.iloc[ca])), ALPHA)
pA_clean, pD_clean = ensA.predict(XA.iloc[te]), ensD.predict(XD.iloc[te])
print(f"половина ширины интервала по калибровке: A ±{qA:.2f}, D ±{qD:.2f}; MAE теста A {mae(y[te], pA_clean):.3f}, D {mae(y[te], pD_clean):.3f}")


def cov(yy, p, q):
    return float(np.mean(np.abs(yy - p) <= q))


# =========================== Часть 1: возраст лабораторного результата ===========================
AGES = (2, 4, 6, 8, 12, 24, 48, 72, 168)
rows = []
for a in AGES:
    Xs = build_features(h, FeatureConfig(lab_delay=a, use_ar=True, use_feed_lab=True))
    Xs.columns = XD.columns                                     # те же «слоты»: «последнее известное значение» и т. д.
    p_stale = ensD.predict(Xs.iloc[te])
    ens_re = ctx.fit("D", X=Xs, n_seeds=3, rows=np.intersect1d(tr, np.flatnonzero(Xs.notna().all(axis=1).to_numpy())))
    p_re = ens_re.predict(Xs.iloc[te])
    pers = np.r_[[np.nan] * a, y[:-a]][te]
    rows.append({"lab_age_h": a, "MAE_stale_D": mae(y[te], p_stale), "cov_stale_D_fixed_interval": cov(y[te], p_stale, qD),
                 "MAE_D_retrained_for_age": mae(y[te], p_re), "MAE_persistence": float(np.nanmean(np.abs(y[te] - pers))),
                 "MAE_A": mae(y[te], pA_clean), "cov_A": cov(y[te], pA_clean, qA)})
age = pd.DataFrame(rows)
age.round(3).to_csv(RESULTS / "faults_lab_age.csv", index=False)
print(age.round(3).to_string(index=False))

# =========================== Часть 2: неисправности датчика ===========================
VARIABLE = [v for v in PROCESS if v not in ("air4", "air5")]    # у air4/air5 std = 0 бывает и в норме (уставка)
SD = {v: h[f"{v}_mean"].iloc[tr].std() for v in PROCESS}
Z = ctx.sensors.to_numpy()
sc = {k: DomainScorer(k).fit(Z[tr]) for k in ("range", "maha", "pca")}
thr = {k: np.nanpercentile(blocked_oof_scores(k, Z[tr]), 95) for k in ("maha", "pca")}


def corrupt(h, v, kind, s, e):
    hm = h.copy()
    rows = hm.index[s:e]
    mcol, scol, lcol = f"{v}_mean", f"{v}_std", f"{v}_last"
    if kind == "пропажа":
        hm.loc[rows, [mcol, scol, lcol]] = np.nan
    elif kind == "залипание":
        val = h[mcol].iloc[s - 1]
        hm.loc[rows, [mcol, lcol]] = val; hm.loc[rows, scol] = 0.0
    elif kind == "смещение +2 SD":
        hm.loc[rows, [mcol, lcol]] = hm.loc[rows, [mcol, lcol]] + 2 * SD[v]
    return hm


def dq_flag(hm, rows, sensors=None):
    """Простая проверка качества: пропуск или нулевой разброс у датчика, который в норме не стоит."""
    m = hm.iloc[rows]
    sens = PROCESS if sensors is None else sensors
    miss = m[[f"{v}_mean" for v in sens]].isna().any(axis=1).to_numpy()
    stuck = (m[[f"{v}_std" for v in sens if v in VARIABLE]] == 0).any(axis=1).to_numpy()
    return miss | stuck


base_flag = dq_flag(h, te).mean()
print(f"проверка качества на чистом тесте срабатывает в {base_flag:.1%} часов")
DUR = 48
onsets = [te[0] + int((k + 0.5) * len(te) / 6) for k in range(6)]
frows = []
for v in ("amina", "level5"):
    for kind in ("пропажа", "залипание", "смещение +2 SD"):
        dA, dD, f_dq, f_rng, f_mh, f_pca = [], [], [], [], [], []
        for s in onsets:
            e = s + DUR
            hm = corrupt(h, v, kind, s, e)
            w = np.arange(s, e)
            pa = ensA.predict(build_features(hm, CFG["A"]).iloc[w]); pd_ = ensD.predict(build_features(hm, CFG["D"]).iloc[w])
            dA.append(np.abs(y[w] - pa).mean() - np.abs(y[w] - pA_clean[w - te[0]]).mean())
            dD.append(np.abs(y[w] - pd_).mean() - np.abs(y[w] - pD_clean[w - te[0]]).mean())
            Zm = hm[[f"{u}_mean" for u in PROCESS]].to_numpy()[w]
            nan_rows = np.isnan(Zm).any(1)
            Zm_f = np.where(np.isnan(Zm), Z[w], Zm)           # NaN в оценщик не передаём: этот случай ловит проверка качества
            f_dq.append(dq_flag(hm, w).mean())
            f_rng.append(((sc["range"].score(Zm_f) > 0) & ~nan_rows).mean())
            f_mh.append(((sc["maha"].score(Zm_f) > thr["maha"]) & ~nan_rows).mean())
            f_pca.append(((sc["pca"].score(Zm_f) > thr["pca"]) & ~nan_rows).mean())
        frows.append({"sensor": v, "fault": kind, "dMAE_A": np.mean(dA), "dMAE_D": np.mean(dD),
                      "flag_quality_check": np.mean(f_dq), "flag_range": np.mean(f_rng), "flag_mahalanobis": np.mean(f_mh),
                      "flag_pca": np.mean(f_pca)})
fault = pd.DataFrame(frows)
fault.round(3).to_csv(RESULTS / "faults_sensor.csv", index=False)
print(fault.round(3).to_string(index=False))

# =========================== Часть 3: стресс-тест ===========================
# Порог перехода на A выводим из части 1: наибольший возраст, при котором D с устаревшей лабораторией ещё лучше A.
better = age[age.MAE_stale_D < age.MAE_A]
AGE_MAX = int(better.lab_age_h.max())
CRITICAL = ["starch", "amina"]          # группа реагентов: перестановка этих признаков сильнее всего портит модель A (см. SHAP)
print(f"переход на A при возрасте лаборатории > {AGE_MAX} ч")
n = len(te)
lab_cols = [c for c in XD.columns if c.startswith(("y_lag", "y_rm")) or c.endswith(("_lab",)) or c == "feed_age"]
X12 = build_features(h, FeatureConfig(lab_delay=12, use_ar=True, use_feed_lab=True)); X12.columns = XD.columns
yt = y[te]
NAMES = ["лаборатория молчит 72 ч", "лаборатория запаздывает до 12 ч (7 сут)", "амин «залип» 48 ч", "датчик уровня 5 пропал 24 ч"]
DURS = [72, 168, 48, 24]
cache = {}


def corrupted_features(v, kind, gl):
    key = (v, kind, gl[0])
    if key not in cache:
        hm = corrupt(h, v, kind, gl[0], gl[-1] + 1)
        cache[key] = (build_features(hm, CFG["A"]).iloc[gl].to_numpy(), build_features(hm, CFG["D"]).iloc[gl].to_numpy(), hm)
    return cache[key]


def stress(seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(4)                              # какое окно в какой четверти теста
    XA_s, XD_s = XA.copy(), XD.copy()
    age_known = np.full(n, float(L)); crit = np.zeros(n, bool); warn = np.zeros(n, bool)
    mask = [np.zeros(n, bool) for _ in range(4)]
    for q, w in enumerate(order):
        lo = q * n // 4
        s0 = lo + int(rng.integers(0, n // 4 - DURS[w]))
        sl = np.arange(s0, s0 + DURS[w]); gl = te[sl]; mask[w][sl] = True
        if w == 0:
            XD_s.iloc[gl, [XD.columns.get_loc(c) for c in lab_cols]] = XD.iloc[gl[0]][lab_cols].to_numpy()
            age_known[sl] = L + np.arange(DURS[w])
        elif w == 1:
            XD_s.iloc[gl] = X12.iloc[gl].to_numpy(); age_known[sl] = 12
        else:
            v, kind = ("amina", "залипание") if w == 2 else ("level5", "пропажа")
            fa, fd, hm = corrupted_features(v, kind, gl)
            XA_s.iloc[gl] = fa; XD_s.iloc[gl] = fd
            (crit if v in CRITICAL else warn)[sl] = dq_flag(hm, gl, [v])
    pA, pD = ensA.predict(XA_s.iloc[te]), ensD.predict(XD_s.iloc[te])
    use_A = age_known > AGE_MAX
    mp, mq = np.where(use_A, pA, pD), np.where(use_A, qA, qD)
    served = ~(crit & use_A)             # неисправные реагенты: отказ в режиме A, предупреждение в режиме D (лаборатория страхует)
    return dict(mask=mask, pD=pD, mp=mp, mq=mq, served=served, warn=warn, order=order, pA=pA)


REPS = 20
acc = {k: [] for k in NAMES + ["все пострадавшие часы", "весь тест"]}
first = None
for r in range(REPS):
    S = stress(SEED + r)
    first = first or S
    allm = np.any(S["mask"], axis=0)
    for k, m in zip(NAMES + ["все пострадавшие часы", "весь тест"], S["mask"] + [allm, np.ones(n, bool)]):
        sv = m & S["served"]
        acc[k].append({"hours": int(m.sum()), "MAE_naive_D": np.abs(yt - S["pD"])[m].mean(), "cov_naive_D": cov(yt[m], S["pD"][m], qD),
                       "MAE_clean_D": np.abs(yt - pD_clean)[m].mean(),
                       "MAE_managed": np.abs(yt - S["mp"])[sv].mean() if sv.any() else np.nan,
                       "cov_managed": cov(yt[sv], S["mp"][sv], S["mq"][sv]) if sv.any() else np.nan,
                       "abstained_share": float((m & ~S["served"]).sum() / m.sum()),
                       "MAE_naive_on_served_hours": np.abs(yt - S["pD"])[sv].mean() if sv.any() else np.nan})
srows = []
for k, v in acc.items():
    d = pd.DataFrame(v)
    srows.append({"window": k, "hours": int(d.hours.iloc[0]), **{c: d[c].mean() for c in d.columns if c != "hours"},
                  "MAE_naive_sd": d.MAE_naive_D.std(), "MAE_managed_sd": d.MAE_managed.std()})
stress_tab = pd.DataFrame(srows)
stress_tab.round(3).to_csv(RESULTS / "faults_stress.csv", index=False)
print(stress_tab.round(3).to_string(index=False))
S = first
managed_p = np.where(S["served"], S["mp"], np.nan)
W = {NAMES[i]: (int(np.flatnonzero(S["mask"][i])[0]), DURS[i]) for i in range(4)}
pD = S["pD"]; served = S["served"]

# =========================== рисунок ===========================
fig, axs = plt.subplots(1, 3, figsize=(12.2, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.5]})
ax = axs[0]
ax.plot(age.lab_age_h, age.MAE_stale_D, color=P.BLUE, marker="o", ms=3.5, label="D с устаревшей лабораторией")
ax.plot(age.lab_age_h, age.MAE_D_retrained_for_age, color=P.AQUA, marker="o", ms=3.5, label="D, обученная под этот возраст")
ax.plot(age.lab_age_h, age.MAE_persistence, color=P.GRAY, marker="o", ms=3.5, label="«последнее значение»")
ax.axhline(age.MAE_A.iloc[0], color=P.ORANGE, lw=1.4, label="A (только датчики)")
ax.set_xscale("log"); ax.set_xticks(AGES); ax.set_xticklabels(AGES, fontsize=8)
ax.set_xlabel("возраст лаб. результата, ч"); ax.set_ylabel("MAE на тесте, % SiO₂")
ax.set_title("Когда лаборатория стареет"); ax.legend(fontsize=7, loc="upper left")
ax = axs[1]
f2 = fault[fault.sensor == "amina"]
xx = np.arange(len(f2)); wd = 0.36
ax.bar(xx - wd / 2, f2.dMAE_A, wd, color=P.ORANGE, label="модель A"); ax.bar(xx + wd / 2, f2.dMAE_D, wd, color=P.BLUE, label="модель D")
ax.set_xticks(xx); ax.set_xticklabels([f.replace(" ", "\n") for f in f2.fault], fontsize=8); ax.axhline(0, color=P.MUTE, lw=0.8)
ax.set_ylim(-0.03, 0.3); ax.set_ylabel("рост MAE за 48 ч"); ax.set_title("Неисправный датчик амина"); ax.legend(fontsize=8, loc="upper left")
for i, r in enumerate(f2.itertuples()):
    ax.text(i, max(r.dMAE_A, r.dMAE_D) + 0.012, f"проверка\nкачества:\n{r.flag_quality_check:.0%}", ha="center", fontsize=6.8, color=P.MUTE)
ax = axs[2]
tt = np.arange(n)
ea, em = np.abs(yt - pD), np.abs(yt - managed_p)
rl = lambda e: pd.Series(e).rolling(24, min_periods=6).mean()   # noqa: E731
ax.plot(tt, rl(ea), color=P.RED, lw=1.2, label="наивно: всегда модель D")
ax.plot(tt, rl(em), color=P.BLUE, lw=1.2, label=f"управляемо: модель A при возрасте лаборатории > {AGE_MAX} ч")
ax.plot(tt, rl(np.abs(yt - pD_clean)), color=P.GRAY, lw=0.9, ls=":", label="D без неисправностей")
num = {nm: i + 1 for i, nm in enumerate(NAMES)}
for (name, (s0, d)), c in zip(W.items(), (P.VIOLET, P.VIOLET, P.ORANGE, P.AQUA)):
    ax.axvspan(s0, s0 + d, color=c, alpha=0.14, lw=0)
    ax.text(s0 + d / 2, 1.57, str(num[name]), ha="center", va="top", fontsize=9, color=c, fontweight="bold")
ax.set_ylim(0.2, 1.6); ax.set_xlabel("часы от начала теста"); ax.set_ylabel("MAE, скользящие 24 ч")
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1); ax.set_title("Стресс-тест: четыре неисправности в одном прогоне")
fig.text(0.62, 0.005, "Окна: 1 — лаборатория молчит 72 ч; 2 — запаздывает до 12 ч (7 сут); 3 — амин «залип» 48 ч; 4 — датчик уровня 5 пропал 24 ч",
         fontsize=7.5, color=P.MUTE, ha="center")
fig.suptitle("Рисунок 20. Работа вне расчётного режима: устаревшая лаборатория, неисправные датчики", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=[0, 0.03, 1, 0.95])
P.save(fig, "fig20_faults_stress")
