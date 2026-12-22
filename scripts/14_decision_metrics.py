"""Метрики, важные технологу: направление изменения, выход за границу, упреждение.

MAE и R² могут быть хорошими, пока датчик пропускает самое важное: рост SiO2 или выход за границу.
Поэтому дополнительно считаются:
  1. направление изменения относительно последнего известного лабораторного значения;
  2. точность величины изменения;
  3. обнаружение выхода за границу (порог 3 % SiO2 - иллюстрация, не заводская спецификация):
     доля пропусков и ложных тревог при пороге, выбранном на калибровочных данных
     (так, чтобы ложные тревоги составляли 10 % нормальных часов);
  4. обнаружение эпизодов (подряд идущих часов выше границы): сколько эпизодов поймано и с какой задержкой
     относительно начала. «Последнее лабораторное значение» узнаёт о выходе только через L часов.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from fss import plotting as P
from fss.config import RESULTS, SEED
from fss.context import load_context
from fss.metrics import block_bootstrap

P.setup()
ctx = load_context()
y, L = ctx.y, ctx.L
te, ca = ctx.pos("test"), ctx.pos("calib")
base = pd.read_parquet(RESULTS / "preds_baselines.parquet")
nn_a = pd.read_parquet(RESULTS / "preds_nn_LSTM_TCN.parquet")
nn_b = pd.read_parquet(RESULTS / "preds_nn_PatchTST.parquet")
M = {"Последнее лаб. значение": base["persistence"], "Бустинг A (датчики)": base["GBM_A"],
     "Бустинг D (датчики + лаб.)": base["GBM_D"], "LSTM A": nn_a["LSTM_A"], "TCN D": nn_a["TCN_D"]}
M = {k: v.to_numpy() for k, v in M.items()}
THR, BIG = 3.0, 0.3
last = np.r_[[np.nan] * L, y[:-L]]               # y_{t-L}: последнее известное лабораторное значение
prev = np.r_[[np.nan] * (L + 1), y[:-(L + 1)]]   # y_{t-L-1}

# ---------- 1-2. направление и величина изменения
d_true = y - last
rows = []
sel = te[np.abs(d_true[te]) >= BIG]
print(f"часов с изменением ≥ {BIG} п.п. к последнему лабораторному значению: {len(sel)} из {len(te)}")
for name, p in M.items():
    if name == "Последнее лab. значение":
        pass
    d_hat = p - last
    if name == "Последнее лаб. значение":
        rows.append({"model": name, "direction_acc": np.nan, "n": len(sel)})
        continue
    ok = np.sign(d_hat[sel]) == np.sign(d_true[sel])
    boot = block_bootstrap(lambda i: ok[i].mean(), len(sel), 24, 1000, SEED)
    rows.append({"model": name, "direction_acc": ok.mean(), "dir_lo": np.percentile(boot, 2.5), "dir_hi": np.percentile(boot, 97.5),
                 "n": len(sel), "spearman_delta": spearmanr(d_hat[te], d_true[te]).statistic,
                 "MAE_delta": np.abs(d_hat[te] - d_true[te]).mean(),
                 "slope_delta": np.polyfit(d_hat[te], d_true[te], 1)[0]})
mom = np.sign(last - prev)
rows.append({"model": "Инерция (знак последнего изменения)", "direction_acc": (mom[sel] == np.sign(d_true[sel])).mean(), "n": len(sel),
             "MAE_delta": np.abs(d_true[te]).mean()})
dire = pd.DataFrame(rows)
dire.round(3).to_csv(RESULTS / "decision_direction.csv", index=False)
print(dire.round(3).to_string(index=False))
print("MAE изменения при нулевом прогнозе изменения (= «последнее значение»):", np.abs(d_true[te]).mean().round(3))

# ---------- 3. выход за границу: порог выбираем на калибровке по ложным тревогам 10 %
yb = (y > THR)
res = []
alarm = {}
for name, p in M.items():
    s_c = p[ca]
    tau = np.quantile(s_c[~yb[ca]], 0.90)        # 10 % нормальных калибровочных часов выше порога
    a = p >= tau
    alarm[name] = (a, tau)
    t = te
    tp = (a[t] & yb[t]).sum(); fn = (~a[t] & yb[t]).sum(); fp = (a[t] & ~yb[t]).sum(); tn = (~a[t] & ~yb[t]).sum()
    res.append({"model": name, "auroc": roc_auc_score(yb[t], p[t]), "avg_precision": average_precision_score(yb[t], p[t]),
                "tau_calib_fpr10": tau, "recall_test": tp / (tp + fn), "miss_rate_test": fn / (tp + fn),
                "false_alarm_rate_test": fp / (fp + tn), "precision_test": tp / max(tp + fp, 1),
                "base_rate": yb[t].mean()})
ex = pd.DataFrame(res)
ex.round(3).to_csv(RESULTS / "decision_exceedance.csv", index=False)
print(ex.round(3).to_string(index=False))

# ---------- 4. эпизоды выхода за границу
def episodes(mask, gap=2, min_len=3):
    """Серии часов выше границы; разрывы до gap часов склеиваются, короче min_len - отбрасываются."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    out, s0, e0 = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - e0 <= gap + 1:
            e0 = i
        else:
            out.append((s0, e0)); s0 = e0 = i
    out.append((s0, e0))
    return [(a_, b_) for a_, b_ in out if b_ - a_ + 1 >= min_len]


# значения на тестовой сетке (непрерывно: тест идёт подряд)
assert np.all(np.diff(te) == 1)
yt = y[te]
eps = episodes(yt > THR)
print("эпизодов выше границы в тесте:", len(eps), [(b - a + 1) for a, b in eps])
rows = []
for name, (a_full, tau) in alarm.items():
    a = a_full[te]
    delays = []
    for s0, e0 in eps:
        hit = np.flatnonzero(a[s0:e0 + 1])
        if len(hit):
            delays.append(int(hit[0]))              # через сколько часов после начала эпизода прозвучала тревога
    near = np.zeros(len(te), bool)
    for s0, e0 in eps:
        near[max(s0 - 3, 0):e0 + 3] = True
    far = a & ~near                                  # тревоги вдали от любого эпизода
    runs = int(np.sum(far[1:] & ~far[:-1]) + far[0])
    dl = np.array(delays)
    rows.append({"model": name, "episodes": len(eps), "detected": len(delays), "share_detected": len(delays) / len(eps),
                 "median_delay_h": np.median(dl) if len(dl) else np.nan,
                 "share_alarm_in_first_hour": float((dl == 0).sum() / len(eps)),
                 "share_alarm_within_3h": float((dl <= 3).sum() / len(eps)),
                 "false_alarm_runs_per_week": runs / (len(te) / 168)})
epi = pd.DataFrame(rows)
epi.round(3).to_csv(RESULTS / "decision_episodes.csv", index=False)
print(epi.round(3).to_string(index=False))

# ---------- рисунок
fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.0), gridspec_kw={"width_ratios": [1.1, 1.1, 1.4]})
ax = axs[0]
d = dire.dropna(subset=["direction_acc"]).iloc[::-1]
colors = [P.MODEL_COLOR.get(m.split()[0].replace("Бустинг", "GBM"), P.GRAY) for m in d.model]
ax.barh(d.model, d.direction_acc, color=colors, height=0.55)
ax.axvline(0.5, color=P.MUTE, lw=0.8); ax.set_xlim(0.4, 0.8); ax.set_title("Направление изменения угадано верно")
ax.grid(axis="y", visible=False); ax.tick_params(axis="y", labelsize=8)
for i, v in enumerate(d.direction_acc):
    ax.text(v + 0.004, i, f"{v:.2f}", va="center", fontsize=8)
ax = axs[1]
e2 = ex.iloc[::-1]
ax.barh(e2.model, e2.miss_rate_test, color=P.RED, height=0.35, label="пропущено часов выше границы", align="edge")
ax.barh(e2.model, e2.false_alarm_rate_test, color=P.GRAY, height=-0.35, label="ложная тревога (доля нормальных часов)", align="edge")
ax.tick_params(axis="y", labelsize=8); ax.set_title("Пропуски и ложные тревоги"); ax.set_xlabel("доля часов (порог: 10 % ложных тревог на калибровке)")
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2)); ax.grid(axis="y", visible=False)
ax = axs[2]
t = np.arange(len(te))
sl = slice(0, 24 * 21)
ax.plot(t[sl], yt[sl], color=P.INK, lw=1.2, label="лаборатория (факт)")
ax.plot(t[sl], M["Бустинг D (датчики + лаб.)"][te][sl], color=P.BLUE, lw=1.1, label="бустинг D")
ax.plot(t[sl], M["Бустинг A (датчики)"][te][sl], color=P.ORANGE, lw=1.1, label="бустинг A")
ax.axhline(THR, color=P.RED, lw=0.9, ls="--")
for s0, e0 in eps:
    if s0 < sl.stop:
        ax.axvspan(s0, e0, color=P.RED, alpha=0.2, lw=0)
ax.set_xlabel("часы от начала теста"); ax.set_ylabel("SiO₂, %"); ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
ax.set_title("Первые три недели; красное — эпизоды > 3 %")
fig.suptitle("Рисунок 19. Практическая полезность: направление, пропуски выхода за границу, эпизоды", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.95])
P.save(fig, "fig19_decision_metrics")
