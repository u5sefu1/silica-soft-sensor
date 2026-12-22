"""Интерпретация по состояниям процесса и проверка «причина или реакция оператора».

Часть 1. Что важно модели A в разных состояниях: норма (SiO2 ≤ 2.5), повышенный (2.5-3.0), ухудшение (> 3.0).
         Считаем долю важности каждого датчика (SHAP по тестовым часам класса) и знак вклада.
Часть 2. Реагирует ли расход амина на лабораторные результаты? Если оператор подстраивает амин по лабораторному SiO2,
         то изменение амина должно коррелировать с лабораторным значением, известным оператору, то есть
         с y_{t-k} при k >= L. Если же амин опережает ухудшение, связь сильнее при k < 0 (будущее значение цели).
         Это проверка наблюдательных данных, она не доказывает причинность ни в одну сторону.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from fss import plotting as P
from fss.config import RESULTS
from fss.context import load_context
from fss.features import feature_variable

P.setup()
ctx = load_context()
h, y, L = ctx.h, ctx.y, ctx.L
tr, te = ctx.pos("train"), ctx.pos("test")
X = ctx.X["A"]
ens = ctx.fit("A", n_seeds=5)
Xte = X.iloc[te]
sv = np.mean([shap.TreeExplainer(m).shap_values(Xte) for m in ens.models], axis=0)
var = np.array([feature_variable(c) for c in X.columns])
yt = y[te]
classes = {"норма (≤ 2.5)": yt <= 2.5, "повышенный (2.5–3.0)": (yt > 2.5) & (yt <= 3.0), "ухудшение (> 3.0)": yt > 3.0}
vars_ = pd.Series(np.abs(sv).mean(0), index=X.columns).groupby(var).sum().sort_values(ascending=False).index[:8]
imp, sign = {}, {}
for name, m in classes.items():
    a = pd.DataFrame(np.abs(sv[m]), columns=X.columns).mean().groupby(var).sum()
    s_ = pd.DataFrame(sv[m], columns=X.columns).mean().groupby(var).sum()
    imp[name] = a / a.sum()
    sign[name] = s_
imp, sign = pd.DataFrame(imp), pd.DataFrame(sign)
out = pd.concat({"доля важности": imp.loc[vars_], "средний вклад, п.п.": sign.loc[vars_]}, axis=1)
out.round(3).to_csv(RESULTS / "shap_states.csv")
print(out.round(3).to_string())
rank = imp.rank(ascending=False)
print("Спирмен между рангами важности по классам:\n", rank.corr(method="spearman").round(2).to_string())
print("часов в классах:", {k: int(v.sum()) for k, v in classes.items()})

# ---------- часть 2
am = h["amina_mean"]
d_am = am - am.shift(3)                         # изменение амина за последние 3 часа
yy = pd.Series(y, index=h.index)
valid = ctx.valid
rows = []
for k in range(-12, 25):
    yk = yy.shift(k)                            # k > 0: значение цели k часов назад; k < 0: через |k| часов
    sel = valid & yk.notna().to_numpy() & d_am.notna().to_numpy()
    rows.append({"k": k, "corr_all": np.corrcoef(d_am[sel], yk[sel])[0, 1],
                 "corr_train": np.corrcoef(d_am.iloc[tr][sel[tr]], yk.iloc[tr][sel[tr]])[0, 1],
                 "corr_test": np.corrcoef(d_am.iloc[te][sel[te]], yk.iloc[te][sel[te]])[0, 1]})
lead = pd.DataFrame(rows)
lead.round(3).to_csv(RESULTS / "amina_lead_lag.csv", index=False)
print(lead.round(3).to_string(index=False))
# какой амин был, когда ему предшествовало высокое/низкое лабораторное значение
past = yy.shift(L + 1).rolling(6, min_periods=6).mean()
hi = (am > 540)
print("amina > 540: доля часов", hi[valid].mean().round(3),
      "| лабораторное SiO2 за 6 ч до (известное оператору): при высоком амине", past[valid & hi].mean().round(3),
      "при низком", past[valid & ~hi].mean().round(3), "| SiO2 в питании по лаборатории:",
      h["si_feed"][valid & hi].mean().round(2), "против", h["si_feed"][valid & ~hi].mean().round(2))
pd.DataFrame([{"share_amina_gt_540": hi[valid].mean(), "past_lab_mean_high_amina": past[valid & hi].mean(),
               "past_lab_mean_low_amina": past[valid & ~hi].mean(), "si_feed_high": h["si_feed"][valid & hi].mean(),
               "si_feed_low": h["si_feed"][valid & ~hi].mean(), "target_mean_high": yy[valid & hi].mean(),
               "target_mean_low": yy[valid & ~hi].mean()}]).round(3).to_csv(RESULTS / "amina_state.csv", index=False)

# ---------- рисунок
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.4, 1]})
ax = axs[0]
cols = [P.AQUA, P.ORANGE, P.RED]
yy_ = np.arange(len(vars_)); wd = 0.26
for j, (name, c) in enumerate(zip(classes, cols)):
    ax.barh(yy_ + (j - 1) * wd, imp.loc[vars_, name], wd, color=c, label=f"{name}, {int(classes[name].sum())} ч")
ax.set_yticks(yy_); ax.set_yticklabels(vars_); ax.invert_yaxis(); ax.set_xlabel("доля важности датчика (SHAP) в классе часов")
ax.legend(fontsize=8, loc="lower right"); ax.set_title("Что важно модели A в разных состояниях"); ax.grid(axis="y", visible=False)
ax = axs[1]
ax.plot(lead.k, lead.corr_train, color=P.BLUE, label="train"); ax.plot(lead.k, lead.corr_test, color=P.ORANGE, label="test")
ax.axhline(0, color=P.MUTE, lw=0.8); ax.axvline(0, color=P.MUTE, lw=0.8, ls=":"); ax.axvline(L, color=P.GRAY, lw=0.8, ls="--")
ax.set_xlabel("k: корреляция изменения амина с SiO₂ в час t − k  (k < 0: будущее)"); ax.set_ylabel("корреляция")
ax.set_title("Амин и лабораторные результаты"); ax.legend(fontsize=8)
fig.suptitle("Рисунок 23. Состояния процесса и поведение амина: причина или реакция?", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig23_shap_states")
