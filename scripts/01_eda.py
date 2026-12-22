"""Описание данных: частоты измерений, задержка лаборатории, особенности. Рисунки 1-3."""
import json

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fss import plotting as P
from fss.config import RESULTS
from fss.data import LAB_FEED, PROCESS, TARGET, load_hourly, load_raw

P.setup()
raw = load_raw()
h = load_hourly()
out = {}

# ---- базовые числа
out["rows_raw"] = len(raw)
out["hours_present"] = int(raw["hour"].nunique())
out["hours_grid"] = len(h)
out["rows_per_hour"] = int(raw.groupby("hour").size().mode()[0])
out["period"] = [str(raw["hour"].min()), str(raw["hour"].max())]
gap = h.index[h[TARGET].isna()]
out["gap"] = [str(gap.min()), str(gap.max()), len(gap)]

g = raw.groupby("hour")
nuniq = g[TARGET].nunique()
out["hours_target_interpolated"] = int((nuniq > 1).sum())
feed = h["si_feed"].dropna()
changes = feed.diff().ne(0)
runs = changes.cumsum().value_counts()
out["feed_lab_updates"] = int(changes.sum())
out["feed_lab_median_run_h"] = float(runs.median())
out["feed_changed_hours_share"] = float((feed.diff().fillna(1) != 0).mean())

y = h[TARGET]
out["target"] = {"mean": float(y.mean()), "std": float(y.std()), "min": float(y.min()), "max": float(y.max())}
out["target_acf"] = {str(k): float(y.autocorr(k)) for k in (1, 2, 3, 4, 6, 12, 24, 48)}
out["corr_si_conc_fe_conc"] = float(h[TARGET].corr(h["fe_conc"]))
out["corr_si_conc_si_feed"] = float(h[TARGET].corr(h["si_feed"]))

# Сколько часов управляющие подачи воздуха в колонны 4 и 5 "стоят на уставке"
for c in ("air4", "air5"):
    out[f"{c}_mean_sd_ratio"] = float(raw[c].std() / raw[c].mean())
out["starch_zero_rows_share"] = float((raw["starch"] == 0).mean())
sd = g[PROCESS].std()
out["hours_with_frozen_sensor"] = int((sd == 0).any(axis=1).sum())

# "Зависшие" анализы питания: значение не меняется >= 48 ч подряд
grp = h["si_feed"].diff().ne(0).cumsum()
runs_df = h["si_feed"].groupby(grp).agg(hours="size", value="first")
runs_df["start"] = h.index.to_series().groupby(grp).first()
frozen = runs_df[runs_df.hours >= 48].copy()
frozen["end"] = frozen["start"] + pd.to_timedelta(frozen.hours - 1, unit="h")
out["feed_frozen_runs_ge48h"] = [
    {"start": str(r.start), "end": str(r.end), "hours": int(r.hours), "value": float(r.value)}
    for r in frozen.itertuples()]
out["feed_frozen_hours_total"] = int(frozen.hours.sum())
out["feed_frozen_share"] = float(frozen.hours.sum() / h["si_feed"].notna().sum())

monthly = pd.DataFrame({
    "si_conc": h[TARGET].resample("MS").mean(), "si_feed": h["si_feed"].resample("MS").mean(),
    "fe_feed": h["fe_feed"].resample("MS").mean(), "hours": h[TARGET].resample("MS").count(),
}).round(2)
monthly.to_csv(RESULTS / "eda_monthly.csv")
(RESULTS / "eda.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))

# ---------------- Рисунок 1: что значит "частота измерений"
day = raw[(raw.hour >= "2017-07-08") & (raw.hour < "2017-07-11")].copy()
day["t"] = day["hour"] + pd.to_timedelta(day.groupby("hour").cumcount() * 20, unit="s")
fig, axs = plt.subplots(4, 1, figsize=(8.4, 7.2), sharex=True)
axs[0].plot(day.t, day["ph"], lw=0.6, color=P.BLUE)
axs[0].set_title("Датчик pH пульпы: точка каждые 20 с")
axs[1].plot(day.t, day["amina"], lw=0.6, color=P.BLUE)
axs[1].set_title("Расход амина: точка каждые 20 с")
axs[2].step(day.t, day["si_feed"], where="post", color=P.ORANGE)
axs[2].set_title("SiO₂ в питании (лаборатория): значение обновляется раз в 6–9 ч")
axs[3].step(day.t, day[TARGET], where="post", color=P.ORANGE)
axs[3].set_title("SiO₂ в концентрате (цель, лаборатория): новое значение каждый час")
axs[3].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M"))
for a in axs: a.margins(x=0.005)
fig.suptitle("Рисунок 1. Три срока дискретизации в одном файле (8–10 июля 2017)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig01_sampling")

# ---------------- Рисунок 2: цель и питание во времени
fig, axs = plt.subplots(2, 1, figsize=(8.4, 5.4), sharex=True)
axs[0].plot(h.index, h[TARGET], lw=0.6, color=P.ORANGE)
axs[0].plot(h.index, h[TARGET].rolling(168, min_periods=100).mean(), lw=1.8, color=P.INK)
axs[0].set_ylabel("% SiO₂ в концентрате")
axs[0].set_title("Цель: SiO₂ в концентрате (оранжевая — по часам, чёрная — среднее за 7 суток)")
axs[1].plot(h.index, h["si_feed"], lw=0.8, color=P.BLUE)
axs[1].set_ylabel("% SiO₂ в питании")
axs[1].set_title("SiO₂ в питании (лаборатория). Серые полосы — анализ «завис» на ≥ 48 ч")
for r in frozen.itertuples():
    axs[1].axvspan(r.start, r.end, color="#bdbdbd", alpha=0.35, lw=0)
for a in axs:
    a.axvspan(pd.Timestamp(out["gap"][0]), pd.Timestamp(out["gap"][1]), color="#d9d9d9", alpha=0.6, lw=0)
axs[0].text(pd.Timestamp("2017-03-22"), 4.9, "нет\nданных", ha="center", va="top", color=P.MUTE, fontsize=8.5)
fig.suptitle("Рисунок 2. Весь ряд: 4097 часов, разрыв 13 суток и «зависший» анализ питания", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig02_series")

# ---------------- Рисунок 3: автокорреляция цели и "подсказка" fe_conc
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.5))
lags = np.arange(1, 73)
acf = [y.autocorr(int(k)) for k in lags]
axs[0].vlines(lags, 0, acf, color=P.BLUE, lw=1.6)
axs[0].set_xlabel("лаг, ч"); axs[0].set_ylabel("автокорреляция")
axs[0].set_title("Цель помнит себя ~ сутки")
axs[0].axhline(0, color=P.MUTE, lw=0.8)
s = h.dropna(subset=[TARGET, "fe_conc"])
axs[1].scatter(s["fe_conc"], s[TARGET], s=5, color=P.ORANGE, alpha=0.35, lw=0)
axs[1].set_xlabel("% Fe в концентрате"); axs[1].set_ylabel("% SiO₂ в концентрате")
axs[1].set_title(f"Fe и SiO₂ в концентрате: r = {out['corr_si_conc_fe_conc']:.2f}")
fig.suptitle("Рисунок 3. Память цели и «подсказка» из того же лабораторного отчёта", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
P.save(fig, "fig03_acf_leak")
print(json.dumps(out, ensure_ascii=False, indent=1))
print(monthly)
