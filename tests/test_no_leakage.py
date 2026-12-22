"""Тесты на отсутствие утечки: признаки причинны, лаборатория сдвинута на L, цель не в признаках."""
import numpy as np
import pandas as pd
import pytest

from fss.data import LEAK_COLS, PROCESS, TARGET
from fss.features import MAX_HISTORY, FeatureConfig, build_features, valid_rows
from fss.splits import chrono_split, rolling_origin


@pytest.mark.parametrize("L", [1, 2, 4, 8])
def test_features_do_not_depend_on_future(synthetic_hourly, L):
    """Меняем ВСЁ после часа t: признаки строки t остаться прежними."""
    h = synthetic_hourly
    cfg = FeatureConfig(lab_delay=L)
    X = build_features(h, cfg)
    rng = np.random.default_rng(1)
    for t in (100, 250, 450, 550):
        h2 = h.copy()
        future = h2.index > h2.index[t]
        h2.loc[future] = rng.normal(size=(future.sum(), h2.shape[1])) * 10
        X2 = build_features(h2, cfg)
        pd.testing.assert_series_equal(X.iloc[t], X2.iloc[t], check_names=False)


@pytest.mark.parametrize("L", [1, 2, 4])
def test_lab_target_is_delayed_by_L(synthetic_hourly, L):
    """Признаки не должны меняться, если изменить цель в часах (t-L, t]: этот результат ещё не пришёл."""
    h = synthetic_hourly
    cfg = FeatureConfig(lab_delay=L)
    X = build_features(h, cfg)
    t = 200
    h2 = h.copy()
    h2.iloc[t - L + 1: t + 1, h2.columns.get_loc(TARGET)] += 100
    X2 = build_features(h2, cfg)
    pd.testing.assert_series_equal(X.iloc[t], X2.iloc[t], check_names=False)
    assert X[f"y_lag{L}"].iloc[t] == h[TARGET].iloc[t - L]


def test_feed_lab_is_also_delayed(synthetic_hourly):
    h, L = synthetic_hourly, 3
    X = build_features(h, FeatureConfig(lab_delay=L))
    assert X["si_feed_lab"].iloc[200] == h["si_feed"].iloc[200 - L]


def test_forbidden_columns_never_in_features(synthetic_hourly):
    X = build_features(synthetic_hourly, FeatureConfig())
    for bad in LEAK_COLS:
        assert not any(bad in c for c in X.columns)
    # цель допускается только как лагированная
    raw_target = [c for c in X.columns if c.startswith("si_conc")]
    assert raw_target == []
    assert all(c.startswith(("y_lag", "y_rm")) for c in X.columns if c.startswith("y_"))
    assert min(int(c[5:]) for c in X.columns if c.startswith("y_lag")) == 2


def test_lags_do_not_cross_the_gap(synthetic_hourly):
    h = synthetic_hourly
    v = valid_rows(h).to_numpy()
    gap_end = 330
    assert not v[300:330 + MAX_HISTORY].any(), "строки сразу после разрыва не должны быть валидными"
    X = build_features(h, FeatureConfig())
    assert np.isfinite(X.to_numpy()[v]).all()


def test_splits_are_chronological_and_disjoint(synthetic_hourly):
    h = synthetic_hourly
    v = valid_rows(h).to_numpy()
    sp = chrono_split(h.index, v)
    for a, b in ((sp.train, sp.calib), (sp.calib, sp.test)):
        assert h.index[a].max() < h.index[b].min()
    assert not (sp.train & sp.calib).any() and not (sp.calib & sp.test).any() and not (sp.train & sp.test).any()
    assert (sp.train | sp.calib | sp.test).sum() == v.sum()


def test_rolling_origin_has_purge_gap(synthetic_hourly):
    h = synthetic_hourly
    v = valid_rows(h).to_numpy()
    for tr, va in rolling_origin(h.index, v, purge=32):
        assert tr.max() + 32 <= va.min()
