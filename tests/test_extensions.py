"""Тесты расширений: причинность новых признаков, область применимости, аугментация, предобучение."""
import numpy as np
import pandas as pd
import pytest
import torch

from fss import nn as N
from fss.data import PROCESS
from fss.domain import KINDS, DomainScorer, blocked_oof_scores
from fss.features_ext import lagged_best, rate_features, regime_inputs, stability_features
from fss.pretrain import make_augment, pretrain_lstm


@pytest.mark.parametrize("fn", [rate_features, stability_features, regime_inputs])
def test_extra_features_do_not_depend_on_future(synthetic_hourly, fn):
    h = synthetic_hourly
    F = fn(h)
    rng = np.random.default_rng(1)
    for t in (100, 250, 450, 550):
        h2 = h.copy()
        fut = h2.index > h2.index[t]
        h2.loc[fut] = rng.normal(size=(fut.sum(), h2.shape[1])) * 10
        pd.testing.assert_series_equal(F.iloc[t], fn(h2).iloc[t], check_names=False)


def test_lagged_best_uses_only_the_past(synthetic_hourly):
    h = synthetic_hourly
    F = lagged_best(h, {"amina": 5, "ph": 0})
    assert list(F.columns) == ["amina_best5"]                   # лаг 0 не добавляет ничего нового
    np.testing.assert_allclose(F["amina_best5"].iloc[100], h["amina_mean"].iloc[95])


@pytest.fixture(scope="module")
def correlated():
    rng = np.random.default_rng(0)
    cov = 0.95 * np.ones((6, 6)) + 0.05 * np.eye(6)
    return rng.multivariate_normal(np.zeros(6), cov, size=3000)


@pytest.mark.parametrize("kind", KINDS)
def test_scorer_ranks_far_points_higher(correlated, kind):
    s = DomainScorer(kind).fit(correlated[:2000])
    near = s.score(correlated[2000:])
    far = s.score(correlated[2000:] + 6.0)
    assert np.median(far) > np.median(near)


# kNN работает в подпространстве главных компонент (95 % дисперсии): при очень сильной связи остаётся одна
# компонента, и отклонения в отброшенных направлениях он не видит. PCA-ошибка и Махаланобис их видят.
@pytest.mark.parametrize("kind", ["pca", "maha"])
def test_multivariate_scores_see_broken_correlation(correlated, kind):
    """Каждая координата по отдельности в норме, но связь между ними порвана: проверка по диапазону слепа."""
    rng = np.random.default_rng(1)
    train, test = correlated[:2000], correlated[2000:]
    broken = np.column_stack([rng.permutation(test[:, j]) for j in range(test.shape[1])])
    rng_s, mv = DomainScorer("range").fit(train), DomainScorer(kind).fit(train)
    assert rng_s.score(broken).mean() <= rng_s.score(test).mean() + 0.01      # диапазон ничего не видит
    assert np.median(mv.score(broken)) > 3 * np.median(mv.score(test))         # многомерная оценка видит


def test_blocked_oof_scores_cover_all_rows(correlated):
    s = blocked_oof_scores("pca", correlated[:800], n_blocks=4, guard=10)
    assert s.shape == (800,) and np.isfinite(s).all()


def test_augment_keeps_shape_and_is_small():
    x = torch.zeros(32, 24, 5)
    out = make_augment(seed=0)(x)
    assert out.shape == x.shape and 0.0 < out.abs().mean() < 0.3


def test_pretrain_returns_encoder_weights_and_finetune_loads_them():
    rng = np.random.default_rng(0)
    S = rng.normal(size=(64, 12, 4)).astype(np.float32)
    w = pretrain_lstm(S, width=8, epochs=1)
    assert w and all(k.startswith("rnn.") for k in w)
    y = rng.normal(size=64).astype(np.float32)
    r = N.train("LSTM", S, y, width=8, fixed_epochs=1, init_state=w, augment=make_augment())
    loaded = r.model.state_dict()
    assert set(w) <= set(loaded)
