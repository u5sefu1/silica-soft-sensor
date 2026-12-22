import numpy as np

from fss import conformal as C
from fss import drift as D


def test_conformal_quantile_gives_nominal_coverage_iid():
    rng = np.random.default_rng(0)
    hits = []
    for _ in range(300):
        cal = np.abs(rng.normal(size=300))
        q = C.conformal_quantile(cal, 0.1)
        hits.append(np.abs(rng.normal(size=200)) <= q)
    assert abs(np.mean(hits) - 0.9) < 0.01


def test_online_interval_ignores_labels_not_yet_available():
    """Интервал на час t не должен зависеть от y в часах (t-L, t]."""
    rng = np.random.default_rng(1)
    n, n_cal, L = 400, 150, 3
    y = rng.normal(size=n)
    c = np.zeros(n)
    base = C.run_multiplicative(y, c, np.ones(n), n_cal, L, 0.1, window=100, gamma=0.01, clip_lo=-np.inf)
    t = 300                                   # индекс в массиве; в выходе он сдвинут на n_cal
    y2 = y.copy(); y2[t - L + 1: t + 1] += 50
    alt = C.run_multiplicative(y2, c, np.ones(n), n_cal, L, 0.1, window=100, gamma=0.01, clip_lo=-np.inf)
    k = t - n_cal
    assert base[0][k] == alt[0][k] and base[1][k] == alt[1][k]


def test_aci_restores_coverage_under_variance_shift():
    rng = np.random.default_rng(2)
    n, n_cal, L = 4000, 500, 2
    sd = np.r_[np.ones(n_cal + 500), np.full(n - n_cal - 500, 2.0)]   # шум удваивается после 500 тестовых часов
    y = rng.normal(size=n) * sd
    c, s1 = np.zeros(n), np.ones(n)
    lo, hi, _ = C.run_multiplicative(y, c, s1, n_cal, L, 0.1, fixed=True, clip_lo=-np.inf)
    cov_static = np.mean((y[n_cal:] >= lo) & (y[n_cal:] <= hi))
    lo, hi, _ = C.run_multiplicative(y, c, s1, n_cal, L, 0.1, fixed=True, gamma=0.02, clip_lo=-np.inf)
    cov_aci = np.mean((y[n_cal:] >= lo) & (y[n_cal:] <= hi))
    assert cov_static < 0.80
    assert abs(cov_aci - 0.9) < 0.03


def test_psi_detects_shift_and_ignores_noise():
    rng = np.random.default_rng(3)
    ref = rng.normal(size=5000)
    assert D.psi(ref, rng.normal(size=500)) < 0.1
    assert D.psi(ref, rng.normal(loc=1.0, size=500)) > 0.25


def test_page_hinkley_alarms_after_shift_only():
    rng = np.random.default_rng(4)
    ph = D.PageHinkley(delta=0.25, lam=30)
    pre = [ph.update(x) for x in rng.normal(size=500)]
    post = [ph.update(x) for x in rng.normal(loc=1.5, size=100)]
    assert not any(pre) and any(post)
