"""Область применимости: насколько текущий режим похож на то, на чём модель обучалась.

Проверка по каждому датчику отдельно («значение в допустимом диапазоне») не видит
необычных сочетаний: расход амина и уровни могут быть привычными по отдельности и ни разу
не встречаться вместе. Поэтому оценки считаются по всем датчикам сразу.

Оценка «незнакомости» - число, чем больше, тем дальше режим от обучающей выборки:
    range   доля датчиков вне диапазона обучения (1-й и 99-й процентиль): проверка «по одному»;
    pca     ошибка восстановления по главным компонентам (SPE, Q-статистика);
    t2      T² Хотеллинга: расстояние внутри главных компонент;
    maha    расстояние Махаланобиса с оценкой ковариации по Ледуа-Вольфу;
    knn     среднее расстояние до k ближайших обучающих режимов (в пространстве главных компонент);
    iforest изолирующий лес (Liu и др., 2008).
"""
from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors

KINDS = ("range", "pca", "t2", "maha", "knn", "iforest")


class DomainScorer:
    def __init__(self, kind: str, var: float = 0.95, k: int = 10, seed: int = 0):
        assert kind in KINDS, kind
        self.kind, self.var, self.k, self.seed = kind, var, k, seed

    def fit(self, Z) -> "DomainScorer":
        Z = np.asarray(Z, dtype=float)
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        U = self._z(Z)
        if self.kind == "range":
            self.lo, self.hi = np.percentile(Z, 1, axis=0), np.percentile(Z, 99, axis=0)
        elif self.kind in ("pca", "t2", "knn"):
            self.pca = PCA(n_components=self.var, svd_solver="full").fit(U)
            if self.kind == "knn":
                self.nn = NearestNeighbors(n_neighbors=self.k + 1).fit(self._w(U))
        elif self.kind == "maha":
            self.lw = LedoitWolf().fit(U)
        elif self.kind == "iforest":
            self.iso = IsolationForest(n_estimators=200, random_state=self.seed, n_jobs=1).fit(U)
        return self

    def _z(self, Z):
        return np.clip((np.asarray(Z, dtype=float) - self.mu) / self.sd, -8, 8)

    def _w(self, U):                       # координаты в главных компонентах, отбелённые
        return self.pca.transform(U) / np.sqrt(self.pca.explained_variance_)

    def score(self, Z) -> np.ndarray:
        Zr = np.asarray(Z, dtype=float)
        U = self._z(Zr)
        if self.kind == "range":
            return ((Zr < self.lo) | (Zr > self.hi)).mean(1)
        if self.kind == "pca":
            R = U - self.pca.inverse_transform(self.pca.transform(U))
            return (R ** 2).sum(1)
        if self.kind == "t2":
            return (self._w(U) ** 2).sum(1)
        if self.kind == "maha":
            return self.lw.mahalanobis(U)
        if self.kind == "knn":
            d, _ = self.nn.kneighbors(self._w(U), n_neighbors=self.k)
            return d.mean(1)
        return -self.iso.score_samples(U)


def blocked_oof_scores(kind: str, Z, n_blocks: int = 8, guard: int = 48, seed: int = 0) -> np.ndarray:
    """Оценки незнакомости для обучающих часов «вне выборки»: блок оценивается оценщиком,
    обученным на остальных блоках, без guard часов по обе стороны блока (ряд автокоррелирован).

    Нужны для порога: оценки на тех же часах, на которых оценщик обучен, слишком оптимистичны.
    """
    Z = np.asarray(Z, dtype=float)
    n = len(Z)
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    out = np.full(n, np.nan)
    for a, b in zip(edges[:-1], edges[1:]):
        fit = np.r_[0:max(a - guard, 0), min(b + guard, n):n]
        out[a:b] = DomainScorer(kind, seed=seed).fit(Z[fit]).score(Z[a:b])
    return out
