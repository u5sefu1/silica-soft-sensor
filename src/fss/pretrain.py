"""Предобучение на показаниях датчиков без лабораторных результатов и аугментация.

Идея. Лабораторных результатов мало, а показаний датчиков много. Сначала сеть учится, не глядя на цель:
по окну из прошлых часов восстанавливает «потерянные» часы (в части шагов показания зануляются).
Так она узнаёт, как датчики связаны друг с другом и как они обычно меняются. Потом на небольшом числе
лабораторных результатов обучается прогнозировать SiO2 (дообучение).

Аугментация делает допустимые физически изменения окна: сдвиг показателя на малую долю SD (дрейф калибровки),
небольшое масштабирование и шум. Метка цели при этом не меняется.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class MaskedLSTM(nn.Module):
    def __init__(self, c_in: int, width: int = 48):
        super().__init__()
        self.rnn = nn.LSTM(c_in, width, batch_first=True)
        self.dec = nn.Linear(width, c_in)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.dec(out)


def pretrain_lstm(S: np.ndarray, width: int = 48, epochs: int = 20, lr: float = 2e-3, mask_frac: float = 0.25,
                  bs: int = 64, seed: int = 0) -> dict:
    """S: окна [N, T, C] (стандартизованные, без NaN). Возвращает веса кодировщика (ключи rnn.*)."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = MaskedLSTM(S.shape[2], width)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    X = torch.from_numpy(np.nan_to_num(S).astype(np.float32))
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), bs):
            xb = X[perm[i:i + bs]]
            m = (torch.rand(xb.shape[:2], generator=g) < mask_frac).unsqueeze(-1)   # [B, T, 1] какие часы потеряны
            m[:, :2] = False                                                         # первые часы не трогаем
            loss = ((net(xb.masked_fill(m, 0.0)) - xb) ** 2 * m).sum() / m.sum().clamp(min=1) / xb.shape[2]
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return {k: v for k, v in net.state_dict().items() if k.startswith("rnn.")}


def make_augment(off: float = 0.15, scale: float = 0.05, jitter: float = 0.05, seed: int = 0):
    """Аугментация окна [B, T, C]: сдвиг и масштаб на канал (постоянны в окне), шум на каждом шаге."""
    g = torch.Generator().manual_seed(seed)

    def f(x):
        B, T, C = x.shape
        o = torch.randn(B, 1, C, generator=g) * off
        s = 1 + torch.randn(B, 1, C, generator=g) * scale
        return x * s + o + torch.randn(B, T, C, generator=g) * jitter
    return f
