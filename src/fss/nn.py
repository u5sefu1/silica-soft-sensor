"""Нейросети для окон часовых данных: LSTM, TCN и компактный PatchTST.

Вход: тензор [B, T, C] (T = 24 часа, C = каналы: mean/std датчиков и, если разрешено,
лаборатория). Выход: скаляр (стандартизованный SiO2). Все три сети подаются в один и тот же
тренировочный цикл, чтобы сравнение было честным.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

import os
torch.set_num_threads(int(os.environ.get("FSS_THREADS", "2")))


class LSTMReg(nn.Module):
    def __init__(self, c_in: int, width: int = 48, dropout: float = 0.2, **_):
        super().__init__()
        self.rnn = nn.LSTM(c_in, width, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, 1))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)


class _CausalBlock(nn.Module):
    def __init__(self, c_in, c_out, dilation, dropout, k=3):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.c1 = nn.utils.parametrizations.weight_norm(nn.Conv1d(c_in, c_out, k, dilation=dilation))
        self.c2 = nn.utils.parametrizations.weight_norm(nn.Conv1d(c_out, c_out, k, dilation=dilation))
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):  # x: [B, C, T]
        z = self.drop(self.act(self.c1(nn.functional.pad(x, (self.pad, 0)))))
        z = self.drop(self.act(self.c2(nn.functional.pad(z, (self.pad, 0)))))
        return self.act(z + self.skip(x))


class TCNReg(nn.Module):
    """Временная свёрточная сеть: причинные расширенные свёртки, поле охвата 1 + 2*(k-1)*(1+2+4+8) = 61 ч, то есть шире окна в 24 ч."""

    def __init__(self, c_in: int, width: int = 48, dropout: float = 0.2, **_):
        super().__init__()
        chans = [c_in] + [width] * 4
        self.blocks = nn.Sequential(*[_CausalBlock(chans[i], chans[i + 1], 2 ** i, dropout) for i in range(4)])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, 1))

    def forward(self, x):
        z = self.blocks(x.transpose(1, 2))
        return self.head(z[:, :, -1]).squeeze(-1)


class PatchTSTReg(nn.Module):
    """PatchTST (Nie et al., 2023), адаптированный под регрессию скаляра.

    Сохранено: нарезка ряда на патчи, независимая обработка каналов общим энкодером
    (channel independence), трансформер с pre-norm. Изменено: вместо головы прогноза
    по каждому каналу - общая голова, склеивающая представления всех каналов;
    RevIN не используется (входы уже стандартизованы по обучающей выборке, а уровень
    датчиков здесь несёт информацию).
    """

    def __init__(self, c_in: int, seq_len: int = 24, width: int = 32, dropout: float = 0.2,
                 patch: int = 6, stride: int = 3, depth: int = 2, heads: int = 4, **_):
        super().__init__()
        self.patch, self.stride = patch, stride
        n_patch = (seq_len - patch) // stride + 1
        self.embed = nn.Linear(patch, width)
        self.pos = nn.Parameter(torch.zeros(1, n_patch, width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(width, heads, dim_feedforward=2 * width, dropout=dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.chan_proj = nn.Linear(n_patch * width, 8)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c_in * 8, 1))
        self.c_in = c_in

    def forward(self, x):  # [B, T, C]
        B, T, C = x.shape
        z = x.transpose(1, 2).unfold(2, self.patch, self.stride)       # [B, C, n_patch, patch]
        z = z.reshape(B * C, z.shape[2], self.patch)
        z = self.enc(self.embed(z) + self.pos)                         # [B*C, n_patch, width]
        z = self.chan_proj(z.flatten(1)).reshape(B, C * 8)
        return self.head(z).squeeze(-1)


class WithSkip(nn.Module):
    """Прогноз = y_{t-L} (канал AR в последний час окна) + поправка сети."""

    def __init__(self, net: nn.Module, ar_channel: int):
        super().__init__()
        self.net, self.ch = net, ar_channel

    def forward(self, x):
        return x[:, -1, self.ch] + self.net(x)


ARCHS = {"LSTM": LSTMReg, "TCN": TCNReg, "PatchTST": PatchTSTReg}


@dataclass
class TrainResult:
    model: nn.Module
    best_epoch: int
    val_mae: float


def _batches(n, bs, rng):
    idx = rng.permutation(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def train(arch: str, Xtr, ytr, Xva=None, yva=None, *, width=48, dropout=0.2, lr=2e-3, wd=1e-2,
          epochs=60, patience=10, bs=64, seed=0, fixed_epochs: int | None = None,
          skip_channel: int | None = None, augment=None, init_state: dict | None = None) -> TrainResult:
    """Обучение с ранней остановкой по валидации (Xva) либо ровно fixed_epochs эпох.

    augment    - функция над батчем [B, T, C] (тензор -> тензор), применяется только при обучении;
    init_state - веса, которыми инициализируется сеть (предобученный кодировщик; несовпадающие слои пропускаются).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = ARCHS[arch](c_in=Xtr.shape[2], seq_len=Xtr.shape[1], width=width, dropout=dropout)
    if init_state is not None:
        net.load_state_dict(init_state, strict=False)
    if skip_channel is not None:
        net = WithSkip(net, skip_channel)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    n_ep = fixed_epochs or epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    best, best_state, best_ep, bad = np.inf, None, 0, 0
    for ep in range(1, n_ep + 1):
        net.train()
        for b in _batches(len(Xt), bs, rng):
            opt.zero_grad()
            xb = Xt[b] if augment is None else augment(Xt[b])
            loss = nn.functional.huber_loss(net(xb), yt[b], delta=1.0)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        if Xva is not None and fixed_epochs is None:
            v = float(np.mean(np.abs(predict(net, Xva) - yva)))
            if v < best - 1e-4:
                best, best_state, best_ep, bad = v, copy.deepcopy(net.state_dict()), ep, 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    return TrainResult(net, best_ep if fixed_epochs is None else n_ep, best)


@torch.no_grad()
def predict(net: nn.Module, X: np.ndarray, bs: int = 512) -> np.ndarray:
    net.eval()
    out = [net(torch.from_numpy(X[i:i + bs])).numpy() for i in range(0, len(X), bs)]
    return np.concatenate(out)
