"""Small models that fit TensorRT on the RTX server and (if Path B works) SnapML on the Specs.

StaticLetterMLP   69 → 24 static letters (A–Z without J, Z). One frame in, logits out.
FingerspellCTC    (T, 63) → (T, 29) CTC log-probs (blank + a–z + space + apostrophe). Covers J, Z
                  and double letters, which a single frame cannot.
SignGRU           (T, 132) → 25 signs + "other". Isolated signs over ~1 s windows.
"""
from __future__ import annotations

import torch
from torch import nn


class StaticLetterMLP(nn.Module):
    def __init__(self, in_dim: int = 69, num_classes: int = 24, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, in_dim) → (B, C)
        return self.net(x)


class FingerspellCTC(nn.Module):
    """Causal 1D-CNN + unidirectional GRU, so the server can run it on a rolling window."""

    def __init__(self, in_dim: int = 63, num_classes: int = 29, channels: int = 192, hidden: int = 192, layers: int = 2):
        super().__init__()
        self.k = 5
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, channels, self.k), nn.GELU(),
            nn.Conv1d(channels, channels, self.k), nn.GELU(),
        )
        self.gru = nn.GRU(channels, hidden, num_layers=layers, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, D) → (B, T, C) log-probs
        h = x.transpose(1, 2)
        h = nn.functional.pad(h, (2 * (self.k - 1), 0))  # left padding only: causal, same length
        h = self.conv(h).transpose(1, 2)
        h, _ = self.gru(h)
        return self.head(h).log_softmax(-1)


class SignGRU(nn.Module):
    def __init__(self, in_dim: int = 132, num_classes: int = 26, hidden: int = 192):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, D) → (B, C), from the last step
        h, _ = self.gru(self.proj(x))
        return self.head(h[:, -1])


class SignSegmentNet(nn.Module):
    """Whole-segment sign classifier: (B, 32, 132) → (B, C).

    Adds frame-to-frame deltas inside the model (motion direction separates e.g. PLEASE's circle from
    MY's tap), then a bidirectional GRU over the time-resampled segment and mean+max pooling.
    The input contract stays (1, 32, 132), so the server and ONNX export do not change.
    """

    def __init__(self, in_dim: int = 132, num_classes: int = 9, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(2 * in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=dropout, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1) * 4.0
        h, _ = self.gru(self.proj(torch.cat([x, d], dim=-1)))
        return self.head(torch.cat([h.mean(1), h.amax(1)], dim=-1))
