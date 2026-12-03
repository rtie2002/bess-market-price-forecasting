"""A small temporal convolutional network for four market prices.

Inputs are a historical window [batch, time, history_features] and features
known for the target period [batch, current_features]. Both must be assembled
using only information published by the forecast decision time.
"""

import torch
from torch import nn


class CausalBlock(nn.Module):
    """Two dilated causal convolutions with a residual connection."""

    def __init__(self, in_channels: int, out_channels: int, dilation: int,
                 kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        left_padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                               dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                               dilation=dilation)
        self.pad = nn.ConstantPad1d((left_padding, 0), 0.0)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.skip = (nn.Identity() if in_channels == out_channels
                     else nn.Conv1d(in_channels, out_channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = self.dropout(self.activation(self.conv1(self.pad(x))))
        x = self.dropout(self.activation(self.conv2(self.pad(x))))
        return self.activation(x + residual)


class TCNPriceForecaster(nn.Module):
    """Predict Energy, Primary, Contingency, and Regulation prices.

    ``history``: [batch, window, history_features], oldest step first.
    ``current``: [batch, current_features], known target-period forecasts.
    Default output: [batch, 4], one point forecast per market in that order.
    ``n_outputs=1`` reuses the encoder for a scalar auxiliary target.
    """

    MARKETS = ("Energy", "Primary", "Contingency", "Regulation")

    def __init__(self, history_features: int, current_features: int,
                 channels: int = 32, levels: int = 4,
                 kernel_size: int = 3, dropout: float = 0.1,
                 head_hidden: int = 16, n_outputs: int = 4,
                 condition_current: bool = False) -> None:
        super().__init__()
        blocks = []
        for level in range(levels):
            blocks.append(CausalBlock(
                history_features if level == 0 else channels,
                channels, dilation=2 ** level,
                kernel_size=kernel_size, dropout=dropout,
            ))
        self.tcn = nn.Sequential(*blocks)
        # Feature-conditioned affine modulation of the historical context.
        # Zero initialization starts from the original TCN's forward path.
        self.condition = (nn.Linear(current_features, 2 * channels)
                          if condition_current else None)
        if self.condition is not None:
            nn.init.zeros_(self.condition.weight)
            nn.init.zeros_(self.condition.bias)

        # The four heads share a history encoder but can learn different prices.
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(channels + current_features, head_hidden),
                nn.ReLU(),
                nn.Linear(head_hidden, 1),
            )
            for _ in range(n_outputs)
        ])

    def forward(self, history: torch.Tensor,
                current: torch.Tensor) -> torch.Tensor:
        history = history.transpose(1, 2)  # [batch, features, time]
        context = self.tcn(history)[:, :, -1]  # latest causal state
        if self.condition is not None:
            gamma, beta = self.condition(current).chunk(2, dim=1)
            context = context * (1.0 + gamma) + beta
        features = torch.cat((context, current), dim=1)
        return torch.cat([head(features) for head in self.heads], dim=1)
