"""Shared causal TCN for four market prices and capacity margin."""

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


class SharedForecaster(nn.Module):
    """Encode one history window for four price heads and one margin head."""

    def __init__(self, features, latest_features, channels=32, levels=4,
                 kernel_size=3, dropout=0.1, head_hidden=16):
        super().__init__()
        self.tcn = nn.Sequential(*[
            CausalBlock(features if level == 0 else channels, channels,
                        dilation=2 ** level, kernel_size=kernel_size, dropout=dropout)
            for level in range(levels)
        ])
        # Preserve checkpoint keys and initialization order from the validated shared model.
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(channels + features, head_hidden),
                          nn.ReLU(), nn.Linear(head_hidden, 1))
            for _ in range(5)
        ])
        self.heads[0] = nn.Sequential(nn.Linear(channels + features + latest_features, head_hidden),
                                      nn.ReLU(), nn.Linear(head_hidden, 1))

    def forward(self, history, current, latest):
        context = self.tcn(history.transpose(1, 2))[:, :, -1]
        shared = torch.cat((context, current), dim=1)
        energy = self.heads[0](torch.cat((shared, latest), dim=1))
        return torch.cat([energy, *(head(shared) for head in self.heads[1:])], dim=1)
