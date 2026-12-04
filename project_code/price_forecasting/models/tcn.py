"""Shared causal TCN for four market prices and capacity margin."""

import torch
from torch import nn


CONDITION_ONLY_MODES = ("film_only", "adaln_only")
MARKET_ONLY_MODES = ("market_only", *CONDITION_ONLY_MODES)
CALENDAR_FUSIONS = ("baseline", "concat", "film", *MARKET_ONLY_MODES)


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
                 kernel_size=3, dropout=0.1, head_hidden=16, *, market_columns=(),
                 calendar_fusion="baseline", calendar_embedding_dims=(4, 2)):
        super().__init__()
        self.calendar_fusion = calendar_fusion
        self.market_columns = tuple(market_columns)
        self.condition_only = calendar_fusion in CONDITION_ONLY_MODES
        self.tcn = nn.Sequential(*[
            CausalBlock(features if level == 0 else channels, channels,
                        dilation=2 ** level, kernel_size=kernel_size, dropout=dropout)
            for level in range(levels)
        ])
        shared_width = channels + features
        price_width = shared_width
        if calendar_fusion in ("concat", "film"):
            price_width = channels + len(self.market_columns)
            if calendar_fusion == "concat":
                price_width += sum(calendar_embedding_dims)

        # Preserve checkpoint keys and initialization order from the validated shared model.
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(width, head_hidden),
                          nn.ReLU(), nn.Linear(head_hidden, 1))
            for width in (price_width, price_width, price_width, price_width, shared_width)
        ])
        self.heads[0] = nn.Sequential(nn.Linear(price_width + latest_features, head_hidden),
                                      nn.ReLU(), nn.Linear(head_hidden, 1))
        if calendar_fusion in ("concat", "film", *CONDITION_ONLY_MODES):
            slot_dim, weekday_dim = calendar_embedding_dims
            self.slot_embedding = nn.Embedding(48, slot_dim)
            self.weekday_embedding = nn.Embedding(7, weekday_dim)
            if calendar_fusion in ("film", *CONDITION_ONLY_MODES):
                self.calendar_modulation = nn.Linear(slot_dim + weekday_dim, 2 * channels)
                # Start with an identity affine. AdaLN still normalizes the context.
                nn.init.zeros_(self.calendar_modulation.weight)
                nn.init.zeros_(self.calendar_modulation.bias)
        self.context_norm = (nn.LayerNorm(channels, elementwise_affine=False)
                             if calendar_fusion == "adaln_only" else nn.Identity())

    def calendar_context(self, calendar_ids):
        """Encode the target slot and weekday into one conditioning vector."""
        return torch.cat((self.slot_embedding(calendar_ids[:, 0]),
                          self.weekday_embedding(calendar_ids[:, 1])), dim=1)

    def modulate(self, context, time_context):
        # AdaLN normalizes the 32 channels before the same calendar-dependent affine.
        scale, shift = self.calendar_modulation(time_context).chunk(2, dim=1)
        return (1 + scale) * self.context_norm(context) + shift

    def forward(self, history, current, latest, calendar_ids=None):
        # [B, steps, features] -> [B, channels, steps] -> [B, channels].
        context = self.tcn(history.transpose(1, 2))[:, :, -1]
        if self.condition_only:
            # History and current contain only market features. All heads receive
            # the calendar through the modulated context, at a single entry point.
            context = self.modulate(context, self.calendar_context(calendar_ids))
        shared = torch.cat((context, current), dim=1)
        price_context = shared
        if self.calendar_fusion in ("concat", "film"):
            # Historical variants retain their original calendar columns and checkpoints.
            time_context = self.calendar_context(calendar_ids)
            current_market = current[:, self.market_columns]
            if self.calendar_fusion == "concat":
                price_context = torch.cat((context, current_market, time_context), dim=1)
            else:
                price_context = torch.cat((self.modulate(context, time_context), current_market), dim=1)

        energy = self.heads[0](torch.cat((price_context, latest), dim=1))
        prices = [energy, *(head(price_context) for head in self.heads[1:4])]
        return torch.cat((*prices, self.heads[4](shared)), dim=1)
