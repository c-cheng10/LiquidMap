"""CfC and GRU packet classifiers for Phase 1 (mover vs ego-motion patches).

Adapted from the author's cfc_dronetracking repo (src/models/recurrent.py CfCCell and
src/models/packet_models.py PacketCfC / PacketGRU / PacketReadout), copied minimally.
Both models see identical per-packet features (log1p gap included); the CfC also gets the raw gap
(ms) inside its time gate. Readout: mean + max of hidden states over real packets, plus log count.
"""

import torch
from torch import nn


class CfCCell(nn.Module):
    """Closed-form continuous-time cell (Hasani et al., 2022): h' = tanh(f1)*g + tanh(f2)*(1-g),
    g = sigmoid(-a(z) * gap + b(z))."""

    def __init__(self, inputs, hidden, backbone):
        super().__init__()
        self.backbone = nn.Linear(inputs + hidden, backbone)
        self.f1 = nn.Linear(backbone, hidden)
        self.f2 = nn.Linear(backbone, hidden)
        self.a = nn.Linear(backbone, hidden)
        self.b = nn.Linear(backbone, hidden)

    def forward(self, x, h, gap):
        z = torch.tanh(self.backbone(torch.cat((x, h), dim=1)))
        gate = torch.sigmoid(-self.a(z) * gap + self.b(z))
        return torch.tanh(self.f1(z)) * gate + torch.tanh(self.f2(z)) * (1 - gate)


class PacketReadout(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.linear = nn.Linear(2 * hidden + 1, 1)

    def forward(self, states, mask, log_count):
        keep = mask.unsqueeze(-1)
        mean = (states * keep).sum(1) / keep.sum(1).clamp(min=1)
        peak = states.masked_fill(~keep, -1e4).amax(1) * keep.any(1)  # empty sample -> zeros
        return self.linear(torch.cat((mean, peak, log_count.unsqueeze(1)), dim=1)).squeeze(1)


class PacketCfC(nn.Module):
    def __init__(self, inputs, hidden=27, backbone=32):
        super().__init__()
        self.hidden = hidden
        self.cell = CfCCell(inputs, hidden, backbone)
        self.readout = PacketReadout(hidden)

    def forward(self, gap, features, mask, log_count):
        h = features.new_zeros(len(features), self.hidden)
        states = []
        for t in range(features.shape[1]):
            h = self.cell(features[:, t], h, gap[:, t:t + 1])
            states.append(h)
        return self.readout(torch.stack(states, dim=1), mask, log_count)


class PacketGRU(nn.Module):
    def __init__(self, inputs, hidden=34):
        super().__init__()
        self.gru = nn.GRU(inputs, hidden, batch_first=True)
        self.readout = PacketReadout(hidden)

    def forward(self, gap, features, mask, log_count):
        states, _ = self.gru(features)
        return self.readout(states, mask, log_count)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


MODELS = {"cfc": PacketCfC, "gru": PacketGRU}

if __name__ == "__main__":
    for name, cls in MODELS.items():
        print(name, n_params(cls(12)))
