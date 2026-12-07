"""Dual local/global topology-aware state-space encoder blocks (Eqs. 1-12)."""
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import partition, unpartition, traversal_orders
from .scan import SelectiveSSM


class LayerNorm2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class DirectionalBranch(nn.Module):
    def __init__(self, channels, state_dim, backend, window=None):
        super().__init__()
        self.window = window
        self.norm = LayerNorm2d(channels)
        self.project = nn.Conv2d(channels, channels * 2, 1)
        readout = nn.Conv1d(channels, state_dim, 1, bias=False)
        self.scans = nn.ModuleList([SelectiveSSM(channels, state_dim, backend, readout) for _ in range(4)])
        self.skip = nn.Parameter(torch.ones(channels))
        self.out_norm = LayerNorm2d(channels)
        self.out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        if self.window:
            x, shape = partition(x, self.window)
        u, gate = self.project(self.norm(x)).chunk(2, 1)
        u = F.silu(u)
        b, c, h, w = u.shape
        flat = u.flatten(2)
        outputs = []
        for order, scan in zip(traversal_orders(h, w, u.device), self.scans):
            scanned = scan(flat.index_select(-1, order))
            outputs.append(scanned.index_select(-1, order.argsort()).reshape(b, c, h, w))
        # Eqs. 5/10: half-sum with shared readout C and one D feedthrough.
        mixed = sum(outputs) * .5 + self.skip[None, :, None, None] * u
        result = x + self.out(self.out_norm(mixed) * F.silu(gate))
        return unpartition(result, shape, self.window) if self.window else result


class STMamba(nn.Module):
    def __init__(self, channels, state_dim=16, window_size=8, backend='torch', mlp_ratio=4):
        super().__init__()
        self.local = DirectionalBranch(channels, state_dim, backend, window_size)
        self.global_branch = DirectionalBranch(channels, state_dim, backend)
        self.fuse = nn.Conv2d(channels, channels, 1)
        self.norm = LayerNorm2d(channels)
        self.mlp_norm = LayerNorm2d(channels)
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.GELU(), nn.Conv2d(hidden, channels, 1))

    def forward(self, x):
        local, global_feature = self.local(x), self.global_branch(x)
        gated = local * global_feature.sigmoid()
        structure = self.norm(F.relu(self.fuse(gated)) * gated) + local
        return structure + self.mlp(self.mlp_norm(structure))
