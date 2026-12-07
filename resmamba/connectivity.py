"""Sparse 4/8-neighbor class connectivity without dense NxN matrices."""
import torch
from torch import nn
from .geometry import OFFSETS, neighbor, valid_neighbors


class DirectionalConnectivity(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        self.classes = classes
        self.pair = nn.Sequential(nn.Conv2d(channels * 3, channels, 1), nn.GELU(),
                                  nn.Conv2d(channels, classes, 1))
        self.direction_bias = nn.Parameter(torch.zeros(8, classes))
        self.alpha_logit = nn.Parameter(torch.zeros(classes))
        self.refine = nn.Conv2d(classes, classes, 3, padding=1)

    def forward(self, x, semantic):
        edges, valid = [], []
        for index, (dy, dx) in enumerate(OFFSETS):
            adjacent = neighbor(x, dy, dx)
            pair = torch.cat((x, adjacent, (x - adjacent).abs()), 1)
            edges.append(self.pair(pair) + self.direction_bias[index][None, :, None, None])
            valid.append(valid_neighbors(x, dy, dx))
        edge_logits = torch.stack(edges, 2)  # B,C,8,H,W
        valid = torch.stack(valid, 2)
        probability = edge_logits.float().sigmoid() * valid
        four = probability[:, :, :4].sum(2) / valid[:, :, :4].sum(2).clamp_min(1)
        eight = probability.sum(2) / valid.sum(2).clamp_min(1)
        alpha = self.alpha_logit.sigmoid()[None, :, None, None]
        relation = alpha * four + (1 - alpha) * eight
        refined = semantic + self.refine(relation.to(x.dtype))
        return refined, edge_logits
