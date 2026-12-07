"""Entropy-ranked patch graphs, class-aligned K-means and reconstruction."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import OFFSETS, neighbor, partition


def semantic_permutation(scores):
    """Exact cluster-to-class assignment by subset DP; C<=16, no SciPy."""
    values = scores.detach().float().cpu().tolist()
    count = len(values)
    best = {0: (0., [])}
    for cluster in range(count):
        updated = {}
        for mask, (score, order) in best.items():
            for cls in range(count):
                bit = 1 << cls
                if not mask & bit:
                    key, total = mask | bit, score + values[cluster][cls]
                    if key not in updated or total > updated[key][0]:
                        updated[key] = (total, order + [cls])
        best = updated
    cluster_classes = best[(1 << count) - 1][1]
    return [cluster_classes.index(cls) for cls in range(count)]


def class_aligned_kmeans(tokens, probabilities, count, iterations):
    """Hard assignments, differentiable means; uses predictions, never labels."""
    # tokens [N,D], probabilities [N,C]. Class scores seed the clusters.
    weights = probabilities.float().clamp_min(1e-6)
    centers = (weights.T @ tokens) / weights.sum(0)[:, None]
    for _ in range(iterations):
        with torch.no_grad():
            distance = ((tokens.detach()[:, None] - centers.detach()[None]) ** 2).sum(-1)
            labels = distance.argmin(-1)
        updated = []
        for cls in range(count):
            member = labels == cls
            updated.append(tokens[member].mean(0) if member.any() else centers[cls])
        centers = torch.stack(updated)
    with torch.no_grad():
        labels = ((tokens.detach()[:, None] - centers.detach()[None]) ** 2).sum(-1).argmin(-1)
        scores = torch.stack([probabilities[labels == cls].sum(0) for cls in range(count)])
        permutation = semantic_permutation(scores)
    return centers[permutation]


class SemanticAssembly(nn.Module):
    def __init__(self, channels, classes, patch_size=4, max_patches=128, kmeans_steps=3):
        super().__init__()
        self.classes, self.patch_size = classes, patch_size
        self.max_patches, self.kmeans_steps = max_patches, kmeans_steps
        self.coarse = nn.Conv2d(channels, classes, 1)
        self.graph_weight = nn.Conv2d(channels, channels, 1, bias=False)
        self.reconstruct = nn.Sequential(nn.Conv2d(channels*2 + classes, channels, 1), nn.GELU())

    def forward(self, x):
        b, c, h, w = x.shape
        coarse = self.coarse(x)
        # Entropy, graph reductions, cosine scores and clustering stay FP32.
        with torch.autocast(x.device.type, enabled=False):
            probs = coarse.float().softmax(1)
            entropy = -(probs * probs.clamp_min(1e-8).log()).sum(1, keepdim=True) / math.log(self.classes)
            p = self.patch_size
            xp, _ = partition(self.graph_weight(x.float()), p)
            pp, _ = partition(probs, p)
            ep, _ = partition(entropy, p)
            valid, _ = partition(torch.ones_like(entropy), p)
            windows = xp.shape[0] // b
            xp = xp.reshape(b, windows, c, p, p)
            pp = pp.reshape(b, windows, self.classes, p, p)
            ep = ep.reshape(b, windows, p*p)
            valid = valid.reshape(b, windows, 1, p, p)
            ranking = ep.sum(-1) / valid.sum((-3, -2, -1)).clamp_min(1)
            selected = ranking.argsort(dim=1, descending=True)[:, :min(windows, self.max_patches)]
            reconstructed, similarities = [], []
            for batch in range(b):
                z = xp[batch, selected[batch]]
                pv = pp[batch, selected[batch]]
                vm = valid[batch, selected[batch]]
                # Sparse 8-neighbor graph including self loops; Eq. 14 degree product.
                degree = vm.clone()
                for dy, dx in OFFSETS:
                    degree = degree + neighbor(vm, dy, dx)
                aggregate = z / degree.square().clamp_min(1)
                for dy, dx in OFFSETS:
                    aggregate = aggregate + neighbor(z * vm, dy, dx) / (
                        degree * neighbor(degree, dy, dx)).clamp_min(1)
                nodes = F.relu(aggregate) * vm
                keep = vm[:, 0].reshape(-1).bool()
                tokens = nodes.permute(0, 2, 3, 1).reshape(-1, c)[keep]
                semantic = pv.permute(0, 2, 3, 1).reshape(-1, self.classes)[keep]
                centers = class_aligned_kmeans(tokens, semantic, self.classes, self.kmeans_steps)
                query = x[batch].float().flatten(1).T
                sim = F.normalize(query, dim=-1) @ F.normalize(centers, dim=-1).T
                response = sim.softmax(-1) @ centers
                reconstructed.append(response.T.reshape(c, h, w))
                similarities.append(sim.T.reshape(self.classes, h, w))
            reconstructed = torch.stack(reconstructed)
            similarities = torch.stack(similarities)
        fused = self.reconstruct(torch.cat((x, reconstructed.to(x.dtype), similarities.to(x.dtype)), 1))
        return x + fused, coarse + similarities.to(coarse.dtype), ranking
