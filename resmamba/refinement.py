"""Cross-scale difference responses and channelwise patch-mean masks."""
import torch
from torch import nn
from torch.nn import functional as F


class RelationalRefinement(nn.Module):
    def __init__(self, patch_size=4):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, features):
        size = features[0].shape[-2:]
        common = torch.stack([F.interpolate(x, size=size, mode='bilinear', align_corners=False)
                              for x in features]).mean(0)
        outputs, masks = [], []
        for x in features:
            reference = F.interpolate(common, size=x.shape[-2:], mode='bilinear', align_corners=False)
            difference = (x - reference).abs()
            p = self.patch_size
            hp, wp = (x.shape[-2] + p - 1) // p * p, (x.shape[-1] + p - 1) // p * p
            response = F.avg_pool2d(F.pad(difference, (0, wp-x.shape[-1], 0, hp-x.shape[-2])), p)
            mask = (response >= response.mean((-2, -1), keepdim=True)).to(x.dtype)
            mask = F.interpolate(mask, size=(hp, wp), mode='nearest')[..., :x.shape[-2], :x.shape[-1]]
            outputs.append(x * mask)
            masks.append(mask)
        return outputs, masks
