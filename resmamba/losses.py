"""CE + squared-denominator Dice + masked multiclass connectivity BCE."""
import torch
from torch.nn import functional as F
from .geometry import OFFSETS, neighbor


def connectivity_loss(edge_logits, target, classes, ignore_index, padded_size):
    # Match model right/bottom padding before resizing the target to a decoder grid.
    ph, pw = padded_size
    padded = F.pad(target, (0, pw-target.shape[-1], 0, ph-target.shape[-2]), value=ignore_index)
    labels = F.interpolate(padded[:, None].float(), size=edge_logits.shape[-2:], mode='nearest')[:, 0].long()
    center_valid = labels != ignore_index
    safe = labels.masked_fill(~center_valid, 0)
    onehot = F.one_hot(safe, classes).permute(0, 3, 1, 2).float()
    valid = center_valid[:, None].float()
    truths, masks = [], []
    for dy, dx in OFFSETS:
        both = valid * neighbor(valid, dy, dx)
        truths.append(onehot * neighbor(onehot, dy, dx))
        masks.append(both)
    truth, mask = torch.stack(truths, 2), torch.stack(masks, 2)
    error = F.binary_cross_entropy_with_logits(edge_logits.float(), truth, reduction='none')
    return (error * mask).sum() / (mask.sum() * classes).clamp_min(1)


def segmentation_loss(output, target, dice_weight=1., connectivity_weight=1., ignore_index=255):
    logits = output['logits'].float()
    valid = target != ignore_index
    if not valid.any():
        # Keep every output attached to the graph while avoiding all-ignore CE NaNs.
        zero = logits.sum()*0 + sum(x.float().sum()*0 for x in output['connectivity'])
        return zero, {'ce': 0., 'dice': 0., 'connectivity': 0.}
    classes = logits.shape[1]
    ce = F.cross_entropy(logits, target, ignore_index=ignore_index)
    safe = target.masked_fill(~valid, 0)
    onehot = F.one_hot(safe, classes).permute(0, 3, 1, 2).float()
    p = logits.softmax(1) * valid[:, None]
    onehot = onehot * valid[:, None]
    # Conventional global multiclass soft Dice; paper Eq. 26 typography is ambiguous.
    dice = 1 - (2*(p*onehot).sum()+1e-6) / (p.square().sum()+onehot.square().sum()+1e-6)
    conn = torch.stack([connectivity_loss(e, target, classes, ignore_index, output['padded_size'])
                        for e in output['connectivity']]).mean()
    loss = ce + dice_weight*dice + connectivity_weight*conn
    return loss, {'ce': float(ce.detach()), 'dice': float(dice.detach()), 'connectivity': float(conn.detach())}
