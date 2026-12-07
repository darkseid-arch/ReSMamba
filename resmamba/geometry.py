"""Border-safe spatial relations. No circular padding or wraparound edges."""
import torch
from torch.nn import functional as F

OFFSETS = ((-1, 0), (0, -1), (0, 1), (1, 0),
           (-1, -1), (-1, 1), (1, -1), (1, 1))


def neighbor(x, dy, dx):
    """Output at (y,x) reads input at (y+dy,x+dx), with zero outside."""
    h, w = x.shape[-2:]
    padded = F.pad(x, (1, 1, 1, 1))
    return padded[..., 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]


def valid_neighbors(x, dy, dx):
    return neighbor(torch.ones_like(x[:, :1]), dy, dx)


def partition(x, size):
    b, c, h, w = x.shape
    hp, wp = (h + size - 1) // size * size, (w + size - 1) // size * size
    padded = F.pad(x, (0, wp - w, 0, hp - h))
    windows = padded.reshape(b, c, hp // size, size, wp // size, size)
    windows = windows.permute(0, 2, 4, 1, 3, 5).reshape(-1, c, size, size)
    return windows, (b, c, h, w, hp, wp)


def unpartition(windows, shape, size):
    b, c, h, w, hp, wp = shape
    x = windows.reshape(b, hp // size, wp // size, c, size, size)
    return x.permute(0, 3, 1, 4, 2, 5).reshape(b, c, hp, wp)[..., :h, :w]


def traversal_orders(h, w, device):
    """Row, column, diagonal and antidiagonal permutations of every pixel."""
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    row = (y * w + x).flatten()
    keys = ((x * h + y), ((y + x) * h + y), ((y - x + w - 1) * h + y))
    return (row,) + tuple(k.flatten().argsort() for k in keys)
