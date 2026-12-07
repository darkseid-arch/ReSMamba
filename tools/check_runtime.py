"""Explicit target-machine numerical checks. Not executed during preparation."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--backend', choices=['torch', 'cuda'], default='torch')
    parser.add_argument('--precision', choices=['fp32', 'fp16', 'bf16'], default='fp32')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from gpu_runtime import require_device, Precision, floats
    from resmamba.geometry import neighbor, traversal_orders
    from resmamba.scan import selective_scan_torch
    from resmamba.model import ReSMamba
    from resmamba.losses import segmentation_loss
    device = require_device(args.device)
    torch.manual_seed(17)
    # Parallel recurrence against a literal sequential oracle, independent of model.
    u = torch.randn(2, 3, 19, device=device)
    delta = torch.rand_like(u)*.1
    A = -torch.rand(3, 4, device=device)
    B, C = torch.randn(2, 4, 19, device=device), torch.randn(2, 4, 19, device=device)
    D = torch.randn(3, device=device)
    reference = selective_scan_torch(u, delta, A, B, C, D, chunk_size=7)
    state, sequence = torch.zeros(2, 3, 4, device=device), []
    for index in range(19):
        state = (delta[..., index, None]*A).exp()*state + delta[..., index, None]*B[:, None, :, index]*u[..., index, None]
        sequence.append((state*C[:, None, :, index]).sum(-1)+D*u[..., index])
    torch.testing.assert_close(reference, torch.stack(sequence, -1), atol=2e-5, rtol=2e-5)
    if args.backend == 'cuda':
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        accelerated = selective_scan_fn(u, delta, A, B, C, D)
        torch.testing.assert_close(reference, accelerated, atol=2e-4, rtol=2e-4)
    for order in traversal_orders(7, 9, device):
        assert torch.equal(order.sort().values, torch.arange(63, device=device))
    border = torch.ones(1, 1, 3, 3, device=device)
    assert neighbor(border, 0, 1)[..., -1].sum() == 0
    cfg = {'num_classes': 4, 'widths': [8, 16, 32, 64], 'depths': [1, 1, 1, 1],
           'decoder_dim': 8, 'state_dim': 4, 'window_size': 4, 'patch_size': 2,
           'max_patches': 8, 'kmeans_steps': 2, 'backend': args.backend}
    model = ReSMamba(cfg).to(device).train()
    precision = Precision(device, args.precision)
    image = torch.rand(1, 3, 35, 41, device=device)
    target = torch.randint(0, 4, (1, 35, 41), device=device)
    target[:, :2, :2] = 255
    with precision.autocast():
        output = model(image)
    assert output['logits'].shape == (1, 4, 35, 41)
    loss, _ = segmentation_loss(floats(output), target)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    precision.backward_step(loss, optimizer, model.parameters(), 1.)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    model.eval()
    with torch.no_grad():
        output = model(image)
        zero, _ = segmentation_loss(output, torch.full_like(target, 255))
    assert zero.item() == 0
    print(json.dumps({'status': 'passed', 'device': str(device), 'backend': args.backend,
                      'precision': args.precision, 'loss': float(loss.detach()),
                      'scope': 'Compact synthetic numerical checks only; no dataset accuracy claim'}, indent=2))


if __name__ == '__main__':
    main()
