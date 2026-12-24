"""Verify mixed precision and find the batch size this GPU can train. Uses random data.

python -m tools.check_gpu --batch-sizes 16 32 64 --views 1
python -m tools.check_gpu --batch-sizes 8 --views 8 --checkpoint-grad
"""
import argparse
import copy
import time

import torch
from torch.amp import GradScaler

from config import cfg
from core.train import amp_dtype, build_models, build_optimizer, train_step

TRAIN_SAMPLES = 30643   # ShapeNet.json training split


def run(c, batch, views, precision, steps=8, warmup=3):
    c.TRAIN.PRECISION = precision
    device = torch.device('cuda')
    torch.manual_seed(0)
    models = {k: m.to(device).train() for k, m in build_models(c).items()}
    optimizer, scheduler = build_optimizer(c, models)
    for group in optimizer.param_groups:
        group['lr'] = group['initial_lr']          # undo warm-up
    scaler = GradScaler('cuda', enabled=amp_dtype(c, device) == torch.float16)
    images = torch.randn(batch, views, 3, 224, 224, device=device)
    truth = (torch.rand(batch, 32, 32, 32, device=device) > 0.95).float()
    losses = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        if step == warmup:
            torch.cuda.synchronize()
            start = time.time()
        losses.append(train_step(c, models, optimizer, scaler, images, truth, 0, device)[1])
    torch.cuda.synchronize()
    rate = batch * (steps - warmup) / (time.time() - start)
    finite = all(torch.isfinite(p).all() for m in models.values() for p in m.parameters())
    ok = finite and all(x == x for x in losses) and losses[-1] < losses[0]
    print(f'{precision} batch={batch} views={views}: {rate:.1f} samples/s, '
          f'peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, '
          f'loss {losses[0]:.4f} -> {losses[-1]:.4f}, scale {scaler.get_scale():g}, '
          f'{"OK" if ok else "PROBLEM"}; one epoch of compute ~{TRAIN_SAMPLES / rate / 60:.1f} min')
    return losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-sizes', type=int, nargs='+', default=[16, 32, 64])
    parser.add_argument('--views', type=int, default=1)
    parser.add_argument('--checkpoint-grad', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('No GPU.')
    print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).total_memory // 2**20, 'MiB')
    mixed = 'bf16' if torch.cuda.get_device_capability()[0] >= 8 else 'fp16'
    for batch in args.batch_sizes:
        c = copy.deepcopy(cfg)
        c.TRAIN.GRAD_CHECKPOINT = args.checkpoint_grad
        try:
            full = run(c, batch, args.views, 'fp32')
        except torch.cuda.OutOfMemoryError:
            print(f'fp32 batch={batch}: out of memory')
            full = None
        torch.cuda.empty_cache()
        try:
            half = run(c, batch, args.views, mixed)
            if full:
                gap = abs(full[0] - half[0]) / full[0]
                print(f'  first-step loss difference vs fp32: {gap:.2%} '
                      f'({"OK" if gap < 0.01 else "INVESTIGATE"})')
        except torch.cuda.OutOfMemoryError:
            print(f'{mixed} batch={batch}: out of memory')
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
