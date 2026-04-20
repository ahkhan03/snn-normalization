"""Train a VGG-style ANN on CIFAR-10 with a choice of normalization layer.

Example runs:

    python examples/train_ann_cifar10.py --norm homeostatic --epochs 30
    python examples/train_ann_cifar10.py --norm batchnorm  --epochs 30
    python examples/train_ann_cifar10.py --norm none       --epochs 30

The paper's headline ANN comparison (Table II) uses:
    norm in {none, batchnorm, layernorm, homeostatic}
    epochs = 30, batch = 128, SGD + momentum 0.9, cosine LR from 0.1
    weight decay 5e-4 on conv/FC only (norm params excluded)
and reports best test accuracy across 3 seeds. The default flags here match
that protocol; pass --seed to sweep.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from tqdm import tqdm

from snn_norm import ANNCNN


def build_loaders(data_dir: str, batch: int) -> tuple[DataLoader, DataLoader]:
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    train = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    test = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)
    return (
        DataLoader(train, batch_size=batch, shuffle=True, num_workers=2, pin_memory=True),
        DataLoader(test, batch_size=256, shuffle=False, num_workers=2, pin_memory=True),
    )


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total


def split_params(model: nn.Module) -> tuple[list, list]:
    """Return (decay, no_decay) parameter lists, excluding norm params from decay."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("norm", "bn", "ln", "gamma", "beta", "gain", "bias")):
            no_decay.append(p)
        else:
            decay.append(p)
    return decay, no_decay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--norm", choices=["none", "batchnorm", "layernorm", "homeostatic"], default="homeostatic")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(args.device)
    print(f"[config] norm={args.norm} epochs={args.epochs} seed={args.seed} device={device}")

    train_loader, test_loader = build_loaders(args.data_dir, args.batch)

    model = ANNCNN(num_classes=10, norm=args.norm).to(device)
    decay, no_decay = split_params(model)
    opt = torch.optim.SGD(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, momentum=args.momentum, nesterov=True,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch:02d}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.item() * y.size(0)
        sched.step()
        acc = evaluate(model, test_loader, device)
        best_acc = max(best_acc, acc)
        dt = time.time() - t0
        print(f"[epoch {epoch:02d}] loss={running / len(train_loader.dataset):.4f} "
              f"test_acc={acc:.2f}% best={best_acc:.2f}% ({dt:.0f}s)")

    out_dir = Path("runs") / f"ann_{args.norm}_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "best_acc": best_acc, "args": vars(args)},
               out_dir / "checkpoint.pt")
    print(f"[done] best_acc={best_acc:.2f}% saved to {out_dir}")


if __name__ == "__main__":
    main()
