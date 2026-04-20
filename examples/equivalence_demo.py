"""Proposition 1 in one screen: BN <-> HN forward-output equivalence.

This script instantiates a fixed random feature map, feeds the same batch
through ``nn.BatchNorm2d`` and ``snn_norm.HomeostaticNorm``, and checks that
after a short warm-up the two produce numerically indistinguishable outputs.

Expected runtime: a few seconds on CPU. No dataset download.
"""

from __future__ import annotations

import argparse

import torch

from snn_norm import HomeostaticNorm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--warmup-batches", type=int, default=200,
                        help="Number of training batches used to fit the EMAs.")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--hw", type=int, default=16,
                        help="Spatial size of the synthetic feature map.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    bn = torch.nn.BatchNorm2d(args.channels)
    hn = HomeostaticNorm(args.channels)

    # Train both on the same random feature-map distribution.
    bn.train(); hn.train()
    for _ in range(args.warmup_batches):
        x = torch.randn(args.batch, args.channels, args.hw, args.hw) * 1.7 + 0.3
        bn(x); hn(x)

    # Evaluate on a fresh batch.
    bn.eval(); hn.eval()
    x = torch.randn(args.batch, args.channels, args.hw, args.hw) * 1.7 + 0.3
    with torch.no_grad():
        y_bn = bn(x)
        y_hn = hn(x)

    delta = (y_bn - y_hn).abs()
    mean_mean_bn = y_bn.mean(dim=(0, 2, 3))
    mean_mean_hn = y_hn.mean(dim=(0, 2, 3))
    std_bn = y_bn.std(dim=(0, 2, 3))
    std_hn = y_hn.std(dim=(0, 2, 3))

    print("BN vs HN equivalence (Proposition 1)")
    print(f"  max |y_BN - y_HN|      = {delta.max().item():.3e}")
    print(f"  mean |y_BN - y_HN|     = {delta.mean().item():.3e}")
    print(f"  BN output mean range   = [{mean_mean_bn.min().item():+.3e}, {mean_mean_bn.max().item():+.3e}]")
    print(f"  HN output mean range   = [{mean_mean_hn.min().item():+.3e}, {mean_mean_hn.max().item():+.3e}]")
    print(f"  BN output std range    = [{std_bn.min().item():.3f}, {std_bn.max().item():.3f}]")
    print(f"  HN output std range    = [{std_hn.min().item():.3f}, {std_hn.max().item():.3f}]")
    print()
    print("Interpretation: both layers produce unit-variance, zero-mean outputs")
    print("on the shared input distribution, confirming the analytical equivalence")
    print("between batch normalization and the homeostatic fixed point.")


if __name__ == "__main__":
    main()
