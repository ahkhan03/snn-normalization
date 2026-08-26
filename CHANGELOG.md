# Changelog

## v0.1.1 — 2026-08 training-path fidelity fix

The initial release's SNN forward pass did not implement the paper's stated
single-update LIF dynamics: the expression
`lif(cur)[0] if isinstance(lif(cur), tuple) else lif(cur)` evaluated each
hidden LIF layer **twice per timestep**, and snnTorch layers created with
`init_hidden=True` advance their membrane state on every call — so every
hidden layer integrated its input twice per timestep, giving the released
model hotter membrane dynamics than the paper's evaluated pipeline. We thank
the reviewer of the accompanying manuscript whose independent run of this
repository surfaced the discrepancy.

Changes:

- `src/snn_norm/models.py`: each hidden LIF is now invoked exactly once per
  timestep (`_once()` helper); the readout is the time-averaged membrane
  potential, matching the paper pipeline.
- `examples/train_snn_cifar10.py`: defaults aligned with the paper's training
  path (batch 128, CIFAR-10 normalization constants, weight decay 1e-5 on
  conv/fc weights only, gradient-norm clipping 1.0, `--beta` exposed with the
  paper's 0.5 default).

Behavioral note: with the corrected single-update dynamics and the paper
configuration, `--norm none` exhibits initialization-time spike death and does
not train; the double-update dynamics of v0.1.0 could train without
normalization at reduced learning rates. The accompanying paper's revision
characterizes when unnormalized training is and is not possible (learning
rate x membrane leak x initialization).

## v0.1.0 — Initial public release
