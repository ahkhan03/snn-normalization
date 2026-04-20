"""Homeostatic normalization layers.

Two layers are exported:

    HomeostaticNorm           — for static (artificial) neural networks
    TemporalHomeostaticNorm2d — for spiking neural networks (per-timestep)

Both are derived from the same quadratic-programming formulation

    min_{g, b}  (rate - target_rate)^2 + lambda_g * (g - 1)^2 + lambda_b * b^2

in which the gain ``g`` and bias ``b`` play the role of synaptic scaling and
intrinsic-plasticity shift, respectively. Under a small-perturbation expansion,
the optimal homeostatic gain satisfies ``g* -> 1/sigma`` and the bias satisfies
``b* -> target_mean``; these fixed points coincide with the standard batch
normalization operation, but are reached by an online EMA update rather than
by using mini-batch statistics in the forward pass at evaluation time.

The paper that accompanies this code reports a 22x asymmetric dependency gap:
removing normalization costs 3.49 pp of accuracy in an artificial CNN but 76.2
pp (collapse to chance) in the equivalent spiking CNN. See README.md.
"""

from __future__ import annotations

import torch
import torch.nn as nn


__all__ = ["HomeostaticNorm", "TemporalHomeostaticNorm2d"]


class HomeostaticNorm(nn.Module):
    """Homeostatic normalization for static neural networks.

    Forward pass:

        x_norm = gain * (x - mean) + bias                # homeostatic affine
        y      = gamma * x_norm + beta                   # learnable affine (if affine=True)

    In training mode the batch ``mean`` is used and ``gain``, ``bias`` are
    updated by an EMA step toward their homeostatic targets
    (``target_std / current_std`` and ``target_mean`` respectively). In eval
    mode the running ``mean`` is used and the homeostatic parameters are frozen.

    The batch statistics of the forward pass enter only through the centering
    term; the variance normalization is produced by the learned gain buffer,
    which removes the reliance on mini-batch variance at inference time and
    makes the layer compatible with batch size 1.

    Parameters
    ----------
    num_features
        Number of channels (for 4-D conv input) or features (for 2-D FC input).
    target_mean, target_var
        The homeostatic targets. Defaults match the standard BatchNorm contract
        of zero mean, unit variance.
    affine
        If True, adds a learnable ``gamma`` / ``beta`` pair on top of the
        homeostatic parameters, matching the BatchNorm interface.
    eps
        Numerical stabilizer inside the sqrt.
    momentum
        EMA rate for running statistics and the homeostatic update.
    """

    def __init__(
        self,
        num_features: int,
        target_mean: float = 0.0,
        target_var: float = 1.0,
        affine: bool = True,
        eps: float = 1e-5,
        momentum: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.target_mean = float(target_mean)
        self.target_var = float(target_var)
        self.affine = bool(affine)
        self.eps = float(eps)
        self.momentum = float(momentum)

        self.register_buffer("gain", torch.ones(num_features))
        self.register_buffer("bias", torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

        if self.affine:
            self.gamma = nn.Parameter(torch.ones(num_features))
            self.beta = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("gamma", None)
            self.register_parameter("beta", None)

    @staticmethod
    def _reduce_dims(x: torch.Tensor) -> tuple[int, ...]:
        if x.dim() == 4:
            return (0, 2, 3)
        if x.dim() == 2:
            return (0,)
        raise ValueError(f"HomeostaticNorm: unsupported input dim {x.dim()}")

    @staticmethod
    def _view(param: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return param.view(1, -1, 1, 1) if x.dim() == 4 else param.view(1, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dims = self._reduce_dims(x)

        if self.training:
            mean = x.mean(dim=dims)
            var = x.var(dim=dims, unbiased=False)

            with torch.no_grad():
                self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
                self.num_batches_tracked += 1

                current_std = torch.sqrt(var + self.eps)
                target_std = torch.sqrt(torch.tensor(self.target_var, device=current_std.device))
                self.gain = (self.gain + self.momentum * (target_std / current_std - self.gain)).clamp_(0.1, 10.0)
                self.bias = self.bias + self.momentum * (self.target_mean - self.bias)
        else:
            mean = self.running_mean

        x_norm = self._view(self.gain, x) * (x - self._view(mean, x)) + self._view(self.bias, x)

        if self.affine:
            x_norm = self._view(self.gamma, x) * x_norm + self._view(self.beta, x)

        return x_norm

    def extra_repr(self) -> str:
        return (
            f"{self.num_features}, target_mean={self.target_mean}, "
            f"target_var={self.target_var}, affine={self.affine}"
        )


class TemporalHomeostaticNorm2d(nn.Module):
    """Per-timestep homeostatic normalization for 2-D spiking conv layers.

    Each of the ``num_steps`` time steps maintains its own ``gain`` and
    ``bias`` buffer together with its own running statistics and (optional)
    learnable ``gamma`` / ``beta`` parameters. After the per-step homeostatic
    update, a one-step EMA blends consecutive time steps to enforce smoothness
    along the temporal dimension, which stabilizes surrogate-gradient training
    in the LIF regime.

    Forward signature takes an extra timestep index ``t`` relative to the
    static variant.

    Parameters
    ----------
    num_features
        Number of input channels.
    num_steps
        Number of LIF time steps per sample.
    target_mean, target_var
        Homeostatic targets (shared across time).
    temporal_smoothing
        Weight of the one-step temporal EMA blend, in [0, 1]. 0 disables
        blending (independent time steps); 1 copies the previous step.
    affine, eps, momentum
        See ``HomeostaticNorm``.
    """

    def __init__(
        self,
        num_features: int,
        num_steps: int,
        target_mean: float = 0.0,
        target_var: float = 1.0,
        temporal_smoothing: float = 0.1,
        affine: bool = True,
        eps: float = 1e-5,
        momentum: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.num_steps = num_steps
        self.target_mean = float(target_mean)
        self.target_var = float(target_var)
        self.temporal_smoothing = float(temporal_smoothing)
        self.affine = bool(affine)
        self.eps = float(eps)
        self.momentum = float(momentum)

        self.register_buffer("gain", torch.ones(num_steps, num_features))
        self.register_buffer("bias", torch.zeros(num_steps, num_features))
        self.register_buffer("running_mean", torch.zeros(num_steps, num_features))
        self.register_buffer("running_var", torch.ones(num_steps, num_features))

        if self.affine:
            self.gamma = nn.Parameter(torch.ones(num_steps, num_features))
            self.beta = nn.Parameter(torch.zeros(num_steps, num_features))
        else:
            self.register_parameter("gamma", None)
            self.register_parameter("beta", None)

    def forward(self, x: torch.Tensor, t: int) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(
                f"TemporalHomeostaticNorm2d expects (N, C, H, W), got dim {x.dim()}"
            )
        N, C, H, W = x.shape

        if self.training:
            mean = x.mean(dim=(0, 2, 3))
            var = x.var(dim=(0, 2, 3), unbiased=False)

            with torch.no_grad():
                self.running_mean[t] = (1 - self.momentum) * self.running_mean[t] + self.momentum * mean
                self.running_var[t] = (1 - self.momentum) * self.running_var[t] + self.momentum * var

                current_std = torch.sqrt(var + self.eps)
                target_std = torch.sqrt(torch.tensor(self.target_var, device=x.device))
                self.gain[t] = (self.gain[t] + self.momentum * (target_std / current_std - self.gain[t])).clamp(0.1, 10.0)
                self.bias[t] = self.bias[t] + self.momentum * (self.target_mean - self.bias[t])

                if t > 0:
                    self.gain[t] = (1 - self.temporal_smoothing) * self.gain[t] + self.temporal_smoothing * self.gain[t - 1]
                    self.bias[t] = (1 - self.temporal_smoothing) * self.bias[t] + self.temporal_smoothing * self.bias[t - 1]
        else:
            mean = self.running_mean[t]

        mean_r = mean.view(1, C, 1, 1)
        gain_r = self.gain[t].clone().view(1, C, 1, 1)
        bias_r = self.bias[t].clone().view(1, C, 1, 1)

        x_norm = gain_r * (x - mean_r) + bias_r

        if self.affine:
            x_norm = self.gamma[t].view(1, C, 1, 1) * x_norm + self.beta[t].view(1, C, 1, 1)

        return x_norm

    def temporal_smoothness_loss(self) -> torch.Tensor:
        """Quadratic cost on the first difference of the learnable affine."""
        if not self.affine:
            return torch.tensor(0.0)
        gamma_diff = (self.gamma[1:] - self.gamma[:-1]).pow(2).sum()
        beta_diff = (self.beta[1:] - self.beta[:-1]).pow(2).sum()
        return gamma_diff + beta_diff

    def extra_repr(self) -> str:
        return (
            f"{self.num_features}, num_steps={self.num_steps}, "
            f"temporal_smoothing={self.temporal_smoothing}, affine={self.affine}"
        )
