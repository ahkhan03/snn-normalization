"""Reference architectures used in the accompanying paper.

The same VGG-style backbone is instantiated in two variants:

    ANNCNN — a static convolutional classifier (12 conv + 1 FC).
    SNNCNN — its spiking counterpart, with LIF neurons and per-timestep norm.

Both accept a ``norm`` keyword that selects the normalization layer. The
architectures match the experimental setup used to produce Table II of the
paper (3.49 pp gap in the ANN vs 76.2 pp gap in the SNN when normalization
is removed).
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn

from .layers import HomeostaticNorm, TemporalHomeostaticNorm2d

try:
    import snntorch as snn
    from snntorch import surrogate
    _HAS_SNNTORCH = True
except ImportError:
    _HAS_SNNTORCH = False


__all__ = ["ANNCNN", "SNNCNN"]


# ----------------------------------------------------------------------------
# ANN
# ----------------------------------------------------------------------------

class ANNCNN(nn.Module):
    """VGG-style CNN for 32x32 RGB classification.

    Parameters
    ----------
    num_classes
        Number of output classes (default 10 for CIFAR-10).
    norm
        One of ``"none"``, ``"batchnorm"``, ``"layernorm"``, ``"homeostatic"``.
    in_channels
        Number of input channels (3 for CIFAR-10).
    """

    def __init__(
        self,
        num_classes: int = 10,
        norm: str = "homeostatic",
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        self.norm_type = norm.lower()

        def n(c: int, *, conv: bool = True) -> nn.Module:
            return self._make_norm(c, conv=conv)

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1), n(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),         n(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, padding=1),        n(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),       n(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, padding=1),       n(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),       n(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            n(512, conv=False),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def _make_norm(self, c: int, *, conv: bool = True) -> nn.Module:
        if self.norm_type == "none":
            return nn.Identity()
        if self.norm_type == "batchnorm":
            return nn.BatchNorm2d(c) if conv else nn.BatchNorm1d(c)
        if self.norm_type == "layernorm":
            return nn.GroupNorm(1, c) if conv else nn.LayerNorm(c)
        if self.norm_type == "homeostatic":
            return HomeostaticNorm(c)
        raise ValueError(f"ANNCNN: unknown norm '{self.norm_type}'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# ----------------------------------------------------------------------------
# SNN
# ----------------------------------------------------------------------------

def _ensure_snntorch() -> None:
    if not _HAS_SNNTORCH:
        raise ImportError(
            "snnTorch is required for SNNCNN. Install the examples extra:\n"
            "    pip install 'snn-norm[examples]'\n"
            "or\n"
            "    pip install snntorch"
        )


class _BNTT2d(nn.Module):
    """Batch Normalization Through Time (Kim & Panda, 2021), baseline."""

    def __init__(self, num_features: int, num_steps: int) -> None:
        super().__init__()
        self.bns = nn.ModuleList([nn.BatchNorm2d(num_features) for _ in range(num_steps)])

    def forward(self, x: torch.Tensor, t: int) -> torch.Tensor:
        return self.bns[t](x)


class _THN1dAdapter(nn.Module):
    """Wrap TemporalHomeostaticNorm2d so it can be applied to FC outputs.

    Reshapes (N, C) <-> (N, C, 1, 1) around the 2-D implementation, which keeps
    the layer definition centralized in layers.py.
    """

    def __init__(self, num_features: int, num_steps: int) -> None:
        super().__init__()
        self.inner = TemporalHomeostaticNorm2d(num_features, num_steps)

    def forward(self, x: torch.Tensor, t: int) -> torch.Tensor:
        return self.inner(x.unsqueeze(-1).unsqueeze(-1), t).squeeze(-1).squeeze(-1)

    def temporal_smoothness_loss(self) -> torch.Tensor:
        return self.inner.temporal_smoothness_loss()


class SNNCNN(nn.Module):
    """Spiking VGG-style CNN for 32x32 RGB classification.

    The forward pass loops over ``num_steps`` LIF time steps and accumulates
    the output-layer membrane potential; the returned logits are the
    time-averaged membrane potential, which provides a smooth surrogate for
    the cross-entropy loss.

    Parameters
    ----------
    num_classes
        Number of output classes.
    norm
        One of ``"none"``, ``"bntt"``, ``"homeostatic"``.
    num_steps
        Number of LIF time steps per sample.
    beta
        LIF membrane-decay factor in [0, 1].
    in_channels
        Number of input channels.
    """

    def __init__(
        self,
        num_classes: int = 10,
        norm: str = "homeostatic",
        num_steps: int = 25,
        beta: float = 0.9,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        _ensure_snntorch()

        self.norm_type = norm.lower()
        self.num_steps = num_steps
        self.beta = beta

        spike_grad = surrogate.fast_sigmoid(slope=25)

        def conv(cin: int, cout: int) -> nn.Conv2d:
            return nn.Conv2d(cin, cout, 3, padding=1, bias=False)

        def lif(out_layer: bool = False) -> nn.Module:
            return snn.Leaky(
                beta=beta, spike_grad=spike_grad, init_hidden=True, output=out_layer
            )

        # Two conv+norm+LIF blocks per stage; 3 stages with MaxPool between.
        self.conv1, self.norm1, self.lif1 = conv(in_channels, 64), self._make_norm(64), lif()
        self.conv2, self.norm2, self.lif2 = conv(64, 64),         self._make_norm(64), lif()
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv3, self.norm3, self.lif3 = conv(64, 128),  self._make_norm(128), lif()
        self.conv4, self.norm4, self.lif4 = conv(128, 128), self._make_norm(128), lif()
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv5, self.norm5, self.lif5 = conv(128, 256), self._make_norm(256), lif()
        self.conv6, self.norm6, self.lif6 = conv(256, 256), self._make_norm(256), lif()
        self.pool3 = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(256 * 4 * 4, 512, bias=False)
        self.norm7 = self._make_norm(512, conv=False)
        self.lif7 = lif()

        self.fc2 = nn.Linear(512, num_classes, bias=False)
        self.lif_out = lif(out_layer=True)

    def _make_norm(
        self, c: int, *, conv: bool = True
    ) -> Optional[Union[_BNTT2d, TemporalHomeostaticNorm2d, nn.ModuleList]]:
        if self.norm_type == "none":
            return None
        if self.norm_type == "bntt":
            if conv:
                return _BNTT2d(c, self.num_steps)
            return nn.ModuleList([nn.BatchNorm1d(c) for _ in range(self.num_steps)])
        if self.norm_type == "homeostatic":
            if conv:
                return TemporalHomeostaticNorm2d(c, self.num_steps)
            return _THN1dAdapter(c, self.num_steps)
        raise ValueError(f"SNNCNN: unknown norm '{self.norm_type}'")

    def _apply_norm(self, x: torch.Tensor, norm, t: int) -> torch.Tensor:
        if norm is None:
            return x
        if isinstance(norm, (_BNTT2d, TemporalHomeostaticNorm2d, _THN1dAdapter)):
            return norm(x, t)
        if isinstance(norm, nn.ModuleList):
            return norm[t](x)
        raise TypeError(f"Unexpected norm type: {type(norm)}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lif_layer in (
            self.lif1, self.lif2, self.lif3, self.lif4,
            self.lif5, self.lif6, self.lif7, self.lif_out,
        ):
            if hasattr(lif_layer, "reset_mem"):
                lif_layer.reset_mem()
            else:
                lif_layer.init_leaky()

        # NOTE (2026-08 fidelity fix): each LIF must be invoked EXACTLY ONCE per
        # timestep. The previous `lif(cur)[0] if isinstance(lif(cur), tuple)
        # else lif(cur)` pattern evaluated the call twice, and snnTorch layers
        # with init_hidden=True advance their membrane state on every call —
        # so hidden layers integrated each input twice per timestep, giving this
        # repo hotter dynamics than the paper's pipeline. Do not reintroduce
        # the ternary-with-two-calls pattern.
        def _once(lif_layer: nn.Module, cur: torch.Tensor) -> torch.Tensor:
            out = lif_layer(cur)
            return out[0] if isinstance(out, tuple) else out

        mem_sum: torch.Tensor = torch.zeros(1, device=x.device)  # broadcast-safe scalar init
        for t in range(self.num_steps):
            cur = self._apply_norm(self.conv1(x), self.norm1, t)
            spk = _once(self.lif1, cur)
            cur = self._apply_norm(self.conv2(spk), self.norm2, t)
            spk = _once(self.lif2, cur)
            spk = self.pool1(spk)

            cur = self._apply_norm(self.conv3(spk), self.norm3, t)
            spk = _once(self.lif3, cur)
            cur = self._apply_norm(self.conv4(spk), self.norm4, t)
            spk = _once(self.lif4, cur)
            spk = self.pool2(spk)

            cur = self._apply_norm(self.conv5(spk), self.norm5, t)
            spk = _once(self.lif5, cur)
            cur = self._apply_norm(self.conv6(spk), self.norm6, t)
            spk = _once(self.lif6, cur)
            spk = self.pool3(spk)

            cur = self.fc1(spk.view(spk.size(0), -1))
            cur = self._apply_norm(cur, self.norm7, t)
            spk = _once(self.lif7, cur)

            cur = self.fc2(spk)
            _spk_out, mem_out, *_ = self.lif_out(cur)
            mem_sum = mem_sum + mem_out

        # Time-averaged membrane readout — identical to the paper pipeline
        # (analysis/utils/models.py returns mem_sum / num_steps; its docstring
        # says "summed", which is wrong — trust the return statement).
        return mem_sum / self.num_steps

    def temporal_smoothness_loss(self) -> torch.Tensor:
        loss = torch.tensor(0.0)
        for n_ in (self.norm1, self.norm2, self.norm3, self.norm4, self.norm5, self.norm6, self.norm7):
            if n_ is not None and hasattr(n_, "temporal_smoothness_loss"):
                loss = loss + n_.temporal_smoothness_loss()
        return loss
