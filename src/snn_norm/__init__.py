"""snn-norm: Homeostatic normalization layers for ANNs and SNNs.

Public API:
    HomeostaticNorm             — drop-in replacement for BatchNorm2d / BatchNorm1d
    TemporalHomeostaticNorm2d   — per-timestep homeostatic norm for spiking conv stacks
    ANNCNN, SNNCNN              — reference VGG-style architectures used in the paper
"""

from .layers import HomeostaticNorm, TemporalHomeostaticNorm2d
from .models import ANNCNN, SNNCNN

__all__ = [
    "HomeostaticNorm",
    "TemporalHomeostaticNorm2d",
    "ANNCNN",
    "SNNCNN",
]

__version__ = "0.1.0"
