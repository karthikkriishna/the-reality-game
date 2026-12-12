"""Recreation of Cherkashin, Farmer & Lloyd (2009), "The Reality Game"."""

from .game import Trajectory, kl_bernoulli, play, uniform_strategies
from .maps import (
    FIGURE_1_MAPS,
    RealityMap,
    arctan_endpoint_slope,
    arctan_map,
    linear,
    multimodal,
    objective,
    proportional,
    self_defeating,
    subjective,
)

__all__ = [
    "FIGURE_1_MAPS",
    "RealityMap",
    "Trajectory",
    "arctan_endpoint_slope",
    "arctan_map",
    "kl_bernoulli",
    "linear",
    "multimodal",
    "objective",
    "play",
    "proportional",
    "self_defeating",
    "subjective",
    "uniform_strategies",
]

__version__ = "0.1.0"
