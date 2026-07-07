"""Configuration containers for the chromodyn package.

Everything that used to live as a pile of keyword arguments on the old
simulation object is gathered here into small, explicit dataclasses.  The
engine consumes these objects, so a run can be described entirely by data
before a single OpenMM call is made.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

# Conversion factor between reduced temperature units and kJ/mol.  The legacy
# code buried this constant inline; we name it instead.
_KT_SCALE = 0.008314


@dataclass
class EngineConfig:
    """Top level knobs for an integration run.

    Attributes mirror the physical meaning rather than the abbreviations used
    in the original script.
    """

    timestep: float = 0.01
    collision_rate: float = 0.1
    temperature: float = 1.0
    name: str = "Chromosome"
    bond_length: float = 1.0
    mass_scale: float = 1.0
    verbose: bool = False
    reinit_velocities: bool = True

    #: critical kinetic energy above which a block is considered to have blown up
    blowup_threshold: float = 5.0e7

    def reduced_temperature(self) -> float:
        """Temperature expressed in the engine's internal reduced units."""
        return self.temperature / _KT_SCALE


@dataclass
class PlatformConfig:
    """Where and how the integration is executed."""

    backend: str = "CUDA"
    integrator: str = "langevin"
    precision: str = "mixed"
    device_index: str = "0"
    gpu: str = "default"
    error_tolerance: Optional[float] = None
    periodic: bool = False
    box: Optional[Sequence[float]] = None


@dataclass
class InteractionParams:
    """Shared parameters for the soft tanh crosslink potentials."""

    mu: float = 3.22
    rc: float = 1.78
    cutoff: float = 3.0


@dataclass
class AdamConfig:
    """Hyper-parameters for the gradient based parameter refinement."""

    mu: float = 3.22
    rc: float = 1.78
    learning_rate: float = 0.01
    decay_first: float = 0.9
    decay_second: float = 0.999
    epsilon: float = 1e-8
    iteration: int = 1
    flavour: str = "classic"           # "classic" or "qh"
    resume: bool = False
    store_path: str = ""
    qh_nu1: float = 0.7
    qh_nu2: float = 1.0


#: Pairwise affinities between chromatin annotation classes.  Retained verbatim
#: as reference data; the rows/cols are A1, A2, B1, B2, B3, B4, NA.
ANNOTATION_AFFINITY = [
    [-0.268028, -0.274604, -0.262513, -0.258880, -0.266760, -0.266760, -0.225646],
    [-0.274604, -0.299261, -0.286952, -0.281154, -0.301320, -0.301320, -0.245080],
    [-0.262513, -0.286952, -0.342020, -0.321726, -0.336630, -0.336630, -0.209919],
    [-0.258880, -0.281154, -0.321726, -0.330443, -0.329350, -0.329350, -0.282536],
    [-0.266760, -0.301320, -0.336630, -0.329350, -0.341230, -0.341230, -0.349490],
    [-0.266760, -0.301320, -0.336630, -0.329350, -0.341230, -0.341230, -0.349490],
    [-0.225646, -0.245080, -0.209919, -0.282536, -0.349490, -0.349490, -0.255994],
]
