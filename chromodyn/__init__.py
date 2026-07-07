"""chromodyn
=========

A small, modular toolkit for chromatin-dynamics simulations on top of OpenMM.

The codebase is split by responsibility:

* :mod:`chromodyn.config`      - dataclass configuration containers
* :mod:`chromodyn.geometry`    - starting-structure builders, sequence parsing
* :mod:`chromodyn.energy`      - force / potential factories
* :mod:`chromodyn.io_formats`  - coordinate readers and writers
* :mod:`chromodyn.engine`      - the integration orchestrator
* :mod:`chromodyn.optimizer`   - Adam-based Hi-C parameter refinement

Typical use::

    from chromodyn import ChromatinEngine, EngineConfig

    eng = ChromatinEngine(EngineConfig(temperature=1.0, timestep=0.01))
    eng.configure_platform("CUDA").set_output_dir("./")
    coords = eng.seed_helix("seq_chr10")
    eng.load_structure(coords, center=True)
    ...
"""

from .config import AdamConfig, EngineConfig, InteractionParams, PlatformConfig
from .engine import ChromatinEngine
from .maxent import MaxEntRefiner
from .optimizer import AdamRefiner

# The analysis subpackage pulls in optional heavy deps (scikit-learn, etc.) only
# when actually used; importing the class itself is cheap.
from .analysis import TrajectoryStudio

__all__ = [
    "ChromatinEngine",
    "AdamRefiner",
    "MaxEntRefiner",
    "TrajectoryStudio",
    "EngineConfig",
    "PlatformConfig",
    "InteractionParams",
    "AdamConfig",
]

__version__ = "0.1.0"
