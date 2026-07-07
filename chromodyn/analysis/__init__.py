"""chromodyn.analysis
====================

Post-simulation trajectory analysis.  The original monolithic toolkit is split
here into themed *mixins*, each living in its own module:

* :mod:`~chromodyn.analysis.loader`        - open .store/.ndb, slice frames
* :mod:`~chromodyn.analysis.shape`         - Rg, end-to-end, MSD, chirality, S(q)
* :mod:`~chromodyn.analysis.spectral`      - orientation-order spectrum
* :mod:`~chromodyn.analysis.radial`        - radial r/R organisation
* :mod:`~chromodyn.analysis.contacts`      - in-silico Hi-C, insulation, survival
* :mod:`~chromodyn.analysis.topology`      - knots / entanglements
* :mod:`~chromodyn.analysis.landscape`     - Q, PMFs, clustering, MSM
* :mod:`~chromodyn.analysis.breakpoint_sv` - SV / breakpoint order parameters
* :mod:`~chromodyn.analysis.regions`       - per-ROI compaction / compartment

:class:`TrajectoryStudio` simply welds them together into one object::

    from chromodyn.analysis import TrajectoryStudio

    studio = TrajectoryStudio().load_store("traj_chr10_0.store")
    frames = studio.read_frames("traj_chr10_0.store", frames=(1, None, 1))
    hic = studio.simulated_hic(frames)
"""

from __future__ import annotations

from .breakpoint_sv import SVMixin
from .contacts import ContactMixin
from .landscape import LandscapeMixin
from .loader import LoaderMixin
from .radial import RadialMixin
from .regions import RegionMixin
from .shape import ShapeMixin
from .spectral import SpectralMixin
from .topology import TopologyMixin


class TrajectoryStudio(LoaderMixin, ShapeMixin, SpectralMixin, RadialMixin,
                       ContactMixin, TopologyMixin, LandscapeMixin, SVMixin,
                       RegionMixin):
    """One-stop trajectory analysis object (composed from themed mixins)."""

    def __init__(self):
        # Canonical mapping between annotation labels and numeric codes.
        self.Type_conversion = {"A1": 0, "A2": 1, "B1": 2, "B2": 3, "B3": 4, "NA": 5}
        self.Type_conversionInv = {v: k for k, v in self.Type_conversion.items()}


__all__ = ["TrajectoryStudio"]
