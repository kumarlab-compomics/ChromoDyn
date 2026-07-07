"""Optional third-party backends used by a handful of analyses.

The original code pulled these in through a blanket ``from Module import *``.
Here we import them lazily and degrade gracefully: if a backend is missing the
dependent analysis raises a clear error instead of failing at import time, so
the rest of the toolkit keeps working.
"""

from __future__ import annotations

# Knot-theory backend for the topology analyses (Alexander polynomial, etc.).
try:  # pragma: no cover - depends on user environment
    from Module import Knot  # type: ignore
except Exception:  # noqa: BLE001
    Knot = None

# Helper that converts a legacy .ndb file into the .store (HDF5) container.
try:  # pragma: no cover
    from Module import Chrom_utils  # type: ignore
except Exception:  # noqa: BLE001
    Chrom_utils = None


def require(obj, name: str):
    """Return *obj* or raise a helpful error naming the missing backend."""
    if obj is None:
        raise RuntimeError(
            "Optional backend '{0}' is not available in this environment. "
            "Install/provide it to use this analysis.".format(name))
    return obj
