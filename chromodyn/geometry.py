"""Initial-configuration builders and chromatin sequence parsing.

This module is deliberately free of any OpenMM dependency.  It only knows how
to turn a sequence-of-types file into bead coordinates plus a chain map.  The
engine takes those raw arrays and feeds them to the force layer.

A "chain map" entry is a triple ``(first_bead, last_bead, is_ring)``.
"""

from __future__ import annotations

import random
from typing import List, Sequence, Tuple

import numpy as np

# Numeric codes used when a sequence is exported back out to disk.
_TYPE_CODES = {"A1": 0, "A2": 1, "B1": 2, "B2": 3, "B3": 4, "B4": 5, "NA": 6}


def read_sequence(path: str) -> Tuple[List[str], List[str]]:
    """Parse a two-column ``index  type`` annotation file.

    Returns the per-bead annotation list and the list of distinct labels in the
    order they were first encountered.
    """
    distinct: List[str] = []
    per_bead: List[str] = []
    with open(path, "r") as handle:
        rows = handle.read().splitlines()
    for row in rows:
        cols = row.split()
        label = cols[1]
        if label not in distinct:
            distinct.append(label)
        per_bead.append(label)
    return per_bead, distinct


def random_sequence(n_beads: int) -> List[int]:
    """A random run of chromatin annotation codes, one per bead."""
    return random.choices(population=[0, 1, 2, 3, 4, 5], k=n_beads)


def _single_chain(n_beads: int, is_ring: bool) -> List[Tuple[int, int, int]]:
    return [(0, n_beads - 1, 1 if is_ring else 0)]


def helix(per_bead: Sequence[str], is_ring: bool = False):
    """Rose-curve / spring-spiral starting geometry.

    Reproduces the parametric curve used to seed a fresh chromosome before
    relaxation.  Returns ``(coords, chains)``.
    """
    n = len(per_bead)
    xs, ys, zs = [], [], []

    for i in range(n):
        if is_ring:
            a = 2.0 * ((n - 1) / n) * np.pi * (i - 1) / (n - 1)
            a_ref = 2.0 * ((n - 1) / n) * np.pi * (2 - 1) / (n - 1)
        else:
            a = 1.7 * np.pi * (i - 1) / (n - 1)
            a_ref = 1.7 * np.pi * (2 - 1) / (n - 1)

        scale = 1.0 / np.sqrt(
            (4 - 3.0 * np.cos(a_ref) - np.cos(10 * a_ref) * np.cos(a_ref)) ** 2
            + (0 - 3.0 * np.sin(a_ref) - np.cos(10 * a_ref) * np.sin(a_ref)) ** 2
            + (np.sin(10 * a_ref)) ** 2
        )

        xs.append(1.5 * np.pi * scale + 3 * scale * np.cos(a)
                  + scale * np.cos(10 * a) * np.cos(a))
        ys.append(1.5 * np.pi * scale + 3.0 * scale * np.sin(a)
                  + scale * np.cos(10 * a) * np.sin(a))
        zs.append(1.5 * np.pi * scale + scale * np.sin(10 * a))

    coords = np.vstack([xs, ys, zs]).T
    return coords, _single_chain(n, is_ring)


def straight_line(per_bead: Sequence[str], spacing: float = 0.6):
    """A trivial collinear starting layout.  Returns ``(coords, chains)``."""
    n = len(per_bead)
    offset = 0.15 * 1.0 * n
    axis = [offset + (i - 1) * spacing for i in range(n)]
    coords = np.vstack([axis, axis, axis]).T
    return coords, _single_chain(n, False)


def random_walk(per_bead: Sequence[str]):
    """Self-avoiding-ish freely jointed walk seed.  Returns ``(coords, chains)``."""
    n = len(per_bead)
    seg = 1
    step = 1

    theta = np.repeat(np.random.uniform(0.0, 1.0, n // seg + 1), seg)
    theta = 2.0 * np.pi * theta[:n]
    u = np.repeat(np.random.uniform(0.0, 1.0, n // seg + 1), seg)
    u = 2.0 * u[:n] - 1.0

    dx = step * np.sqrt(1.0 - u * u) * np.cos(theta)
    dy = step * np.sqrt(1.0 - u * u) * np.sin(theta)
    dz = step * u
    xs, ys, zs = np.cumsum(dx), np.cumsum(dy), np.cumsum(dz)

    coords = np.vstack([xs, ys, zs]).T
    return coords, _single_chain(n, False)


def recenter(coords: np.ndarray, mode: str = "mean") -> np.ndarray:
    """Shift coordinates either to their centroid or to the positive octant."""
    coords = np.asarray(coords, dtype=float)
    if mode == "mean":
        return coords - np.mean(coords, axis=0)
    if mode == "zero":
        return coords - np.min(coords, axis=0)
    return coords


def jitter(coords: np.ndarray, amplitude: float = 1e-5) -> np.ndarray:
    """Add a tiny uniform perturbation so no two beads ever coincide."""
    coords = np.asarray(coords, dtype=float)
    return coords + (np.random.random(coords.shape) * 2 - 1) * amplitude
