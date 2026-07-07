"""Potential / force builders.

Every public function here is a *factory*: hand it the OpenMM module, the bead
count (and whatever physical parameters it needs) and it returns a freshly
constructed force object.  Forces that imply 1-2 bonded exclusions also return
the list of excluded index pairs so the engine can register them centrally.

Keeping the algebra in one place makes it trivial to audit the energy
expressions independently of the integration machinery.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

_TWO_SIXTH = 2.0 ** (1.0 / 6.0)


# --------------------------------------------------------------------------- #
#  External (single-particle) restraints
# --------------------------------------------------------------------------- #
def flat_bottom_well(mm, n_beads: int, stiffness: float = 5e-3, radius: float = 10.0):
    """Soft spherical wall that only bites past ``radius`` — used to collapse."""
    expr = "step(r-r_res) * 0.5 * kr * (r-r_res)^2; r=sqrt(x*x+y*y+z*z)"
    force = mm.CustomExternalForce(expr)
    force.addGlobalParameter("r_res", radius)
    force.addGlobalParameter("kr", stiffness)
    for i in range(n_beads):
        force.addParticle(i, [])
    return force


def lj_shell(mm, n_beads: int, radius="density", density: float = 0.1):
    """Lennard-Jones confining shell.  Returns ``(force, effective_radius)``."""
    expr = ("(4 * GROSe * ((GROSs/r)^12 - (GROSs/r)^6) + GROSe) * step(GROScut - r);"
            "r= R - sqrt(x^2 + y^2 + z^2) ")
    force = mm.CustomExternalForce(expr)
    for i in range(n_beads):
        force.addParticle(i, [])

    if radius == "density":
        radius = (3 * n_beads / (4 * 3.141592 * density)) ** (1.0 / 3.0)

    force.addGlobalParameter("R", radius)
    force.addGlobalParameter("GROSe", 1.0)
    force.addGlobalParameter("GROSs", 1.0)
    force.addGlobalParameter("GROScut", _TWO_SIXTH)
    return force, radius


# --------------------------------------------------------------------------- #
#  Backbone connectivity
# --------------------------------------------------------------------------- #
def _iter_backbone(chains: Sequence[Tuple[int, int, int]]):
    """Yield consecutive bead pairs along every chain, closing rings."""
    for start, end, is_ring in chains:
        for j in range(start, end):
            yield j, j + 1
        if is_ring:
            yield start, end


def fene_backbone(mm, chains, n_beads: int, stiffness: float = 30.0):
    """FENE springs with an embedded WCA core along the polymer backbone.

    Returns ``(force, excluded_pairs)``.
    """
    expr = ("- 0.5 * kfb * r0 * r0 * log(1-(r/r0)*(r/r0))"
            " + (4 * e * ((s/r)^12 - (s/r)^6) + e) * step(cut - r)")
    force = mm.CustomBondForce(expr)
    force.addGlobalParameter("kfb", stiffness)
    force.addGlobalParameter("r0", 1.5)
    force.addGlobalParameter("e", 1.0)
    force.addGlobalParameter("s", 1.0)
    force.addGlobalParameter("cut", _TWO_SIXTH)

    excluded: List[Tuple[int, int]] = []
    for i, j in _iter_backbone(chains):
        if i >= n_beads or j >= n_beads:
            raise ValueError(
                "bond ({0},{1}) lies outside the {2}-bead chain".format(i, j, n_beads))
        force.addBond(int(i), int(j), [])
        excluded.append((int(i), int(j)))
    return force, excluded


def harmonic_backbone(mm, chains, n_beads: int, stiffness: float = 30.0,
                      rest_length: float = 1.0):
    """Plain harmonic springs along the backbone.  Returns ``(force, pairs)``."""
    expr = "0.5 * kfb * (r-r0)*(r-r0)"
    force = mm.CustomBondForce(expr)
    force.addGlobalParameter("kfb", stiffness)
    force.addGlobalParameter("r0", rest_length)

    excluded: List[Tuple[int, int]] = []
    for i, j in _iter_backbone(chains):
        if i >= n_beads or j >= n_beads:
            raise ValueError(
                "bond ({0},{1}) lies outside the {2}-bead chain".format(i, j, n_beads))
        force.addBond(int(i), int(j), [])
        excluded.append((int(i), int(j)))
    return force, excluded


def bending_stiffness(mm, chains, n_beads: int, stiffness=2.0):
    """Cosine angular potential along each chain."""
    try:
        stiffness[0]
    except TypeError:
        stiffness = np.zeros(n_beads, float) + stiffness

    force = mm.CustomAngleForce("ka *  (1 - cos(theta - 3.141592))")
    force.addPerAngleParameter("ka")
    for start, end, is_ring in chains:
        for j in range(start + 1, end):
            force.addAngle(j - 1, j, j + 1, [stiffness[j]])
        if is_ring:
            force.addAngle(end - 1, end, start, [stiffness[end]])
            force.addAngle(end, start, start + 1, [stiffness[start]])
    return force


# --------------------------------------------------------------------------- #
#  Non-bonded interactions
# --------------------------------------------------------------------------- #
def softcore_repulsion(mm, n_beads: int, sigma: float = 1.0, epsilon: float = 1.0,
                       energy_cap: float = 4.0, cutoff: float = 3.0):
    """Capped (soft-core) excluded-volume repulsion permitting chain crossing."""
    nb_cutoff = sigma * _TWO_SIXTH
    energy_cap = energy_cap * epsilon
    r0 = sigma * (((0.5 * energy_cap) / (4.0 * epsilon) - 0.25 + 0.5 ** 2.0) ** 0.5
                  + 0.5) ** (-1.0 / 6.0)

    expr = ("LJ * step(r - r_0) * step(CutOff - r)"
            " + step(r_0 - r)* 0.5 * Ecut * (1.0 + tanh( (2.0 * LJ/Ecut) - 1.0 ));"
            "LJ = 4.0 * Epsi * ((Sig/r)^12 - (Sig/r)^6) + Epsi")
    force = mm.CustomNonbondedForce(expr)
    force.addGlobalParameter("Epsi", epsilon)
    force.addGlobalParameter("Sig", sigma)
    force.addGlobalParameter("Ecut", energy_cap)
    force.addGlobalParameter("r_0", r0)
    force.addGlobalParameter("CutOff", nb_cutoff)
    force.setCutoffDistance(cutoff)
    for _ in range(n_beads):
        force.addParticle(())
    return force


def type_to_type(mm, n_beads: int, type_codes: Sequence[int], distinct_types,
                 table_path: str, mu: float = 3.22, rc: float = 1.78,
                 cutoff: float = 3.0):
    """Annotation-class dependent attraction read from a lambda matrix file."""
    expr = "mapType(t1,t2)*0.5*(1. + tanh(mu*(rc - r)))*step(r-lim)"
    force = mm.CustomNonbondedForce(expr)
    force.addGlobalParameter("mu", mu)
    force.addGlobalParameter("rc", rc)
    force.addGlobalParameter("lim", 1.0)
    force.setCutoffDistance(cutoff)

    table = pd.read_csv(table_path, sep=None, engine="python")
    header = list(table.columns.values)

    missing = [t for t in distinct_types if t not in set(header)]
    if missing:
        raise ValueError(
            "annotation classes {0} absent from lambda table {1}".format(missing, header))

    size = len(header)
    symmetric = np.triu(table.values) + np.triu(table.values, k=1).T
    lut = mm.Discrete2DFunction(size, size, list(np.ravel(symmetric)))
    force.addTabulatedFunction("mapType", lut)
    force.addPerParticleParameter("t")
    for i in range(n_beads):
        force.addParticle([float(type_codes[i])])
    return force


def looping(mm, loop_pairs: Sequence[Sequence[int]], mu: float = 3.22,
            rc: float = 1.78, strength: float = -1.612990):
    """Explicit attractive bonds between CTCF/cohesin anchored loop anchors."""
    force = mm.CustomBondForce("qsi*0.5*(1. + tanh(mu*(rc - r)))")
    force.addGlobalParameter("mu", mu)
    force.addGlobalParameter("rc", rc)
    force.addGlobalParameter("qsi", strength)
    for pair in loop_pairs:
        force.addBond(pair[0] - 1, pair[1] - 1)
    return force


def custom_ideal(mm, n_beads: int, profile_path: str, d_start: int = 3,
                 d_end: int = 200, mu: float = 3.22, rc: float = 1.78,
                 cutoff: float = 3.0):
    """Sequence-distance dependent term driven by a tabulated profile file."""
    expr = ("step(d-dinit)*IClist(d)*step(dend -d)*f*step(r-lim);"
            "f=0.5*(1. + tanh(mu*(rc - r)));"
            "d=abs(idx2-idx1)")
    force = mm.CustomNonbondedForce(expr)

    raw = np.loadtxt(profile_path)
    padded = np.append(np.zeros(d_start), raw)[:-d_start]
    force.addTabulatedFunction("IClist", mm.Discrete1DFunction(padded))

    force.addGlobalParameter("dinit", d_start)
    force.addGlobalParameter("dend", d_end)
    force.addGlobalParameter("mu", mu)
    force.addGlobalParameter("rc", rc)
    force.addGlobalParameter("lim", 1.0)
    force.setCutoffDistance(cutoff)
    force.addPerParticleParameter("idx")
    for i in range(n_beads):
        force.addParticle([i])
    return force


def ideal_chromosome(mm, n_beads: int, g1: float = -0.030, g2: float = -0.351,
                     g3: float = -3.727, d_start: int = 3, d_end: int = 500,
                     mu: float = 3.22, rc: float = 1.78, cutoff: float = 3.0):
    """Smooth analytic genomic-distance potential (the 'ideal' homopolymer)."""
    expr = ("step(d-dinit)*(gamma1/log(d) + gamma2/d + gamma3/d^2)*step(dend -d)*f;"
            "f=(1. + tanh(mu*(rc - r)));"
            "d=abs(idx1-idx2)")
    force = mm.CustomNonbondedForce(expr)
    force.addGlobalParameter("gamma1", g1)
    force.addGlobalParameter("gamma2", g2)
    force.addGlobalParameter("gamma3", g3)
    force.addGlobalParameter("dinit", d_start)
    force.addGlobalParameter("dend", d_end)
    force.addGlobalParameter("mu", mu)
    force.addGlobalParameter("rc", rc)
    force.setCutoffDistance(cutoff)
    force.addPerParticleParameter("idx")
    for i in range(n_beads):
        force.addParticle([i])
    return force
