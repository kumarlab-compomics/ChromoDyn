"""The integration engine.

:class:`ChromatinEngine` is the orchestrator.  It owns the OpenMM ``System``,
``Integrator`` and ``Context``; it delegates geometry generation to
:mod:`chromodyn.geometry`, potential construction to :mod:`chromodyn.energy`
and all disk traffic to :mod:`chromodyn.io_formats`.  Nothing about the
physics lives here directly — this layer is pure bookkeeping and time stepping.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    try:
        from openmm.app import *           # noqa: F401,F403  (>= 7.7)
        import openmm as _mm
        import openmm.unit as _u
    except Exception:
        print("Could not import 'openmm'; falling back to 'simtk.openmm'.")
        from simtk.openmm.app import *      # noqa: F401,F403
        import simtk.openmm as _mm
        import simtk.unit as _u
except Exception:
    print("OpenMM is unavailable. Check your environment.")
    _mm = None
    _u = None

from . import energy, geometry, io_formats
from .config import ANNOTATION_AFFINITY, EngineConfig, PlatformConfig

_BANNER = [
    "*" * 85,
    "A framework for performing chromatin dynamics simulations.",
    "It generates an ensemble of 3D chromosomal structures",
    "consistent with experimental Hi-C contact maps.",
    "UHN-CCG: Computational Cancer Genomics group",
    "*" * 85,
]


class ChromatinEngine:
    """High-level driver for a single chromosome (or set of chains)."""

    # ------------------------------------------------------------------ #
    #  Construction
    # ------------------------------------------------------------------ #
    def __init__(self, config: Optional[EngineConfig] = None, **overrides):
        # Accept either a config object or loose keyword overrides so the old
        # call style still feels natural.
        self.cfg = config or EngineConfig()
        for key, value in overrides.items():
            if hasattr(self.cfg, key):
                setattr(self.cfg, key, value)

        self.mm = _mm
        self.units = _u

        self.name = self.cfg.name
        self.output_dir = "."
        self.metadata: Dict[str, object] = {}

        self._loaded = False
        self._committed = False
        self.forces: Dict[str, object] = {}
        self._excluded_pairs: List = []
        self.trajectory = io_formats.CndbTrajectory()

        self.sigma = 1.0
        self.epsilon = 1.0
        self.length_unit = _u.meter * 1e-9 if _u is not None else None
        self.affinity_table = ANNOTATION_AFFINITY

        self.step = 0
        self._announce()

    def _announce(self) -> None:
        print("")
        for line in _BANNER:
            print("{:^96s}".format(line))
        sys.stdout.flush()

    # ------------------------------------------------------------------ #
    #  Platform / system setup
    # ------------------------------------------------------------------ #
    def configure_platform(self, backend="CUDA", platform_cfg: Optional[PlatformConfig] = None,
                           periodic=False, box=None, integrator="langevin",
                           error_tolerance=None, precision="mixed", device_index="0"):
        pc = platform_cfg or PlatformConfig(
            backend=backend, integrator=integrator, precision=precision,
            device_index=device_index, periodic=periodic, box=box,
            error_tolerance=error_tolerance)

        self.platform_cfg = pc
        self.step = 0
        self.periodic = pc.periodic
        if pc.periodic:
            self.metadata["PBC"] = True

        precision = pc.precision.lower()
        if precision not in ("mixed", "single", "double"):
            raise ValueError("precision must be mixed, single or double")

        boltzmann = self.units.BOLTZMANN_CONSTANT_kB * self.units.AVOGADRO_CONSTANT_NA
        self.kB = boltzmann
        self.kT = boltzmann * self.cfg.reduced_temperature()
        self.particle_mass = 10.0 * self.units.amu * self.cfg.mass_scale

        self.system = self.mm.System()

        if pc.periodic:
            box = self._resolve_box(pc.box)
            self.metadata["PBCbox"] = pc.box
            self.system.setDefaultPeriodicBoxVectors(
                [box[0], 0.0, 0.0], [0.0, box[1], 0.0], [0.0, 0.0, box[2]])
            self.box_size = box

        self.platform_props = {}
        if str(pc.gpu).lower() != "default":
            self.platform_props["DeviceIndex"] = pc.device_index
            self.platform_props["Precision"] = precision

        backend_map = {"opencl": "OpenCL", "cuda": "CUDA", "cpu": "CPU"}
        key = pc.backend.lower()
        if key not in backend_map:
            raise SystemExit("\n!!!! Unknown platform !!!!\n")
        self.platform = self.mm.Platform.getPlatformByName(backend_map[key])

        self.integrator_kind = pc.integrator
        self.integrator = self._build_integrator(pc)
        return self

    def _resolve_box(self, box):
        if box is None:
            data = self.get_positions()
            span = 1.1 * (2 + (np.max(data, axis=0) - np.min(data, axis=0)))
            print("density is ", self.n_beads / (span[0] * span[1] * span[2]))
            return span
        return np.array(box)

    def _build_integrator(self, pc: PlatformConfig):
        T = self.cfg.reduced_temperature()
        gamma = self.cfg.collision_rate
        dt = self.cfg.timestep
        kind = pc.integrator
        if not isinstance(kind, str):
            self.integrator_kind = "UserDefined"
            return kind

        kind = kind.lower()
        if kind == "langevin":
            return self.mm.LangevinIntegrator(T, gamma, dt)
        if kind == "variablelangevin":
            return self.mm.VariableLangevinIntegrator(T, gamma, pc.error_tolerance)
        if kind == "verlet":
            return self.mm.VariableVerletIntegrator(T)
        if kind == "variableverlet":
            return self.mm.VariableVerletIntegrator(pc.error_tolerance)
        if kind == "brownian":
            return self.mm.BrownianIntegrator(T, gamma, dt)
        raise ValueError("unknown integrator '{0}'".format(pc.integrator))

    # ------------------------------------------------------------------ #
    #  Output directory
    # ------------------------------------------------------------------ #
    def set_output_dir(self, folder: str):
        if not os.path.exists(folder):
            os.mkdir(folder)
        self.output_dir = folder
        return self

    # ------------------------------------------------------------------ #
    #  Geometry seeding
    # ------------------------------------------------------------------ #
    def _ingest_sequence(self, sequence_file: str):
        self.per_bead_types, self.distinct_types = geometry.read_sequence(sequence_file)

    def seed_helix(self, sequence, is_ring=False):
        self._ingest_sequence(sequence)
        coords, chains = geometry.helix(self.per_bead_types, is_ring)
        self.set_chains(chains)
        return coords

    def seed_line(self, sequence):
        self._ingest_sequence(sequence)
        coords, chains = geometry.straight_line(self.per_bead_types)
        self.set_chains(chains)
        return coords

    def seed_random_walk(self, sequence):
        self._ingest_sequence(sequence)
        coords, chains = geometry.random_walk(self.per_bead_types)
        self.set_chains(chains)
        return coords

    def seed_from_file(self, mode="auto", coord_files=None, sequence=None, is_ring=False):
        if isinstance(coord_files, str):
            coord_files = [coord_files]
        if isinstance(sequence, str):
            sequence = [sequence]

        if mode == "auto":
            if coord_files is None:
                mode = "helix"
            else:
                ext = os.path.splitext(coord_files[0])[1]
                mode = {".pdb": "pdb", ".ndb": "ndb"}.get(ext)
                if mode is None:
                    raise ValueError("unrecognised coordinate file extension")

        if mode in ("helix", "line", "random"):
            seq = sequence[0] if sequence else None
            return {"helix": self.seed_helix, "line": self.seed_line,
                    "random": self.seed_random_walk}[mode](seq)



        if mode == "pdb":
            coords, chains, labels, distinct = io_formats.read_pdb(coord_files, sequence)
            self.per_bead_types, self.distinct_types = labels, distinct
            self.set_chains(chains)
            return coords

        raise ValueError("mode '{0}' not supported".format(mode))

    # ------------------------------------------------------------------ #
    #  Coordinate / chain handling
    # ------------------------------------------------------------------ #
    def set_chains(self, chains=None):
        if chains is None:
            chains = [(0, None, 0)]
        self.chains = [(s, e, r) for (s, e, r) in chains]

    def load_structure(self, coords, center=True, masses=None):
        data = np.asarray(coords, float)
        if len(data) == 3:
            data = np.transpose(data)
        if len(data[0]) != 3:
            raise SystemExit("Wrong file format")
        if np.isnan(data).any():
            raise SystemExit("\n!!!! The coordinates contain NaNs !!!!\n")

        if center is True:
            data = geometry.recenter(data, "mean")
        elif center == "zero":
            data = geometry.recenter(data, "zero")

        self.set_positions(data)
        self.masses = [1.0] * self.n_beads if masses is None else masses
        if not hasattr(self, "chains"):
            self.set_chains()
        return self

    def set_positions(self, coords, jitter=1e-5):
        data = np.asarray(coords, dtype="float")
        if jitter:
            data = geometry.jitter(data, jitter)
        self._positions = self.units.Quantity(data, self.length_unit)
        self.n_beads = len(self._positions)
        if hasattr(self, "context"):
            self.push_positions()

    def get_positions(self):
        return np.asarray(self._positions / self.length_unit, dtype=np.float32)

    @property
    def positions(self):
        return self.get_positions()

    def get_velocities(self):
        state = self.context.getState(getVelocities=True)
        vel = state.getVelocities()
        return np.asarray(vel / (self.length_unit / self.units.picosecond), dtype=np.float32)

    def perturb_positions(self):
        data = self.get_positions()
        data = data + np.random.randn(*data.shape) * 1e-4
        self.set_positions(data)

    # ------------------------------------------------------------------ #
    #  Force registration  (thin wrappers over chromodyn.energy)
    # ------------------------------------------------------------------ #
    def add_flat_bottom(self, stiffness=5e-3, radius=10.0):
        self.forces["FlatBottomHarmonic"] = energy.flat_bottom_well(
            self.mm, self.n_beads, stiffness, radius)

    def add_lj_shell(self, radius="density", density=0.1):
        force, r = energy.lj_shell(self.mm, self.n_beads, radius, density)
        self.shell_radius = r
        self.forces["SphericalConfinementLJ"] = force
        return r

    def add_backbone(self, stiffness=30.0):
        force, pairs = energy.fene_backbone(self.mm, self.chains, self.n_beads, stiffness)
        self.forces["FENEBond"] = force
        self._excluded_pairs.extend(pairs)
        self.metadata["FENEBond"] = repr({"kfb": stiffness})

    def add_harmonic_backbone(self, stiffness=30.0, rest_length=1.0):
        force, pairs = energy.harmonic_backbone(
            self.mm, self.chains, self.n_beads, stiffness, rest_length)
        self.forces["HarmonicBond"] = force
        self._excluded_pairs.extend(pairs)
        self.metadata["HarmonicBond"] = repr({"kfb": stiffness})

    def add_bending(self, stiffness=2.0):
        self.forces["AngleForce"] = energy.bending_stiffness(
            self.mm, self.chains, self.n_beads, stiffness)
        self.metadata["AngleForce"] = repr({"stiffness": stiffness})

    def add_softcore(self, energy_cap=4.0, cutoff=3.0):
        self.forces["RepulsiveSoftCore"] = energy.softcore_repulsion(
            self.mm, self.n_beads, self.sigma, self.epsilon, energy_cap, cutoff)

    def add_type_affinity(self, table, mu=3.22, rc=1.78, name="CustomTypes", cutoff=3.0):
        if not hasattr(self, "per_bead_types"):
            raise ValueError("chromatin sequence is not defined")
        codes = self._encode_types()
        self.forces[name] = energy.type_to_type(
            self.mm, self.n_beads, codes, self.distinct_types, table, mu, rc, cutoff)
        self.metadata["CrossLink"] = repr({"mu": mu})

    def add_builtin_type_affinity(self, mu=3.22, rc=1.78):
        here = os.path.dirname(os.path.realpath(__file__))
        table = os.path.join(here, "share", "MiChroM.ff")
        self.add_type_affinity(table, mu=mu, rc=rc, name="TypetoType")
        self.metadata["TypetoType"] = repr({"mu": mu})

    def add_loops(self, anchors, mu=3.22, rc=1.78, strength=-1.612990):
        if isinstance(anchors, str):
            anchors = [anchors]
        self.loop_anchors = io_formats.read_loop_anchors(anchors, self.chains)
        self.forces["Loops"] = energy.looping(self.mm, self.loop_anchors, mu, rc, strength)

    def add_custom_ideal(self, profile, d_start=3, d_end=200, mu=3.22, rc=1.78, cutoff=3.0):
        self.forces["CustomIC"] = energy.custom_ideal(
            self.mm, self.n_beads, profile, d_start, d_end, mu, rc, cutoff)

    def add_ideal_chromosome(self, g1=-0.030, g2=-0.351, g3=-3.727,
                             d_start=3, d_end=500, mu=3.22, rc=1.78, cutoff=3.0):
        self.forces["IdealChromosome"] = energy.ideal_chromosome(
            self.mm, self.n_beads, g1, g2, g3, d_start, d_end, mu, rc, cutoff)

    def _encode_types(self):
        lookup = {label: i for i, label in enumerate(self.distinct_types)}
        return [lookup[label] for label in self.per_bead_types]

    # ------------------------------------------------------------------ #
    #  Force removal
    # ------------------------------------------------------------------ #
    def _force_index(self, name):
        target = self.forces[name]
        hits = [i for i, f in enumerate(self.system.getForces()) if f.this == target.this]
        if len(hits) != 1:
            raise Exception("could not uniquely locate force '{0}'".format(name))
        return hits[0]

    def drop_force(self, name):
        if name not in self.forces:
            raise ValueError("system has no force named '{0}'".format(name))
        self.system.removeForce(self._force_index(name))
        del self.forces[name]
        self.context.reinitialize(preserveState=True)
        print("Removed {0} from the system!".format(name))

    def drop_flat_bottom(self):
        self.drop_force("FlatBottomHarmonic")

    # ------------------------------------------------------------------ #
    #  Committing forces to a context
    # ------------------------------------------------------------------ #
    def _load_particles(self):
        if not hasattr(self, "system") or self._loaded:
            return
        for m in self.masses:
            self.system.addParticle(self.particle_mass * m)
        if self.cfg.verbose:
            print("%d particles loaded" % self.n_beads)
        self._loaded = True

    def _commit_forces(self):
        if self._committed:
            return
        self._load_particles()

        exclusions = self._excluded_pairs
        print("Number of exceptions:", len(exclusions))
        if exclusions:
            arr = np.sort(np.array(exclusions), axis=1)
            exclusions = list({tuple(p) for p in arr})

        for name in list(self.forces.keys()):
            force = self.forces[name]
            if hasattr(force, "addException"):
                print("Add exceptions for {0} force".format(name))
                for a, b in exclusions:
                    force.addException(int(a), int(b), 0, 0, 0, True)
            elif hasattr(force, "addExclusion"):
                print("Add exclusions for {0} force".format(name))
                for a, b in exclusions:
                    force.addExclusion(int(a), int(b))

            if hasattr(force, "CutoffNonPeriodic") and hasattr(force, "CutoffPeriodic"):
                if self.periodic:
                    force.setNonbondedMethod(force.CutoffPeriodic)
                    print("Using periodic boundary conditions!!!!")
                else:
                    force.setNonbondedMethod(force.CutoffNonPeriodic)
            print("adding force ", name, self.system.addForce(force))

        group = 0
        for name in self.forces:
            if "IdealChromosomeChain" in name:
                self.forces[name].setForceGroup(31)
            else:
                self.forces[name].setForceGroup(group)
                group += 1

        self.context = self.mm.Context(
            self.system, self.integrator, self.platform, self.platform_props)
        self.push_positions()
        self.reseed_velocities()
        self._committed = True

        with open(str(Path(self.output_dir)) + "/platform_info.dat", "w") as f:
            print("Name: ", self.platform.getName(), file=f)
            print("Speed: ", self.platform.getSpeed(), file=f)
            print("Property names: ", self.platform.getPropertyNames(), file=f)
            for name in self.platform.getPropertyNames():
                print(name, " value: ",
                      self.platform.getPropertyValue(self.context, name), file=f)

    # ------------------------------------------------------------------ #
    #  Context priming
    # ------------------------------------------------------------------ #
    def push_positions(self):
        if not hasattr(self, "context"):
            raise ValueError("no context; commit forces before setting positions")
        print("Positions... ")
        self.context.setPositions(self._positions)
        print(" loaded!")
        state = self.context.getState(getPositions=True, getEnergy=True)
        eP = state.getPotentialEnergy() / self.n_beads / self.units.kilojoule_per_mole
        print("potential energy is %lf" % eP)

    def reseed_velocities(self, scale=1.0):
        if not hasattr(self, "context"):
            raise ValueError("no context; commit forces before setting velocities")
        sigma = self.units.sqrt(
            self.epsilon * self.units.kilojoule_per_mole / self.system.getParticleMass(1))
        velocity = self.units.Quantity(
            scale * np.random.normal(size=(self.n_beads, 3)), self.units.meter)
        self.context.setVelocities(velocity * (sigma / self.units.meter))

    # ------------------------------------------------------------------ #
    #  Time integration
    # ------------------------------------------------------------------ #
    def advance(self, steps, increment=True, sub_blocks=None):
        if not self._committed:
            if self.cfg.verbose:
                print("committing forces")
                sys.stdout.flush()
            self._commit_forces()
        if increment:
            self.step += 1
        if steps is None:
            steps = self.steps_per_block

        eK = eP = float("nan")
        for _ in range(6):
            sys.stdout.flush()
            if sub_blocks is None:
                sub_blocks = steps // 5 + 1
            a = time.time()
            for _ in range(steps // sub_blocks):
                if self.cfg.verbose:
                    print("performing integration")
                self.integrator.step(sub_blocks)
                sys.stdout.flush()
            if (steps % sub_blocks) > 0:
                self.integrator.step(steps % sub_blocks)

            self.state = self.context.getState(getPositions=True, getEnergy=True)
            b = time.time()
            coords = self.state.getPositions(asNumpy=True)
            new = coords / self.length_unit

            eK = self.state.getKineticEnergy() / self.n_beads / self.units.kilojoule_per_mole
            eP = self.state.getPotentialEnergy() / self.n_beads / self.units.kilojoule_per_mole

            if self.cfg.reinit_velocities and eK > 5.0:
                print("(i)", end=" ")
                self.reseed_velocities()

            blew_up = (np.isnan(new).any() or eK > self.cfg.blowup_threshold
                       or np.isnan(eK) or np.isnan(eP))
            if blew_up:
                self.context.setPositions(self._positions)
                self.reseed_velocities()
                print("eK={0}, eP={1}, retrying at step {2}".format(eK, eP, self.step))
            else:
                self._positions = coords
                ps = self.state.getTime() / (self.units.second * 1e-12)
                print("%2.1lfps" % ps, end=" ")
                print("%.2lf %.2lf" % (eK, eP), "%.3lf" % self.radius_of_gyration(), end=" ")
                if self.integrator_kind.lower() in ("variablelangevin", "variableverlet"):
                    dt = self.integrator.getStepSize()
                    mass = self.system.getParticleMass(1)
                    dx = self.units.sqrt(2.0 * eK * self.kT / mass) * dt
                    print("dx=%.2lfpm" % (dx / self.length_unit * 1000.0), end=" ")
                print("")
                break

        return {"Ep": eP, "Ek": eK}

    # ------------------------------------------------------------------ #
    #  Observables
    # ------------------------------------------------------------------ #
    def radius_of_gyration(self):
        data = self._scaled_positions()
        data = data - np.mean(data, axis=0)[None, :]
        return np.sqrt(np.sum(np.var(np.array(data), 0)))

    def _scaled_positions(self):
        if not getattr(self, "periodic", False):
            return self.get_positions()
        data = self.get_positions()
        box = np.array(self.box_size)
        wrapped = data - np.floor(data / box[None, :]) * box[None, :]
        assert wrapped.min() >= 0
        return wrapped

    # ------------------------------------------------------------------ #
    #  Reporting
    # ------------------------------------------------------------------ #
    def report_state(self):
        state = self.context.getState(getPositions=True, getVelocities=True, getEnergy=True)
        eP = state.getPotentialEnergy()
        pos = np.array(state.getPositions() / (self.units.meter * 1e-9))

        bonds = np.sqrt(np.sum(np.diff(pos, axis=0) ** 2, axis=1))
        breaks = [c[1] for c in self.chains]
        bonds = np.delete(bonds, breaks[:-1])
        sbonds = np.sort(bonds)

        vel = state.getVelocities()
        mass = self.system.getParticleMass(1)
        vkT = np.array(
            vel / self.units.sqrt(self.epsilon * self.units.kilojoule_per_mole / mass),
            dtype=float)
        ek_per = 0.5 * np.sum(vkT ** 2, axis=1)

        centred = pos - np.mean(pos, axis=0)[None, :]
        dists = np.sqrt(np.sum(centred ** 2, axis=1))
        p95 = np.percentile(dists, 95)
        den = (0.95 * self.n_beads) / ((4.0 * np.pi * p95 ** 3) / 3)
        p5 = np.percentile(dists, 5)
        den5 = (0.05 * self.n_beads) / ((4.0 * np.pi * p5 ** 3) / 3)
        mmm = lambda v: (v.min(), np.median(v), v.mean(), v.max())

        print("\nStatistics for %s: %d particles, %d chains\n"
              % (self.name, self.n_beads, len(self.chains)))
        print("Statistics for particle position")
        print("     mean position is: ", np.mean(pos, axis=0),
              "  Rg = ", self.radius_of_gyration())
        print("     median bond size is ", np.median(bonds))
        print("     three shortest/longest (<10) bonds are ",
              sbonds[:3], "  ", sbonds[sbonds < 10][-3:])
        if (sbonds > 10).sum() > 0:
            print("longest 10 bonds are", sbonds[-10:])
        print("     95 percentile of distance to center is:   ", p95)
        print("     density of closest 95% monomers is:   ", den)
        print("     density of the core monomers is:   ", den5)
        print("     min/median/mean/max coordinates are: ")
        print("     x: %.2lf, %.2lf, %.2lf, %.2lf" % mmm(pos[:, 0]))
        print("     y: %.2lf, %.2lf, %.2lf, %.2lf" % mmm(pos[:, 1]))
        print("     z: %.2lf, %.2lf, %.2lf, %.2lf" % mmm(pos[:, 2]))
        print("\nStatistics for velocities:")
        print("     mean kinetic energy is: ", np.mean(ek_per), "should be:", 1.5)
        print("     fastest particles are (in kT): ", np.sort(ek_per)[-5:])
        print("\nStatistics for the system:")
        print("     Forces are: ", list(self.forces.keys()))
        print("     Number of exceptions:  ", len(self._excluded_pairs))
        print("\nPotential Energy Ep = ",
              eP / self.n_beads / self.units.kilojoule_per_mole)

    def report_forces(self):
        names, values = [], []
        for name in self.forces:
            names.append(name)
            grp = {self.forces[name].getForceGroup()}
            values.append(self.context.getState(getEnergy=True, groups=grp)
                          .getPotentialEnergy().value_in_unit(self.units.kilojoules_per_mole))
        total = self.context.getState(getEnergy=True).getPotentialEnergy()\
            .value_in_unit(self.units.kilojoules_per_mole)
        names += ["Potential Energy (total)", "Potential Energy (per loci)"]
        values += [total, total / self.n_beads]

        import pandas as pd
        frame = pd.DataFrame(values, names)
        frame.columns = ["Values"]
        print(frame)

    def report_periodically(self, every=10000):
        if self.step % every == 0:
            self.report_state()

    # ------------------------------------------------------------------ #
    #  Snapshots / trajectory
    # ------------------------------------------------------------------ #
    def open_trajectory(self, filename, mode="w"):
        self.trajectory.open(self.output_dir, filename, self.chains,
                             self.per_bead_types, mode)
        return self

    def snapshot(self, filename=None, mode="auto"):
        if not hasattr(self, "per_bead_types"):
            raise ValueError("chromatin sequence is not defined")
        data = self.get_positions()

        if mode == "auto":
            mode = "cndb" if self.trajectory else "ndb"

        if mode == "cndb":
            self.trajectory.append(self.step, self.chains, data)
            return

        if mode == "xyz":
            path = filename or "{0}_block{1}.xyz".format(self.name, self.step)
            io_formats.write_xyz(os.path.join(self.output_dir, path), data)
            return

        if mode == "pdb":
            io_formats.write_pdb(self.output_dir, self.name, self.step,
                                 self.chains, self.per_bead_types, data)
            return



        raise ValueError("unsupported snapshot mode '{0}'".format(mode))
