#!/usr/bin/env python
"""Hi-C parameter refinement run.

Two phases:

  1.  Collapse the chromosome from a random seed inside a flat-bottom
      well, then swap the well for a Lennard-Jones confining shell.
  2.  Run production dynamics, folding each frame's contact probabilities into
      the Adam refiner so the affinity table can be updated afterwards.

All console chatter from the integrator is redirected to per-phase log files so
the terminal stays quiet.
"""

import sys

import h5py
import numpy as np

from chromodyn import AdamConfig, AdamRefiner, ChromatinEngine, EngineConfig

# --------------------------------------------------------------------------- #
#  Run definition
# --------------------------------------------------------------------------- #
ITERATION = 2
SEQUENCE = "seq_chr10_hap1"
LAMBDA_TABLE = "lambda_1"
HIC_MATRIX = "hap1_chr10_matrix_normalized.txt"
WORKDIR = "./"

COLLAPSE = dict(block=5 * 10 ** 2, n_blocks=10 ** 3)
PRODUCTION = dict(block=1000, n_blocks=50000)


def build_engine():
    eng = ChromatinEngine(EngineConfig(temperature=1.0, timestep=0.01))
    eng.configure_platform("CUDA")
    eng.set_output_dir(WORKDIR)

    seed = eng.seed_helix(SEQUENCE)
    eng.load_structure(seed, center=True)

    eng.add_backbone(stiffness=30.0)
    eng.add_bending(stiffness=2.0)
    eng.add_softcore(energy_cap=4.0)
    eng.add_type_affinity(LAMBDA_TABLE, mu=3.22, rc=1.78)
    eng.add_flat_bottom(stiffness=5 * 10 ** -3, radius=8.0)
    return eng


def collapse_phase(eng):
    with open("./output_1.txt", "w") as log:
        keep = sys.stdout
        for _ in range(COLLAPSE["n_blocks"]):
            sys.stdout = log
            eng.advance(COLLAPSE["block"])
            log.flush()
        sys.stdout = keep
    eng.snapshot(mode="pdb")


def production_phase(eng, refiner):
    with open("output_2.txt", "w") as log:
        keep = sys.stdout
        for _ in range(PRODUCTION["n_blocks"]):
            sys.stdout = log
            eng.advance(PRODUCTION["block"], increment=True)
            refiner.accumulate(eng.positions)
            log.flush()
        sys.stdout = keep


def main():
    eng = build_engine()
    collapse_phase(eng)

    # Replace the collapsing well with the production-time confining shell.
    eng.drop_flat_bottom()
    eng.add_lj_shell()

    refiner = AdamRefiner(AdamConfig(
        mu=3.22, rc=1.78, learning_rate=0.01, iteration=ITERATION))
    refiner.load_hic(HIC_MATRIX)

    production_phase(eng, refiner)

    with h5py.File(eng.output_dir + "/Pi" + ".h5", "w") as hf:
        hf.create_dataset("Pi", data=refiner.contact_sum)
    np.savetxt(eng.output_dir + "/Nframes", [refiner.n_frames])


if __name__ == "__main__":
    main()
