#!/usr/bin/env python
"""Single-chromosome trajectory run.

Seeds one chromsome (e.g. chr2) from a random walk, applies the full force field (backbone,
bending, soft-core, type affinity, explicit loops and a custom ideal-chromosome
profile), collapses it inside a flat-bottom well, then streams a long
production trajectory under a LJ shell.
"""

import sys

from chromodyn import ChromatinEngine, EngineConfig

# --------------------------------------------------------------------------- #
#  Run definition
# --------------------------------------------------------------------------- #
SEQUENCE = "seq_chr10_colon_ind1.txt"
LAMBDA_TABLE = "lambda_coeff"
LOOP_FILE = "Colon_loop.txt"
IDEAL_PROFILE = "lambdaGSC"
WORKDIR = "./"

COLLAPSE = dict(block=100, n_blocks=5000)
PRODUCTION = dict(block=1000, n_blocks=200000)


def build_engine():
    eng = ChromatinEngine(EngineConfig(temperature=1.0, timestep=0.01))
    eng.configure_platform("CUDA") ########## To run over the GPU inside OpenMM ##########
    eng.set_output_dir(WORKDIR)

    seed = eng.seed_helix(SEQUENCE)
    eng.load_structure(seed, center=True)

    eng.add_backbone(stiffness=30.0)
    eng.add_bending(stiffness=2.0)
    eng.add_softcore(energy_cap=4.0)
    eng.add_type_affinity(LAMBDA_TABLE, mu=3.22, rc=1.78)
    eng.add_loops(LOOP_FILE, mu=3.22, rc=1.78, strength=-1.60)
    eng.add_custom_ideal(IDEAL_PROFILE, d_start=3, d_end=200, mu=3.22, rc=1.78)
    eng.add_flat_bottom(stiffness=5 * 10 ** -3, radius=8.0). ####### The radius is flexible between 8 and 15 depends on arbitrary chromsome collapsing.  ########

    with open("force_dict_output.txt", "w") as f:
        f.write(str(eng.forces))
    return eng


def collapse_phase(eng):
    rg_trace = []
    with open("./output_1.txt", "w") as log:
        keep = sys.stdout
        for _ in range(COLLAPSE["n_blocks"]):
            sys.stdout = log
            eng.advance(COLLAPSE["block"])
            rg_trace.append(eng.radius_of_gyration())
            log.flush()
            eng.report_periodically()
        sys.stdout = keep
    eng.snapshot(mode="pdb")
    return rg_trace


def production_phase(eng):
    eng.open_trajectory(filename="traj_chr10")
    with open("output_3.txt", "w") as log:
        keep = sys.stdout
        for _ in range(PRODUCTION["n_blocks"]):
            sys.stdout = log
            eng.advance(PRODUCTION["block"], increment=True)
            log.flush()
            eng.snapshot()
        sys.stdout = keep
    eng.trajectory.close()


def main():
    eng = build_engine()
    collapse_phase(eng)

    eng.drop_flat_bottom()
    eng.add_lj_shell()

    production_phase(eng)


if __name__ == "__main__":
    main()
