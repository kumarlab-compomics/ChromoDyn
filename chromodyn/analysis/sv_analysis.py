#!/usr/bin/env python3
"""sv_suite — one-stop structural-variant (SV vs NO-SV) analysis suite.

This single file consolidates the whole SV analysis pipeline that used to live
across many little scripts.  Every stage is a function and every stage is also
exposed as a subcommand::

    python sv_suite.py <stage> [options]
    python sv_suite.py --list           # show all stages

Stages fall into four families:

  trajectory   read .store trajectories (via the chromodyn package) and derive
               conformational / kinetic observables
  matrix       post-process in-silico Hi-C matrices together with gene / cCRE
               annotations (regulatory rewiring, vulnerability, buffering, ...)
  aggregate    pool per-replicate tables into mean / std / sem summaries
  plot         render figures from the JSON / TSV produced above

The trajectory stages depend on `chromodyn.analysis.TrajectoryStudio`
(the renamed analysis toolkit); the rest only need numpy / pandas / matplotlib.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


# ===================================================================== #
#  Shared helpers (deduplicated from the original scripts)
# ===================================================================== #
def load_matrix(path, fill="zero"):
    """Load a dense square Hi-C matrix.

    ``fill`` controls non-finite handling: ``"zero"`` maps NaN/Inf to 0,
    ``"nan"`` maps Inf to NaN (keeps NaN), ``None`` leaves the array untouched.
    """
    if not os.path.exists(path):
        raise FileNotFoundError("Missing file: {0}".format(path))
    M = np.asarray(np.loadtxt(path), dtype=float)
    if fill == "zero":
        M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)
    elif fill == "nan":
        M[np.isinf(M)] = np.nan
    return M


def coord_to_bead(pos, region_start, resolution):
    """Genomic coordinate -> 0-based bead index."""
    return int((int(pos) - region_start) // resolution)


def interval_to_beads(start, end, region_start, resolution, n_beads):
    """Genomic interval -> list of overlapping bead ids, clamped to range."""
    b0 = max(0, coord_to_bead(start, region_start, resolution))
    b1 = min(n_beads - 1, coord_to_bead(end - 1, region_start, resolution))
    if b1 < 0 or b0 >= n_beads:
        return []
    return list(range(b0, b1 + 1))


def beads_from_table(start, end, bead_table):
    """Overlapping bead ids using an explicit bead_start/bead_end table."""
    hit = bead_table[(bead_table["bead_end"] >= start) & (bead_table["bead_start"] <= end)]
    return sorted(hit["bead_id"].astype(int).unique())


def bead_for_position(pos, bead_table):
    """First bead whose [bead_start, bead_end] span contains ``pos``."""
    hit = bead_table[(bead_table["bead_start"] <= pos) & (bead_table["bead_end"] >= pos)]
    return np.nan if len(hit) == 0 else int(hit.iloc[0]["bead_id"])


def block_mean(M, rows, cols):
    """Mean contact over a row-set x col-set block (bounds-safe, NaN-aware)."""
    rows = sorted({int(r) for r in rows if 0 <= int(r) < M.shape[0]})
    cols = sorted({int(c) for c in cols if 0 <= int(c) < M.shape[1]})
    if not rows or not cols:
        return np.nan
    return float(np.nanmean(M[np.ix_(rows, cols)]))


def block_sum(M, rows, cols):
    """Sum of contacts over a row-set x col-set block (bounds-safe)."""
    rows = sorted({int(r) for r in rows if 0 <= int(r) < M.shape[0]})
    cols = sorted({int(c) for c in cols if 0 <= int(c) < M.shape[1]})
    if not rows or not cols:
        return np.nan
    return float(np.nansum(M[np.ix_(rows, cols)]))


def set_mean(M, set1, set2):
    """Mean contact between two bead sets, excluding the diagonal if identical."""
    set1 = np.asarray([b for b in set1 if 0 <= b < M.shape[0]], dtype=int)
    set2 = np.asarray([b for b in set2 if 0 <= b < M.shape[1]], dtype=int)
    if len(set1) == 0 or len(set2) == 0:
        return np.nan
    sub = M[np.ix_(set1, set2)]
    if np.array_equal(set1, set2):
        vals = sub[~np.eye(len(set1), dtype=bool)]
    else:
        vals = sub.flatten()
    return float(np.mean(vals)) if len(vals) else np.nan


def cell(M, i, j):
    """Single matrix entry, returning NaN for out-of-range / NaN indices."""
    if pd.isna(i) or pd.isna(j):
        return np.nan
    i, j = int(i), int(j)
    if i < 0 or j < 0 or i >= M.shape[0] or j >= M.shape[1]:
        return np.nan
    return float(M[i, j])


def map_to_sv_index(bead_id, deleted_beads):
    """Shift a NO-SV bead index into SV indexing after deletion (None if deleted)."""
    bead_id = int(bead_id)
    if bead_id in deleted_beads:
        return None
    return bead_id - sum(db < bead_id for db in deleted_beads)


def clean_strand(x):
    return str(x).replace("'", "").replace('"', "").strip()


def zscore(x):
    std = x.std(ddof=0)
    if std == 0 or np.isnan(std):
        return x * 0.0
    return (x - x.mean()) / std


def classify_ccre_vs_gene(ccre_start, ccre_end, ccre_center, gene_start, gene_end,
                          strand, tss, promoter_window=2000):
    """Label a cCRE relative to a gene: promoter / gene-body / upstream / downstream."""
    if (ccre_start <= tss + promoter_window) and (ccre_end >= tss - promoter_window):
        return "promoter-overlap"
    if (ccre_start <= gene_end) and (ccre_end >= gene_start):
        return "gene-body"
    if strand == "+":
        return "upstream" if ccre_center < tss else "downstream"
    if strand == "-":
        return "upstream" if ccre_center > tss else "downstream"
    return "unknown"


def _studio():
    """Instantiate the chromodyn analysis object (imported lazily)."""
    from chromodyn.analysis import TrajectoryStudio
    return TrajectoryStudio()


# ===================================================================== #
#  Family 1: TRAJECTORY stages (depend on chromodyn)
# ===================================================================== #
def stage_heterogeneity(args):
    """Cluster/kinetics/PMF/MSM heterogeneity around the deletion (NOSV vs SV)."""
    studio = _studio()
    studio.load_store(args.nosv)
    xyz_nosv = studio.read_frames(args.nosv, frames=tuple(args.frames),
                                  beadSelection=None, XYZ=(0, 1, 2))
    studio.load_store(args.sv)
    xyz_sv = studio.read_frames(args.sv, frames=tuple(args.frames),
                                beadSelection=None, XYZ=(0, 1, 2))

    res = studio.compare_heterogeneity(
        xyz_nosv, xyz_sv, idx_left=args.idx_left, idx_right=args.idx_right,
        half_width=args.half_width, dt_per_frame=args.dt, ncomp_cluster=10,
        ncomp_msm=5, n_micro=50, lag_frames=args.lag)

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print("Wrote", args.out)


def stage_extra_metrics(args):
    """End-to-end, domain orientation, voxel overlap, contact kinetics, DCCM."""
    studio = _studio()
    studio.load_store(args.nosv)
    xyz_nosv = studio.read_frames(args.nosv, frames=tuple(args.frames),
                                  beadSelection=None, XYZ=(0, 1, 2))
    studio.load_store(args.sv)
    xyz_sv = studio.read_frames(args.sv, frames=tuple(args.frames),
                                beadSelection=None, XYZ=(0, 1, 2))

    idxL, idxR = args.idx_left, args.idx_right
    tadA = np.arange(args.tadA[0], args.tadA[1])
    tadB = np.arange(args.tadB[0], args.tadB[1])

    # 1) end-to-end across the deletion
    dN, statsN = studio.end_to_end_across(xyz_nosv, idxL, idxR)
    dS, statsS = studio.end_to_end_across(xyz_sv, idxL, idxR)
    ks = studio.ks_end_to_end(dN, dS)

    # 2) domain orientation
    _, aN = studio.domain_orientation_angle(xyz_nosv, tadA, tadB)
    _, aS = studio.domain_orientation_angle(xyz_sv, tadA, tadB)

    # 3) voxel occupancy + overlap
    H_A_N, _ = studio.voxel_occupancy(xyz_nosv, selection=tadA, nbins=40)
    H_B_N, _ = studio.voxel_occupancy(xyz_nosv, selection=tadB, nbins=40)
    H_A_S, _ = studio.voxel_occupancy(xyz_sv, selection=tadA, nbins=40)
    H_B_S, _ = studio.voxel_occupancy(xyz_sv, selection=tadB, nbins=40)
    J_N, dot_N = studio.voxel_overlap(H_A_N, H_B_N, threshold=1e-6)
    J_S, dot_S = studio.voxel_overlap(H_A_S, H_B_S, threshold=1e-6)

    # 4) contact autocorrelation / lifetimes (within vs across breakpoint)
    rng = np.random.default_rng(0)
    pairs_within = ([(i, j) for i in tadA for j in tadA if j > i]
                    + [(i, j) for i in tadB for j in tadB if j > i])
    pairs_cross = [(i, j) for i in tadA for j in tadB]
    pairs_within = [pairs_within[k] for k in rng.choice(
        len(pairs_within), size=min(2000, len(pairs_within)), replace=False)]
    pairs_cross = [pairs_cross[k] for k in rng.choice(
        len(pairs_cross), size=min(2000, len(pairs_cross)), replace=False)]

    rc = args.r_contact
    _, _, thwN = studio.contact_autocorrelation(xyz_nosv, pairs_within, rc, max_lag=100)
    _, _, thwS = studio.contact_autocorrelation(xyz_sv, pairs_within, rc, max_lag=100)
    _, _, thcN = studio.contact_autocorrelation(xyz_nosv, pairs_cross, rc, max_lag=100)
    _, _, thcS = studio.contact_autocorrelation(xyz_sv, pairs_cross, rc, max_lag=100)

    lifN_w = studio.contact_dwell_and_wait(xyz_nosv, pairs_within, rc)
    lifS_w = studio.contact_dwell_and_wait(xyz_sv, pairs_within, rc)
    lifN_c = studio.contact_dwell_and_wait(xyz_nosv, pairs_cross, rc)
    lifS_c = studio.contact_dwell_and_wait(xyz_sv, pairs_cross, rc)

    summary = {
        "end2end": {"NOSV": statsN, "SV": statsS, "KS": {"D": ks["D"], "p": ks["p"]}},
        "axis_angle_deg": {"NOSV": aN, "SV": aS},
        "voxel_overlap": {"NOSV": {"J": J_N, "dot": dot_N}, "SV": {"J": J_S, "dot": dot_S}},
        "autocorr_tauHalf": {"within": {"NOSV": thwN, "SV": thwS},
                             "across": {"NOSV": thcN, "SV": thcS}},
        "mean_lifetime": {"within": {"NOSV": lifN_w["mean_lifetime"], "SV": lifS_w["mean_lifetime"]},
                          "across": {"NOSV": lifN_c["mean_lifetime"], "SV": lifS_c["mean_lifetime"]}},
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print("Wrote", args.out)


def stage_rg_e2e(args):
    """Radius of gyration and end-to-end distance for a bead window, both conditions."""
    studio = _studio()
    sel = list(range(args.bead_lo, args.bead_hi))
    f0 = args.frames[0]

    def dump(values, path):
        with open(path, "w") as f:
            for i in range(0, len(values), args.stride):
                f.write("{0}\t{1:.6f}\n".format(f0 + i, values[i]))

    for tag, src in (("NOSV", args.nosv), ("SV", args.sv)):
        studio.load_store(src)
        xyz = studio.read_frames(src, frames=tuple(args.frames),
                                 beadSelection=sel, XYZ=(0, 1, 2))
        dump(studio.gyration_radius(xyz), "Rg_{0}_total.txt".format(tag))
        dump(studio.end_to_end(xyz), "E2E_{0}_total.txt".format(tag))
    print("Wrote Rg / E2E text files.")


def stage_sim_hic(args):
    """In-silico Hi-C contact matrix from a trajectory."""
    studio = _studio()
    sel = list(range(args.bead_lo, args.bead_hi))
    xyz = studio.read_frames(args.store, frames=tuple(args.frames),
                             beadSelection=sel, XYZ=(0, 1, 2))
    M = studio.simulated_hic(xyz)
    np.savetxt(args.out, M, fmt="%.6f")
    print("Wrote", args.out)


def stage_md_insulation(args):
    """Contact-based insulation profile from the trajectory (NOSV vs SV merged)."""
    studio = _studio()
    beads = range(args.bead_lo, args.bead_hi)

    studio.load_store(args.nosv)
    xyz_nosv = studio.read_frames(args.nosv, frames=tuple(args.frames),
                                  beadSelection=None, XYZ=(0, 1, 2))
    studio.load_store(args.sv)
    xyz_sv = studio.read_frames(args.sv, frames=tuple(args.frames),
                                beadSelection=None, XYZ=(0, 1, 2))

    nosv_df = studio.insulation_profile(xyz_nosv, beads=beads, window=args.window,
                                        contact_cutoff=args.cutoff).rename(columns={
        "insulation_mean": "NOSV_insulation_mean", "insulation_std": "NOSV_insulation_std",
        "insulation_sem": "NOSV_insulation_sem", "n_frames": "NOSV_n_frames"})
    sv_df = studio.insulation_profile(xyz_sv, beads=beads, window=args.window,
                                      contact_cutoff=args.cutoff).rename(columns={
        "insulation_mean": "SV_insulation_mean", "insulation_std": "SV_insulation_std",
        "insulation_sem": "SV_insulation_sem", "n_frames": "SV_n_frames"})

    out = pd.merge(nosv_df, sv_df, on="bead", how="inner")
    out["delta_insulation_SV_minus_NOSV"] = out["SV_insulation_mean"] - out["NOSV_insulation_mean"]
    out["log2FC_SV_over_NOSV"] = np.log2((out["SV_insulation_mean"] + 1e-12)
                                         / (out["NOSV_insulation_mean"] + 1e-12))
    out["window"] = args.window
    out["contact_cutoff_sigma"] = args.cutoff
    out.to_csv(args.out, sep="\t", index=False)
    print("Wrote", args.out)


# ===================================================================== #
#  Genomic constants shared by the matrix / annotation stages
# ===================================================================== #
REGION_START = 140_000_000
REGION_END = 145_000_000
RESOLUTION = 5_000
N_BEADS = 1000
DEL_START = 143_618_315
DEL_END = 143_632_522
DELETED_BEADS = list(range(723, 727))
LEFT_FLANK = list(range(700, 723))
RIGHT_FLANK = list(range(727, 751))
LOCAL_WINDOW = list(range(700, 751))
TARGET_GENES = ["GFUS", "ENSG00000254812", "ZNF623", "PYCR3", "TIGD5"]
ACTIVE_KEYWORDS = ["enhancer", "promoter", "PLS", "pELS", "dELS",
                   "DNase-H3K4me3", "CTCF-bound"]


# ===================================================================== #
#  Family 2: MATRIX / annotation stages (numpy + pandas only)
# ===================================================================== #
def _read_sequence_states(seq_file, one_based=True):
    df = pd.read_csv(seq_file, sep=r"\s+", header=None, names=["bead_id", "state"], comment="#")
    ids = df["bead_id"].astype(int).values
    raw = df["state"].astype(str).values
    if one_based:
        ids = ids - 1
    states = np.full(ids.max() + 1, "NA", dtype=object)
    states[ids] = raw
    return states


def _pad_states(states, n_beads):
    states = np.asarray(states, dtype=object)
    if len(states) >= n_beads:
        return states[:n_beads]
    out = np.full(n_beads, "NA", dtype=object)
    out[:len(states)] = states
    return out


def stage_local_hic(args):
    """Core-vs-vicinity contact profiles and left/right asymmetry around the SV."""
    allowed = ("E1", "E2", "E3", "E4", "E5")
    core0, core1 = args.sv_start - 1, args.sv_end - 1

    def safe(idx, n):
        idx = np.asarray(idx, dtype=int)
        return idx[(idx >= 0) & (idx < n)]

    def analyze(H, states, condition):
        n = H.shape[0]
        states = _pad_states(states, n)
        core = safe(np.arange(args.sv_start - 1, args.sv_end), n)
        vicinity = safe(np.arange(core0 - args.vicinity, core1 + args.vicinity + 1), n)
        left = safe(np.arange(core0 - args.asymmetry, core0), n)
        right = safe(np.arange(core1 + 1, core1 + args.asymmetry + 1), n)

        profile = H[np.ix_(core, vicinity)].mean(axis=0)
        a1 = [{"condition": condition, "target_bead_0based": int(b),
               "target_bead_1based": int(b + 1), "target_state": states[b],
               "mean_HiC_contact_with_core": float(v)}
              for b, v in zip(vicinity, profile)]

        a2 = []
        for st in allowed:
            mask = states[vicinity] == st
            a2.append({"condition": condition, "state": st,
                       "n_target_beads": int(mask.sum()),
                       "mean_HiC_contact_with_core": float(np.mean(profile[mask]))
                       if np.any(mask) else np.nan})

        a4 = []
        for side, targets in (("left", left), ("right", right)):
            if len(targets) == 0:
                continue
            side_profile = H[np.ix_(core, targets)].mean(axis=0)
            for st in allowed:
                mask = states[targets] == st
                a4.append({"condition": condition, "side": side, "state": st,
                           "n_target_beads": int(mask.sum()),
                           "mean_HiC_contact_with_core": float(np.mean(side_profile[mask]))
                           if np.any(mask) else np.nan})
        return pd.DataFrame(a1), pd.DataFrame(a2), pd.DataFrame(a4)

    H_nosv = load_matrix(args.nosv, fill=None)
    H_sv = load_matrix(args.sv, fill=None)
    states_nosv = _read_sequence_states(args.nosv_seq)
    states_sv = _read_sequence_states(args.sv_seq)

    a1n, a2n, a4n = analyze(H_nosv, states_nosv, "NOSV")
    a1s, a2s, a4s = analyze(H_sv, states_sv, "SV")
    pre = args.out_prefix
    pd.concat([a1n, a1s], ignore_index=True).to_csv(pre + "_analysis1_core_contact_profile.tsv", sep="\t", index=False)
    pd.concat([a2n, a2s], ignore_index=True).to_csv(pre + "_analysis2_core_contacts_by_state.tsv", sep="\t", index=False)
    pd.concat([a4n, a4s], ignore_index=True).to_csv(pre + "_analysis4_left_right_state_asymmetry.tsv", sep="\t", index=False)
    print("Wrote local-HiC tables with prefix", pre)


def _matrix_insulation_score(mat, bead, window):
    n = mat.shape[0]
    up = [b for b in range(bead - window, bead) if 0 <= b < n]
    down = [b for b in range(bead, bead + window) if 0 <= b < n]
    if not up or not down:
        return np.nan
    return float(np.nanmean(mat[np.ix_(up, down)]))


def stage_insulation_score(args):
    """Hi-C-matrix insulation score over a bead region, pooled across replicates."""
    region = list(range(args.bead_lo, args.bead_hi))
    rows = []
    for sim in range(args.n_sims):
        folder = os.path.join(args.base, str(sim))
        sv = load_matrix(os.path.join(folder, "{0}_{1}.txt".format(args.sv_prefix, sim)), fill=None)
        nosv = load_matrix(os.path.join(folder, "{0}_{1}.txt".format(args.nosv_prefix, sim)), fill=None)
        print("Processing simulation", sim)
        for bead in region:
            sv_s = _matrix_insulation_score(sv, bead, args.window)
            nosv_s = _matrix_insulation_score(nosv, bead, args.window)
            rows.append({"simulation": sim, "window": args.window, "bead": bead,
                         "NOSV_insulation": nosv_s, "SV_insulation": sv_s,
                         "delta_insulation_SV_minus_NOSV": sv_s - nosv_s,
                         "log2FC_SV_over_NOSV": np.log2((sv_s + 1e-12) / (nosv_s + 1e-12))})
    per_sim = pd.DataFrame(rows)
    per_sim.to_csv("insulation_score_per_simulation_beads{0}_{1}.tsv".format(args.bead_lo, args.bead_hi - 1),
                   sep="\t", index=False)

    summary = per_sim.groupby(["bead", "window"], as_index=False).agg(
        NOSV_mean=("NOSV_insulation", "mean"), NOSV_std=("NOSV_insulation", "std"),
        SV_mean=("SV_insulation", "mean"), SV_std=("SV_insulation", "std"),
        delta_mean=("delta_insulation_SV_minus_NOSV", "mean"),
        delta_std=("delta_insulation_SV_minus_NOSV", "std"),
        log2FC_mean=("log2FC_SV_over_NOSV", "mean"), log2FC_std=("log2FC_SV_over_NOSV", "std"),
        n_simulations=("simulation", "nunique"))
    for col in ("NOSV", "SV", "delta", "log2FC"):
        summary[col + "_sem"] = summary[col + "_std"] / np.sqrt(summary["n_simulations"])
    summary.to_csv("insulation_score_mean_std_sem_beads{0}_{1}.tsv".format(args.bead_lo, args.bead_hi - 1),
                   sep="\t", index=False)
    print("Done insulation-score.")


def stage_gene_centered(args):
    """Gene-centred mean contacts to several SV-region target sets, pooled."""
    gene_beads = {"TIGD5": list(range(719, 721)), "PYCR3": list(range(720, 723)),
                  "GFUS": list(range(722, 726)), "ENSG00000254812": list(range(725, 727)),
                  "ZNF623": list(range(727, 734))}
    ccres = pd.read_csv(args.ccres, sep="\t")
    ccres = ccres[(ccres["chr"] == "chr8") & (ccres["ccre_end"] >= REGION_START)
                  & (ccres["ccre_start"] < REGION_START + N_BEADS * RESOLUTION)].copy()
    ccres["beads"] = ccres.apply(lambda r: interval_to_beads(
        r["ccre_start"], r["ccre_end"], REGION_START, RESOLUTION, N_BEADS), axis=1)

    target_ccres = ccres[ccres["nearest_gene"].astype(str).apply(
        lambda x: any(g.lower() in x.lower() for g in TARGET_GENES))]
    target_ccre_beads = sorted({b for lst in target_ccres["beads"] for b in lst})
    local_ccre_beads = sorted({b for lst in ccres["beads"] for b in lst if b in LOCAL_WINDOW})

    regions = {"deleted_core_723_726": DELETED_BEADS, "left_flank_700_722": LEFT_FLANK,
               "right_flank_727_750": RIGHT_FLANK, "local_window_700_750": LOCAL_WINDOW,
               "target_gene_ccre_beads": target_ccre_beads,
               "local_ccre_beads_700_750": local_ccre_beads}

    rows = []
    for sim in range(args.n_sims):
        folder = os.path.join(args.base, str(sim))
        sv = load_matrix(os.path.join(folder, "SV_chr8_sim_hic_matrix_{0}.txt".format(sim)))
        nosv = load_matrix(os.path.join(folder, "NOSV_chr8_sim_hic_matrix_{0}.txt".format(sim)))
        print("Processing simulation", sim)
        for gene in TARGET_GENES:
            gb = gene_beads[gene]
            for name, region in regions.items():
                nc = block_mean(nosv, gb, region)
                sc = block_mean(sv, gb, region)
                rows.append({"simulation": sim, "gene": gene,
                             "gene_beads": ",".join(map(str, gb)), "target_region": name,
                             "target_beads": ",".join(map(str, region)),
                             "NOSV_contact": nc, "SV_contact": sc,
                             "delta_contact_SV_minus_NOSV": sc - nc,
                             "log2FC_SV_over_NOSV": np.log2((sc + 1e-12) / (nc + 1e-12))})
    per_sim = pd.DataFrame(rows)
    per_sim.to_csv("gene_centered_contacts_per_simulation.tsv", sep="\t", index=False)
    summary = per_sim.groupby(["gene", "gene_beads", "target_region", "target_beads"],
                              as_index=False).agg(
        NOSV_mean=("NOSV_contact", "mean"), NOSV_std=("NOSV_contact", "std"),
        SV_mean=("SV_contact", "mean"), SV_std=("SV_contact", "std"),
        delta_mean=("delta_contact_SV_minus_NOSV", "mean"),
        delta_std=("delta_contact_SV_minus_NOSV", "std"),
        log2FC_mean=("log2FC_SV_over_NOSV", "mean"), log2FC_std=("log2FC_SV_over_NOSV", "std"),
        n_simulations=("simulation", "nunique"))
    summary.to_csv("gene_centered_contacts_mean_std.tsv", sep="\t", index=False)
    print("Done gene-centered.")


def stage_vulnerability(args):
    """Rank target genes by a regulatory vulnerability score (lost/gained contacts)."""
    genes = pd.read_csv(args.genes, sep="\t")
    ccres = pd.read_csv(args.ccres, sep="\t")
    bp_left, bp_right = 723, 726

    genes = genes[(genes["chr"] == "chr8") & (
        genes["gene_name"].isin(TARGET_GENES) |
        genes["gene_id"].str.replace(r"\.\d+$", "", regex=True).isin(TARGET_GENES))].copy()
    if genes.empty:
        raise RuntimeError("No target genes found.")

    records_genes = []
    for _, row in genes.iterrows():
        gb = interval_to_beads(int(row["gene_start"]), int(row["gene_end"]) + 1,
                               REGION_START, RESOLUTION, N_BEADS)
        center_bead = coord_to_bead((int(row["gene_start"]) + int(row["gene_end"])) / 2,
                                    REGION_START, RESOLUTION)
        overlaps = not (int(row["gene_end"]) < DEL_START or int(row["gene_start"]) > DEL_END)
        if center_bead < bp_left:
            ectopic = RIGHT_FLANK
        elif center_bead > bp_right:
            ectopic = LEFT_FLANK
        else:
            ectopic = LEFT_FLANK + RIGHT_FLANK
        records_genes.append({"gene": row["gene_name"], "gene_id": row["gene_id"],
                              "gene_start": int(row["gene_start"]), "gene_end": int(row["gene_end"]),
                              "gene_center_bead": center_bead, "gene_beads": gb,
                              "ectopic_region": ectopic, "directly_overlaps_deletion": int(overlaps)})
    gene_df = pd.DataFrame(records_genes)

    ccres = ccres[ccres["chr"] == "chr8"].copy()
    ccres["ccre_beads"] = ccres.apply(lambda r: interval_to_beads(
        int(r["ccre_start"]), int(r["ccre_end"]) + 1, REGION_START, RESOLUTION, N_BEADS), axis=1)
    deleted_ccres = ccres[~((ccres["ccre_end"] < DEL_START) | (ccres["ccre_start"] > DEL_END))]
    deleted_ccre_beads = sorted({b for lst in deleted_ccres["ccre_beads"] for b in lst})
    all_ccre_beads = sorted({b for lst in ccres["ccre_beads"] for b in lst})

    records = []
    for sim in range(args.n_sims):
        folder = os.path.join(args.base, str(sim))
        sv = sorted(glob.glob(os.path.join(folder, "SV_chr8_sim_hic_matrix_*.txt")))
        nosv = sorted(glob.glob(os.path.join(folder, "NOSV_chr8_sim_hic_matrix_*.txt")))
        if not sv or not nosv:
            print("Skipping simulation", sim, "(missing matrix)")
            continue
        M_sv = load_matrix(sv[0], fill="nan")
        M_nosv = load_matrix(nosv[0], fill="nan")
        local_region = LEFT_FLANK + DELETED_BEADS + RIGHT_FLANK
        for _, g in gene_df.iterrows():
            gb = g["gene_beads"]
            nosv_local = block_mean(M_nosv, gb, local_region)
            sv_local = block_mean(M_sv, gb, local_region)
            nosv_ect = block_mean(M_nosv, gb, g["ectopic_region"])
            sv_ect = block_mean(M_sv, gb, g["ectopic_region"])
            nearby = [b for b in deleted_ccre_beads if min(abs(b - x) for x in gb) <= 10]
            records.append({"simulation": sim, "gene": g["gene"], "gene_id": g["gene_id"],
                            "gene_start": g["gene_start"], "gene_end": g["gene_end"],
                            "gene_center_bead": g["gene_center_bead"],
                            "gene_beads": ",".join(map(str, gb)),
                            "directly_overlaps_deletion": g["directly_overlaps_deletion"],
                            "lost_local_contacts": max((nosv_local or 0) - (sv_local or 0), 0),
                            "gained_ectopic_contacts": max((sv_ect or 0) - (nosv_ect or 0), 0),
                            "n_nearby_deleted_ccres": len(set(nearby)),
                            "delta_all_cCRE_contact": block_mean(M_sv, gb, all_ccre_beads)
                            - block_mean(M_nosv, gb, all_ccre_beads)})
    per_sim = pd.DataFrame(records)
    if per_sim.empty:
        raise RuntimeError("No simulation results generated.")
    per_sim.to_csv("gene_regulatory_vulnerability_score_per_simulation.tsv", sep="\t", index=False)

    summary = per_sim.groupby(["gene", "gene_id", "gene_center_bead",
                               "directly_overlaps_deletion"], as_index=False).agg(
        lost_local_contacts_mean=("lost_local_contacts", "mean"),
        gained_ectopic_contacts_mean=("gained_ectopic_contacts", "mean"),
        n_nearby_deleted_ccres=("n_nearby_deleted_ccres", "max"),
        delta_all_cCRE_contact_mean=("delta_all_cCRE_contact", "mean"),
        n_simulations=("simulation", "nunique"))
    summary["lost_local_z"] = zscore(summary["lost_local_contacts_mean"])
    summary["gained_ectopic_z"] = zscore(summary["gained_ectopic_contacts_mean"])
    summary["deleted_ccre_z"] = zscore(summary["n_nearby_deleted_ccres"])
    summary["direct_overlap_z"] = zscore(summary["directly_overlaps_deletion"])
    summary["gene_regulatory_vulnerability_score"] = (
        summary["lost_local_z"] + summary["gained_ectopic_z"]
        + summary["deleted_ccre_z"] + summary["direct_overlap_z"])
    summary = summary.sort_values("gene_regulatory_vulnerability_score", ascending=False)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    summary.to_csv("gene_regulatory_vulnerability_score_summary.tsv", sep="\t", index=False)
    print("Done vulnerability.\n", summary[["rank", "gene",
          "gene_regulatory_vulnerability_score"]].to_string(index=False))


def stage_local_buffer(args):
    """Local active-cCRE buffering of target genes across replicates and windows."""
    def is_active(label):
        return any(k.lower() in str(label).lower() for k in ACTIVE_KEYWORDS)

    genes = pd.read_csv(args.genes, sep="\t")
    genes = genes[genes["gene_name"].isin(["ZNF623", "GFUS", "TIGD5", "PYCR3"])].copy()
    genes["tss"] = genes.apply(lambda r: int(r["gene_start"]) if r["strand"] == "+"
                               else int(r["gene_end"]), axis=1)
    genes["gene_bead"] = genes["tss"].apply(lambda p: coord_to_bead(p, REGION_START, RESOLUTION))

    ccres = pd.read_csv(args.ccres, sep="\t")
    class_col = "classification" if "classification" in ccres.columns else ccres.columns[-1]
    if "ccre_bead" not in ccres.columns:
        ccres["ccre_mid"] = ((ccres["ccre_start"] + ccres["ccre_end"]) / 2).astype(int)
        ccres["ccre_bead"] = ccres["ccre_mid"].apply(lambda p: coord_to_bead(p, REGION_START, RESOLUTION))
    ccres = ccres.rename(columns={class_col: "ccre_class"})
    for col in ("H3K27ac_zscore", "H3K4me3_zscore", "signal1_zscore"):
        if col not in ccres.columns:
            ccres[col] = 0.0

    def buffering(gene, gene_bead, wt, sv, window):
        local = ccres[(ccres["ccre_bead"] >= gene_bead - window)
                      & (ccres["ccre_bead"] <= gene_bead + window)].copy()
        local["distance_beads"] = (local["ccre_bead"] - gene_bead).abs()
        local["is_active"] = local["ccre_class"].apply(is_active)
        active = local[local["is_active"]].copy()
        if len(active) > 0:
            active["active_signal"] = (active["H3K27ac_zscore"].fillna(0)
                                       + active["H3K4me3_zscore"].fillna(0)
                                       + active["signal1_zscore"].fillna(0))
            wt_c = np.array([cell(wt, gene_bead, int(b)) for b in active["ccre_bead"]], float)
            sv_c = np.array([cell(sv, gene_bead, int(b)) for b in active["ccre_bead"]], float)
            mean_wt, mean_sv = np.nanmean(wt_c), np.nanmean(sv_c)
            retention = mean_sv / mean_wt if (mean_wt and not np.isnan(mean_wt)) else np.nan
            return {"n_local_ccres": len(local), "n_active_ccres": len(active),
                    "min_distance_to_active_ccre": active["distance_beads"].min(),
                    "mean_distance_to_active_ccre": active["distance_beads"].mean(),
                    "buffering_score_count": float(np.sum(1.0 / (1.0 + active["distance_beads"]))),
                    "buffering_score_signal": float(np.sum(active["active_signal"]
                                                           / (1.0 + active["distance_beads"]))),
                    "mean_contact_WT": mean_wt, "mean_contact_SV": mean_sv,
                    "delta_contact_SV_minus_WT": mean_sv - mean_wt,
                    "contact_retention_SV_over_WT": retention}
        return {"n_local_ccres": len(local), "n_active_ccres": 0,
                "min_distance_to_active_ccre": np.nan, "mean_distance_to_active_ccre": np.nan,
                "buffering_score_count": 0.0, "buffering_score_signal": 0.0,
                "mean_contact_WT": np.nan, "mean_contact_SV": np.nan,
                "delta_contact_SV_minus_WT": np.nan, "contact_retention_SV_over_WT": np.nan}

    rows = []
    for run in range(args.n_sims):
        folder = os.path.join(args.base, str(run))
        wt = load_matrix(_first_existing(folder, ["NOSV_chr8_sim_hic_matrix_{0}.txt".format(run),
                                                  "NOSV_chr8_sim_hic_matrix.txt"]))
        sv = load_matrix(_first_existing(folder, ["SV_chr8_sim_hic_matrix_{0}.txt".format(run),
                                                  "SV_chr8_sim_hic_matrix.txt"]))
        print("Processing run", run)
        for window in args.windows:
            for _, g in genes.iterrows():
                rec = buffering(g["gene_name"], int(g["gene_bead"]), wt, sv, window)
                rec.update({"run": run, "window_beads": window, "gene": g["gene_name"],
                            "gene_bead": int(g["gene_bead"])})
                rows.append(rec)
    per_run = pd.DataFrame(rows)
    per_run.to_csv("local_buffering_per_gene_per_run_all_windows.tsv", sep="\t", index=False)

    metrics = ["n_local_ccres", "n_active_ccres", "min_distance_to_active_ccre",
               "mean_distance_to_active_ccre", "buffering_score_count", "buffering_score_signal",
               "mean_contact_WT", "mean_contact_SV", "delta_contact_SV_minus_WT",
               "contact_retention_SV_over_WT"]
    summary_rows = []
    for (window, gene), gdf in per_run.groupby(["window_beads", "gene"]):
        row = {"window_beads": window, "gene": gene, "n_runs": gdf["run"].nunique()}
        for m in metrics:
            vals = gdf[m].astype(float)
            row[m + "_mean"] = vals.mean(skipna=True)
            row[m + "_std"] = vals.std(skipna=True, ddof=1)
            row[m + "_sem"] = vals.std(skipna=True, ddof=1) / np.sqrt(vals.count())
        summary_rows.append(row)
    pd.DataFrame(summary_rows).sort_values(["window_beads", "gene"]).to_csv(
        "local_buffering_per_gene_mean_variance_all_windows.tsv", sep="\t", index=False)
    print("Done local-buffer.")


def _first_existing(folder, candidates):
    for name in candidates:
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError("None of {0} found in {1}".format(candidates, folder))


def stage_reg_rewire(args):
    """Regulatory contact rewiring between promoter / enhancer / gene-body classes."""
    priority = {"none": 0, "gene_body": 1, "TF_accessible": 2, "distal_enhancer": 3,
                "proximal_enhancer": 4, "promoter": 5}

    def classify(label):
        label = str(label).lower()
        if "promoter" in label or "pls" in label:
            return "promoter"
        if "proximal" in label or "pels" in label:
            return "proximal_enhancer"
        if "distal" in label or "dels" in label:
            return "distal_enhancer"
        return "TF_accessible"

    bead_table = pd.read_csv(args.beads, sep="\t")
    for c in ("bead_id", "bead_start", "bead_end"):
        bead_table[c] = bead_table[c].astype(int)
    bead_class = pd.DataFrame({"bead_id": bead_table["bead_id"].values.astype(int),
                               "class": ["none"] * len(bead_table)})

    def assign(bead_id, new_class):
        idx = bead_class["bead_id"] == bead_id
        if idx.sum() == 0:
            return
        current = bead_class.loc[idx, "class"].values[0]
        if priority[new_class] > priority[current]:
            bead_class.loc[idx, "class"] = new_class

    genes = pd.read_csv(args.genes, sep="\t")
    genes = genes[genes["chr"] == "chr8"]
    for _, row in genes.iterrows():
        for b in beads_from_table(int(row["gene_start"]), int(row["gene_end"]), bead_table):
            assign(b, "gene_body")
    ccres = pd.read_csv(args.ccres, sep="\t")
    ccres = ccres[ccres["chr"] == "chr8"]
    for _, row in ccres.iterrows():
        cls = classify(row["classification"])
        for b in beads_from_table(int(row["ccre_start"]), int(row["ccre_end"]), bead_table):
            assign(b, cls)
    bead_class.to_csv("regulatory_bead_classes.tsv", sep="\t", index=False)
    print(bead_class["class"].value_counts())

    def idx(name):
        return bead_class.loc[bead_class["class"] == name, "bead_id"].values.astype(int)

    def contact_types(M):
        promoter = idx("promoter")
        enhancer = np.unique(np.concatenate([idx("proximal_enhancer"), idx("distal_enhancer")]))
        gene_body = idx("gene_body")
        tf = idx("TF_accessible")
        return {"promoter_enhancer": set_mean(M, promoter, enhancer),
                "gene_enhancer": set_mean(M, gene_body, enhancer),
                "promoter_promoter": set_mean(M, promoter, promoter),
                "enhancer_enhancer": set_mean(M, enhancer, enhancer),
                "promoter_TF_accessible": set_mean(M, promoter, tf),
                "enhancer_TF_accessible": set_mean(M, enhancer, tf),
                "proximal_enhancer_promoter": set_mean(M, promoter, idx("proximal_enhancer")),
                "distal_enhancer_promoter": set_mean(M, promoter, idx("distal_enhancer"))}

    rows = []
    for sim in range(args.n_sims):
        folder = os.path.join(args.base, str(sim))
        sv_path = os.path.join(folder, "SV_chr8_sim_hic_matrix_{0}.txt".format(sim))
        nosv_path = os.path.join(folder, "NOSV_chr8_sim_hic_matrix_{0}.txt".format(sim))
        if not (os.path.exists(sv_path) and os.path.exists(nosv_path)):
            print("Missing matrices for sim", sim)
            continue
        sv_c = contact_types(load_matrix(sv_path))
        nosv_c = contact_types(load_matrix(nosv_path))
        for k in sv_c:
            rows.append({"sim": sim, "contact_type": k, "NOSV": nosv_c[k], "SV": sv_c[k],
                         "delta_SV_minus_NOSV": sv_c[k] - nosv_c[k]})
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No simulations processed.")
    df.to_csv("regulatory_contact_rewiring_per_sim.tsv", sep="\t", index=False)
    df.groupby("contact_type").agg(
        NOSV_mean=("NOSV", "mean"), NOSV_std=("NOSV", "std"),
        SV_mean=("SV", "mean"), SV_std=("SV", "std"),
        delta_mean=("delta_SV_minus_NOSV", "mean"), delta_std=("delta_SV_minus_NOSV", "std"),
        n=("delta_SV_minus_NOSV", "count")).reset_index().to_csv(
        "regulatory_contact_rewiring_mean_std.tsv", sep="\t", index=False)
    print("Done reg-rewire.")


def stage_break_rewire(args):
    """Left-vs-right cross-breakpoint contact comparisons by feature class."""
    LEFT_W, DEL_W, RIGHT_W = range(700, 723), range(723, 727), range(727, 751)

    def split(beads):
        return ([b for b in beads if b in LEFT_W],
                [b for b in beads if b in DEL_W],
                [b for b in beads if b in RIGHT_W])

    beads = pd.read_csv(args.beads, sep="\t")
    genes = pd.read_csv(args.genes, sep="\t")
    target = genes[genes["gene_name"].isin(TARGET_GENES) |
                   genes["gene_id"].str.replace(r"\.\d+$", "", regex=True).isin(TARGET_GENES)]
    gene_to_beads = {row["gene_name"]: beads_from_table(row["gene_start"], row["gene_end"], beads)
                     for _, row in target.iterrows()}
    all_gene_beads = sorted({b for lst in gene_to_beads.values() for b in lst})
    left_gene, _, right_gene = split(all_gene_beads)

    ccre_beads = beads.loc[beads["ccre_count"] > 0, "bead_id"].astype(int).tolist()
    prom_beads = beads.loc[beads["promoter_ccre_count"] > 0, "bead_id"].astype(int).tolist()
    enh_beads = beads.loc[beads["enhancer_ccre_count"] > 0, "bead_id"].astype(int).tolist()
    left_ccre, _, right_ccre = split(ccre_beads)
    left_prom, _, right_prom = split(prom_beads)
    left_enh, _, right_enh = split(enh_beads)
    left_all, right_all = list(LEFT_W), list(RIGHT_W)

    comparisons = {
        "left_all_vs_right_all": (left_all, right_all),
        "left_ccre_vs_right_gene": (left_ccre, right_gene),
        "left_enhancer_vs_right_gene": (left_enh, right_gene),
        "left_promoter_vs_right_gene": (left_prom, right_gene),
        "left_gene_vs_right_ccre": (left_gene, right_ccre),
        "left_gene_vs_right_enhancer": (left_gene, right_enh),
        "left_gene_vs_right_promoter": (left_gene, right_prom),
        "left_ccre_vs_right_ccre": (left_ccre, right_ccre),
        "left_enhancer_vs_right_promoter": (left_enh, right_prom),
        "left_promoter_vs_right_enhancer": (left_prom, right_enh),
        "left_gene_vs_right_gene": (left_gene, right_gene)}

    rows = []
    for sim in range(args.n_sims):
        folder = os.path.join(args.base, str(sim))
        sv_path = os.path.join(folder, "SV_chr8_sim_hic_matrix_{0}.txt".format(sim))
        nosv_path = os.path.join(folder, "NOSV_chr8_sim_hic_matrix_{0}.txt".format(sim))
        if not (os.path.exists(sv_path) and os.path.exists(nosv_path)):
            print("Missing matrices for sim", sim)
            continue
        M_sv = load_matrix(sv_path, fill=None)
        M_nosv = load_matrix(nosv_path, fill=None)
        for name, (lset, rset) in comparisons.items():
            sv_m, nosv_m = block_mean(M_sv, lset, rset), block_mean(M_nosv, lset, rset)
            sv_s, nosv_s = block_sum(M_sv, lset, rset), block_sum(M_nosv, lset, rset)
            rows.append({"simulation": sim, "comparison": name,
                         "n_left_beads": len(lset), "n_right_beads": len(rset),
                         "SV_mean_contact": sv_m, "NOSV_mean_contact": nosv_m,
                         "delta_mean_contact": sv_m - nosv_m,
                         "fold_change_mean_contact": sv_m / nosv_m if nosv_m else np.nan,
                         "SV_sum_contact": sv_s, "NOSV_sum_contact": nosv_s,
                         "delta_sum_contact": sv_s - nosv_s,
                         "fold_change_sum_contact": sv_s / nosv_s if nosv_s else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv("analysis3_breakpoint_rewiring_per_simulation.tsv", sep="\t", index=False)
    df.groupby("comparison").agg(
        n_simulations=("simulation", "count"),
        SV_mean_contact_avg=("SV_mean_contact", "mean"), SV_mean_contact_std=("SV_mean_contact", "std"),
        NOSV_mean_contact_avg=("NOSV_mean_contact", "mean"), NOSV_mean_contact_std=("NOSV_mean_contact", "std"),
        delta_mean_contact_avg=("delta_mean_contact", "mean"), delta_mean_contact_std=("delta_mean_contact", "std"),
        delta_sum_contact_avg=("delta_sum_contact", "mean"), delta_sum_contact_std=("delta_sum_contact", "std"),
    ).reset_index().to_csv("analysis3_breakpoint_rewiring_summary.tsv", sep="\t", index=False)
    print("Done break-rewire.")


def stage_direction_loss(args):
    """Direction-aware regulatory loss from deleted cCREs to target-gene TSS."""
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    genes = pd.read_csv(args.genes, sep="\t")
    ccres = pd.read_csv(args.ccres, sep="\t")
    beads = pd.read_csv(args.beads, sep="\t")

    genes["strand"] = genes["strand"].apply(clean_strand)
    ccres["ccre_center"] = ((ccres["ccre_start"] + ccres["ccre_end"]) / 2).astype(int)
    if args.enhancer_split:
        ccres["is_enhancer"] = ccres["classification"].apply(
            lambda c: "enhancer" in str(c).lower())

    deleted_beads = beads.loc[beads["deleted_in_sv"] == 1, "bead_id"].astype(int).tolist()
    deleted_ccres = ccres[(ccres["ccre_start"] <= DEL_END) & (ccres["ccre_end"] >= DEL_START)].copy()
    deleted_ccres["ccre_bead"] = deleted_ccres["ccre_center"].apply(lambda x: bead_for_position(x, beads))
    deleted_ccres = deleted_ccres.dropna(subset=["ccre_bead"]).copy()
    deleted_ccres["ccre_bead"] = deleted_ccres["ccre_bead"].astype(int)

    genes_sub = genes[genes["gene_name"].isin(TARGET_GENES) | genes["gene_id"].isin(TARGET_GENES)].copy()
    if len(genes_sub) == 0:
        raise ValueError("No target genes found.")
    genes_sub["TSS"] = genes_sub.apply(lambda r: r["gene_start"] if r["strand"] == "+"
                                       else r["gene_end"], axis=1)
    genes_sub["TSS_bead"] = genes_sub["TSS"].apply(lambda x: bead_for_position(x, beads))
    genes_sub = genes_sub.dropna(subset=["TSS_bead"]).copy()
    genes_sub["TSS_bead"] = genes_sub["TSS_bead"].astype(int)

    sim_folders = []
    for folder in sorted(glob.glob(os.path.join(args.base, "*"))):
        if not os.path.isdir(folder):
            continue
        nosv = glob.glob(os.path.join(folder, "NOSV_chr8_sim_hic_matrix_*.txt"))
        sv = glob.glob(os.path.join(folder, "SV_chr8_sim_hic_matrix_*.txt"))
        if nosv and sv:
            sim_folders.append((folder, sorted(nosv)[0], sorted(sv)[0]))
    if not sim_folders:
        raise FileNotFoundError("No simulation folders found.")

    rows = []
    for folder, nosv_path, sv_path in sim_folders:
        sim_name = os.path.basename(folder)
        nosv_mat = np.loadtxt(nosv_path)
        sv_mat = np.loadtxt(sv_path)
        removed = sv_mat.shape[0] != nosv_mat.shape[0]
        for _, gene in genes_sub.iterrows():
            tss_bead = int(gene["TSS_bead"])
            for _, ccre in deleted_ccres.iterrows():
                ccre_bead = int(ccre["ccre_bead"])
                direction = classify_ccre_vs_gene(
                    int(ccre["ccre_start"]), int(ccre["ccre_end"]), int(ccre["ccre_center"]),
                    int(gene["gene_start"]), int(gene["gene_end"]), gene["strand"], int(gene["TSS"]))
                nosv_c = cell(nosv_mat, tss_bead, ccre_bead)
                if removed:
                    st, sc = map_to_sv_index(tss_bead, deleted_beads), map_to_sv_index(ccre_bead, deleted_beads)
                    sv_c = 0.0 if (st is None or sc is None) else cell(sv_mat, st, sc)
                else:
                    sv_c = cell(sv_mat, tss_bead, ccre_bead)
                row = {"simulation": sim_name, "gene_name": gene["gene_name"],
                       "gene_id": gene["gene_id"], "strand": gene["strand"],
                       "ccre_accession": ccre.get("accession", ""),
                       "ccre_classification": ccre["classification"], "direction_class": direction,
                       "NOSV_contact": nosv_c, "SV_contact": sv_c,
                       "delta_contact_SV_minus_NOSV": sv_c - nosv_c}
                if args.enhancer_split:
                    row["is_enhancer"] = bool(ccre["is_enhancer"])
                rows.append(row)

    all_df = pd.DataFrame(rows)

    def summarize(df, tag):
        sub_dir = os.path.join(out_dir, tag)
        os.makedirs(sub_dir, exist_ok=True)
        df.to_csv(os.path.join(sub_dir, tag + "_ccre_level_per_simulation.tsv"), sep="\t", index=False)
        per_gene = df.groupby(["simulation", "gene_name", "gene_id", "strand", "direction_class"],
                              as_index=False).agg(
            n_deleted_ccres=("ccre_accession", "nunique"),
            NOSV_contact_sum=("NOSV_contact", "sum"), SV_contact_sum=("SV_contact", "sum"),
            delta_contact_sum=("delta_contact_SV_minus_NOSV", "sum"),
            NOSV_contact_mean=("NOSV_contact", "mean"), SV_contact_mean=("SV_contact", "mean"),
            delta_contact_mean=("delta_contact_SV_minus_NOSV", "mean"))
        per_gene.to_csv(os.path.join(sub_dir, tag + "_gene_summary_per_simulation.tsv"), sep="\t", index=False)
        mean_std = per_gene.groupby(["gene_name", "gene_id", "strand", "direction_class"],
                                    as_index=False).agg(
            delta_contact_sum_mean=("delta_contact_sum", "mean"),
            delta_contact_sum_std=("delta_contact_sum", "std"),
            n_deleted_ccres_mean=("n_deleted_ccres", "mean")).fillna(0)
        mean_std.to_csv(os.path.join(sub_dir, tag + "_gene_summary_mean_std.tsv"), sep="\t", index=False)
        mean_std.pivot_table(index="gene_name", columns="direction_class",
                             values="delta_contact_sum_mean", fill_value=0).to_csv(
            os.path.join(sub_dir, "plot_ready_{0}_delta_contact_sum_mean.tsv".format(tag)), sep="\t")

    if args.enhancer_split:
        summarize(all_df, "all_ccres")
        summarize(all_df[all_df["is_enhancer"]], "enhancer_only")
        summarize(all_df[~all_df["is_enhancer"]], "non_enhancer")
    else:
        summarize(all_df, "all_ccres")
    print("Done direction-loss. Results in", out_dir)


# ===================================================================== #
#  Family 3: AGGREGATE stages (pool per-replicate tables)
# ===================================================================== #
def stage_insulation_combine(args):
    """Pool per-folder contact-based insulation TSVs into one + mean/std/sem."""
    frames = []
    for sim in range(args.n_sims):
        path = os.path.join(args.base, str(sim), args.infile)
        if not os.path.exists(path):
            print("WARNING: missing", path)
            continue
        df = pd.read_csv(path, sep="\t")
        df["simulation"] = sim
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_csv("contact_based_insulation_all_simulations.tsv", sep="\t", index=False)

    summary = all_df.groupby(["bead", "window", "contact_cutoff_sigma"], as_index=False).agg(
        NOSV_mean=("NOSV_insulation_mean", "mean"), NOSV_std=("NOSV_insulation_mean", "std"),
        SV_mean=("SV_insulation_mean", "mean"), SV_std=("SV_insulation_mean", "std"),
        delta_mean=("delta_insulation_SV_minus_NOSV", "mean"),
        delta_std=("delta_insulation_SV_minus_NOSV", "std"),
        log2FC_mean=("log2FC_SV_over_NOSV", "mean"), log2FC_std=("log2FC_SV_over_NOSV", "std"),
        n_simulations=("simulation", "nunique"))
    for col in ("NOSV", "SV", "delta", "log2FC"):
        summary[col + "_sem"] = summary[col + "_std"] / np.sqrt(summary["n_simulations"])
    summary.to_csv("contact_based_insulation_mean_std_sem_beads700_750.tsv", sep="\t", index=False)
    print("Done insulation-combine.")


def stage_radial_aggregate(args):
    """Average radial-dynamics curves across replicate folders (mean/var/std)."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    for fname in args.files:
        curves, time_ref = [], None
        print("Processing:", fname)
        for i in range(args.n_folders):
            path = Path(str(i)) / fname
            if not path.exists():
                print("  missing:", path)
                continue
            data = np.loadtxt(path)
            time, mean_curve = data[:, 0], data[:, 1]
            if time_ref is None:
                time_ref = time
            elif not np.allclose(time_ref, time):
                raise ValueError("Time mismatch in {0}".format(path))
            curves.append(mean_curve)
        curves = np.array(curves)
        print("  loaded {0} replicates".format(curves.shape[0]))
        out = np.column_stack([time_ref, np.mean(curves, axis=0),
                               np.var(curves, axis=0), np.std(curves, axis=0)])
        header = "time   mean_r_over_R   variance   std_dev\nAggregated over {0} folders".format(args.n_folders)
        np.savetxt(out_dir / ("FINAL_" + fname), out, header=header)
    print("Done radial-aggregate.")


# ===================================================================== #
#  Family 4: PLOT stages
# ===================================================================== #
def stage_plot_heterogeneity(args):
    """Bar/line plots from a single heterogeneity_summary.json."""
    import matplotlib.pyplot as plt
    with open(args.json, "r") as f:
        res = json.load(f)

    width = 0.35
    pops = res["populations"]
    labels = ["Insulated", "Fused"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots()
    ax.bar(x - width / 2, [pops["NOSV"]["insulated"], pops["NOSV"]["fused"]], width, label="NOSV")
    ax.bar(x + width / 2, [pops["SV"]["insulated"], pops["SV"]["fused"]], width, label="SV")
    ax.set_ylabel("Fraction"); ax.set_title("State Populations")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.legend()
    plt.savefig("populations.png", dpi=300); plt.close()

    kin = res["kinetics"]
    fig, ax = plt.subplots()
    ax.bar(x - width / 2, [kin["NOSV"]["tau0"], kin["NOSV"]["tau1"]], width, label="NOSV")
    ax.bar(x + width / 2, [kin["SV"]["tau0"], kin["SV"]["tau1"]], width, label="SV")
    ax.set_ylabel("Mean Dwell Time (frames)"); ax.set_title("State Lifetimes")
    ax.set_xticks(x); ax.set_xticklabels(["Insulated (tau0)", "Fused (tau1)"], rotation=30); ax.legend()
    plt.savefig("kinetics.png", dpi=300); plt.close()

    pmf_N, pmf_S = res["pmf"]["NOSV"], res["pmf"]["SV"]
    fig, ax = plt.subplots()
    ax.plot(pmf_N["centers"], pmf_N["F_kBT"], label="NOSV", lw=2)
    ax.plot(pmf_S["centers"], pmf_S["F_kBT"], label="SV", lw=2)
    ax.set_xlabel("Distance"); ax.set_ylabel("Free Energy (kBT)")
    ax.set_title("PMF along the breakpoint pair"); ax.legend()
    plt.savefig("pmf.png", dpi=300); plt.close()

    msm_N, msm_S = res["msm"]["NOSV"], res["msm"]["SV"]
    fig, ax = plt.subplots()
    ax.scatter(range(1, len(msm_N["implied_timescales"]) + 1), msm_N["implied_timescales"],
               marker="o", label="NOSV")
    ax.scatter(range(1, len(msm_S["implied_timescales"]) + 1), msm_S["implied_timescales"],
               marker="s", label="SV")
    ax.set_yscale("log"); ax.set_xlabel("Eigenmode Index"); ax.set_ylabel("Timescale (frames)")
    ax.set_title("MSM Implied Timescales (lag={0})".format(msm_N["lag_frames"])); ax.legend()
    plt.savefig("msm_timescales.png", dpi=300); plt.close()
    print("Wrote heterogeneity plots.")


def stage_plot_het_aggregate(args):
    """Aggregate many heterogeneity_summary_{i}.json and plot mean +/- SD."""
    import matplotlib.pyplot as plt
    files = [os.path.join(args.base, args.pattern.format(i)) for i in range(args.n_files)]
    data = []
    for fp in files:
        if os.path.exists(fp):
            try:
                with open(fp) as f:
                    data.append(json.load(f))
            except Exception as e:  # noqa: BLE001
                print("Skip", fp, e)
    print("Found", len(data), "JSON files.")

    def stat(cond, state, key="populations"):
        return np.array([d[key][cond][state] for d in data if key in d], float)

    width = 0.38
    labels = ["Insulated", "Fused"]
    x = np.arange(len(labels))
    if any("populations" in d for d in data):
        nm = [stat("NOSV", "insulated").mean(), stat("NOSV", "fused").mean()]
        ns = [stat("NOSV", "insulated").std(), stat("NOSV", "fused").std()]
        sm = [stat("SV", "insulated").mean(), stat("SV", "fused").mean()]
        ss = [stat("SV", "insulated").std(), stat("SV", "fused").std()]
        plt.figure(figsize=(5, 4))
        plt.bar(x - width / 2, nm, width, yerr=ns, capsize=4, label="NOSV")
        plt.bar(x + width / 2, sm, width, yerr=ss, capsize=4, label="SV")
        plt.xticks(x, labels); plt.ylabel("Fraction"); plt.title("State Populations (mean +/- SD)")
        plt.legend(); plt.tight_layout(); plt.savefig(args.prefix + "populations_mean.png", dpi=300); plt.close()

    if any("kinetics" in d for d in data):
        nm = [stat("NOSV", "tau0", "kinetics").mean(), stat("NOSV", "tau1", "kinetics").mean()]
        ns = [stat("NOSV", "tau0", "kinetics").std(), stat("NOSV", "tau1", "kinetics").std()]
        sm = [stat("SV", "tau0", "kinetics").mean(), stat("SV", "tau1", "kinetics").mean()]
        ss = [stat("SV", "tau0", "kinetics").std(), stat("SV", "tau1", "kinetics").std()]
        plt.figure(figsize=(5, 4))
        plt.bar(x - width / 2, nm, width, yerr=ns, capsize=4, label="NOSV")
        plt.bar(x + width / 2, sm, width, yerr=ss, capsize=4, label="SV")
        plt.xticks(x, ["Insulated (t0)", "Fused (t1)"]); plt.ylabel("Mean dwell time (frames)")
        plt.title("State Lifetimes (mean +/- SD)"); plt.legend(); plt.tight_layout()
        plt.savefig(args.prefix + "lifetimes_mean.png", dpi=300); plt.close()
    print("Wrote aggregate heterogeneity plots.")


def stage_plot_extra_metrics(args):
    """Aggregate extra_metrics_summary*.json into a CSV and bar plots."""
    import matplotlib.pyplot as plt
    files = sorted(set(glob.glob(args.pattern)))
    print("Found", len(files), "JSON files.")
    if not files:
        raise SystemExit("No extra_metrics_summary*.json found.")

    def get(d, *keys):
        cur = d
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return np.nan
            cur = cur[k]
        return cur

    def collect(paths):
        e2e = {"NOSV_median": [], "SV_median": [], "NOSV_iqr": [], "SV_iqr": [], "KS_p": []}
        ang = {"NOSV": [], "SV": []}
        vox = {"NOSV_J": [], "SV_J": []}
        for fp in paths:
            try:
                with open(fp) as f:
                    d = json.load(f)
            except Exception:  # noqa: BLE001
                continue
            e2e["NOSV_median"].append(get(d, "end2end", "NOSV", "median"))
            e2e["SV_median"].append(get(d, "end2end", "SV", "median"))
            e2e["NOSV_iqr"].append(get(d, "end2end", "NOSV", "iqr"))
            e2e["SV_iqr"].append(get(d, "end2end", "SV", "iqr"))
            e2e["KS_p"].append(get(d, "end2end", "KS", "p"))
            ang["NOSV"].append(get(d, "axis_angle_deg", "NOSV", "mean_deg"))
            ang["SV"].append(get(d, "axis_angle_deg", "SV", "mean_deg"))
            vox["NOSV_J"].append(get(d, "voxel_overlap", "NOSV", "J"))
            vox["SV_J"].append(get(d, "voxel_overlap", "SV", "J"))
        cast = lambda dd: {k: np.asarray(v, float) for k, v in dd.items()}
        return cast(e2e), cast(ang), cast(vox)

    e2e, ang, vox = collect(files)
    rows = []
    for prefix, dct in (("end2end", e2e), ("axis_angle", ang), ("voxel", vox)):
        for k, v in dct.items():
            rows.append({"metric": "{0}:{1}".format(prefix, k),
                         "mean": float(np.nanmean(v)), "sd": float(np.nanstd(v)),
                         "n": int(np.isfinite(v).sum())})
    pd.DataFrame(rows).to_csv("extra_metrics_aggregate.csv", index=False)

    os.makedirs("agg_plots", exist_ok=True)
    labels = ["NOSV", "SV"]
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].bar(labels, [np.nanmean(e2e["NOSV_median"]), np.nanmean(e2e["SV_median"])],
              yerr=[np.nanstd(e2e["NOSV_median"]), np.nanstd(e2e["SV_median"])], capsize=4)
    ax[0].set_ylabel("End-to-end median")
    ax[1].bar(labels, [np.nanmean(ang["NOSV"]), np.nanmean(ang["SV"])],
              yerr=[np.nanstd(ang["NOSV"]), np.nanstd(ang["SV"])], capsize=4, color=["C0", "C1"])
    ax[1].set_ylabel("Domain axis angle (deg)")
    plt.suptitle("SV vs NOSV (mean +/- SD over replicates)")
    plt.tight_layout(); plt.savefig("agg_plots/extra_metrics.png", dpi=200); plt.close()
    print("Wrote extra_metrics_aggregate.csv and agg_plots/extra_metrics.png")


# ===================================================================== #
#  Command-line dispatcher
# ===================================================================== #
_DEFAULT_FRAMES = [5001, 399999, 1]


def build_parser():
    p = argparse.ArgumentParser(
        description="SV vs NO-SV analysis suite (trajectory + Hi-C matrix + plots).")
    p.add_argument("--list", action="store_true", help="list all stages and exit")
    sub = p.add_subparsers(dest="stage")

    def traj_pair(sp, sv_default="SV.store", nosv_default="NOSV.store"):
        sp.add_argument("--nosv", default=nosv_default)
        sp.add_argument("--sv", default=sv_default)
        sp.add_argument("--frames", type=int, nargs=3, default=_DEFAULT_FRAMES)

    sp = sub.add_parser("heterogeneity", help="cluster/kinetics/PMF/MSM around the deletion")
    traj_pair(sp)
    sp.add_argument("--idx-left", dest="idx_left", type=int, default=722)
    sp.add_argument("--idx-right", dest="idx_right", type=int, default=727)
    sp.add_argument("--half-width", dest="half_width", type=int, default=20)
    sp.add_argument("--dt", type=float, default=1.0)
    sp.add_argument("--lag", type=int, default=10)
    sp.add_argument("--out", default="heterogeneity_summary.json")
    sp.set_defaults(func=stage_heterogeneity)

    sp = sub.add_parser("extra-metrics", help="end2end/orientation/voxel/contact kinetics/DCCM")
    traj_pair(sp)
    sp.add_argument("--idx-left", dest="idx_left", type=int, default=721)
    sp.add_argument("--idx-right", dest="idx_right", type=int, default=726)
    sp.add_argument("--tadA", type=int, nargs=2, default=[650, 722])
    sp.add_argument("--tadB", type=int, nargs=2, default=[727, 800])
    sp.add_argument("--r-contact", dest="r_contact", type=float, default=1.5)
    sp.add_argument("--out", default="extra_metrics_summary.json")
    sp.set_defaults(func=stage_extra_metrics)

    sp = sub.add_parser("rg-e2e", help="radius of gyration and end-to-end vs frame")
    traj_pair(sp)
    sp.add_argument("--bead-lo", dest="bead_lo", type=int, default=722)
    sp.add_argument("--bead-hi", dest="bead_hi", type=int, default=727)
    sp.add_argument("--stride", type=int, default=5000)
    sp.set_defaults(func=stage_rg_e2e)

    sp = sub.add_parser("sim-hic", help="in-silico Hi-C matrix from a trajectory")
    sp.add_argument("--store", default="NOSV.store")
    sp.add_argument("--frames", type=int, nargs=3, default=_DEFAULT_FRAMES)
    sp.add_argument("--bead-lo", dest="bead_lo", type=int, default=0)
    sp.add_argument("--bead-hi", dest="bead_hi", type=int, default=1000)
    sp.add_argument("--out", default="NOSV_chr8_sim_hic_matrix.txt")
    sp.set_defaults(func=stage_sim_hic)

    sp = sub.add_parser("md-insulation", help="contact-based insulation profile from trajectory")
    traj_pair(sp)
    sp.add_argument("--bead-lo", dest="bead_lo", type=int, default=700)
    sp.add_argument("--bead-hi", dest="bead_hi", type=int, default=751)
    sp.add_argument("--window", type=int, default=5)
    sp.add_argument("--cutoff", type=float, default=2.5)
    sp.add_argument("--out", default="contact_based_insulation_beads700_750.tsv")
    sp.set_defaults(func=stage_md_insulation)

    sp = sub.add_parser("local-hic", help="core/vicinity + left/right asymmetry from one pair of maps")
    sp.add_argument("--nosv", required=True)
    sp.add_argument("--sv", required=True)
    sp.add_argument("--nosv-seq", dest="nosv_seq", required=True)
    sp.add_argument("--sv-seq", dest="sv_seq", required=True)
    sp.add_argument("--out-prefix", dest="out_prefix", default="SV_NOSV_local_HiC")
    sp.add_argument("--sv-start", dest="sv_start", type=int, default=722)
    sp.add_argument("--sv-end", dest="sv_end", type=int, default=727)
    sp.add_argument("--vicinity", type=int, default=100)
    sp.add_argument("--asymmetry", type=int, default=100)
    sp.set_defaults(func=stage_local_hic)

    def matrix_common(sp):
        sp.add_argument("--base", default=".")
        sp.add_argument("--n-sims", dest="n_sims", type=int, default=40)

    sp = sub.add_parser("insulation-score", help="matrix insulation score pooled across sims")
    matrix_common(sp)
    sp.add_argument("--bead-lo", dest="bead_lo", type=int, default=700)
    sp.add_argument("--bead-hi", dest="bead_hi", type=int, default=751)
    sp.add_argument("--window", type=int, default=5)
    sp.add_argument("--sv-prefix", dest="sv_prefix", default="SV_chr8_sim_hic_matrix")
    sp.add_argument("--nosv-prefix", dest="nosv_prefix", default="NOSV_chr8_sim_hic_matrix")
    sp.set_defaults(func=stage_insulation_score)

    sp = sub.add_parser("gene-centered", help="gene-centred contacts to SV-region sets")
    matrix_common(sp)
    sp.add_argument("--ccres", default="ccres_cleaned.tsv")
    sp.set_defaults(func=stage_gene_centered)

    sp = sub.add_parser("vulnerability", help="rank genes by regulatory vulnerability score")
    matrix_common(sp)
    sp.add_argument("--genes", default="genes_cleaned.tsv")
    sp.add_argument("--ccres", default="ccres_cleaned.tsv")
    sp.set_defaults(func=stage_vulnerability)

    sp = sub.add_parser("local-buffer", help="local active-cCRE buffering of target genes")
    matrix_common(sp)
    sp.add_argument("--genes", default="genes_cleaned.tsv")
    sp.add_argument("--ccres", default="ccres_cleaned.tsv")
    sp.add_argument("--windows", type=int, nargs="+", default=[10, 20, 30])
    sp.set_defaults(func=stage_local_buffer)

    sp = sub.add_parser("reg-rewire", help="promoter/enhancer/gene contact rewiring")
    matrix_common(sp)
    sp.add_argument("--genes", default="genes_cleaned.tsv")
    sp.add_argument("--ccres", default="ccres_cleaned.tsv")
    sp.add_argument("--beads", default="bead_annotation.tsv")
    sp.set_defaults(func=stage_reg_rewire)

    sp = sub.add_parser("break-rewire", help="left-vs-right cross-breakpoint contacts by class")
    matrix_common(sp)
    sp.add_argument("--genes", default="genes_cleaned.tsv")
    sp.add_argument("--beads", default="bead_annotation.tsv")
    sp.set_defaults(func=stage_break_rewire)

    sp = sub.add_parser("direction-loss", help="direction-aware regulatory loss from deleted cCREs")
    sp.add_argument("--base", default=".")
    sp.add_argument("--genes", default="genes_cleaned.tsv")
    sp.add_argument("--ccres", default="ccres_cleaned.tsv")
    sp.add_argument("--beads", default="bead_annotation.tsv")
    sp.add_argument("--out-dir", dest="out_dir", default="direction_aware_regulatory_loss_results")
    sp.add_argument("--enhancer-split", dest="enhancer_split", action="store_true")
    sp.set_defaults(func=stage_direction_loss)

    sp = sub.add_parser("insulation-combine", help="pool per-folder insulation TSVs")
    matrix_common(sp)
    sp.add_argument("--infile", default="contact_based_insulation_beads700_750.tsv")
    sp.set_defaults(func=stage_insulation_combine)

    sp = sub.add_parser("radial-aggregate", help="average radial-dynamics curves across folders")
    sp.add_argument("--n-folders", dest="n_folders", type=int, default=39)
    sp.add_argument("--out-dir", dest="out_dir", default="FINAL_RESULTS")
    sp.add_argument("--files", nargs="+", default=["NOSV_Active.txt", "NOSV_Heterochromatin.txt",
                                                   "SV_Active.txt", "SV_Heterochromatin.txt"])
    sp.set_defaults(func=stage_radial_aggregate)

    sp = sub.add_parser("plot-heterogeneity", help="plots from one heterogeneity_summary.json")
    sp.add_argument("--json", default="heterogeneity_summary.json")
    sp.set_defaults(func=stage_plot_heterogeneity)

    sp = sub.add_parser("plot-het-aggregate", help="aggregate heterogeneity JSONs and plot")
    sp.add_argument("--base", default="./")
    sp.add_argument("--n-files", dest="n_files", type=int, default=39)
    sp.add_argument("--pattern", default="heterogeneity_summary_{}.json")
    sp.add_argument("--prefix", default="agg_")
    sp.set_defaults(func=stage_plot_het_aggregate)

    sp = sub.add_parser("plot-extra-metrics", help="aggregate extra_metrics JSONs and plot")
    sp.add_argument("--pattern", default="extra_metrics_summary*.json")
    sp.set_defaults(func=stage_plot_extra_metrics)

    p._stage_names = list(sub.choices.keys())
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list or not getattr(args, "stage", None):
        print("Available stages:\n  " + "\n  ".join(getattr(parser, "_stage_names", [])))
        return
    args.func(args)


if __name__ == "__main__":
    main()
