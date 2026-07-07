"""Region-of-interest (ROI) observables for MSM / PMF pipelines.

A family of per-region analyses: compartment order parameters in a window,
C-domain contact partitioning, mosaic A/B/C mixing, TAD compaction, and
boundary insulation — each returning per-frame series plus state summaries.
"""

from __future__ import annotations

from collections import Counter

import numpy as np


class RegionMixin:
    """Per-ROI compaction / compartment / boundary order parameters."""

    # ------------------------------------------------------------------ #
    #  Small per-frame helpers
    # ------------------------------------------------------------------ #
    def _roi_gyration(self, coords):
        r = np.asarray(coords, dtype=float)
        diff = r - r.mean(axis=0)
        return float(np.sqrt((diff ** 2).sum(axis=1).mean()))

    def _roi_pair_distance(self, coords, i, j):
        r = np.asarray(coords, dtype=float)
        return float(np.sqrt(((r[j] - r[i]) ** 2).sum()))

    def _q_comp_phi_ab(self, coords, super_states, contact_cutoff=2.0):
        """phi_AB-style compartment order parameter for one frame."""
        r = np.asarray(coords, dtype=float)
        n = r.shape[0]
        if n < 2:
            return float("nan")

        s = np.zeros(n, dtype=int)
        for i, lab in enumerate(super_states):
            s[i] = +1 if lab == "A" else (-1 if lab == "B" else 0)
        if np.all(s == 0):
            return float("nan")

        diff = r[:, None, :] - r[None, :, :]
        d2 = (diff ** 2).sum(axis=-1)
        iu, ju = np.triu_indices(n, k=1)
        contact = (d2 < float(contact_cutoff) ** 2)[iu, ju]
        if not np.any(contact):
            return float("nan")

        si, sj = s[iu], s[ju]
        ab = (si != 0) & (sj != 0) & contact
        if not np.any(ab):
            return float("nan")
        prod = si[ab] * sj[ab]
        same = (prod > 0).sum()
        mixed = (prod < 0).sum()
        denom = float(same + mixed)
        return float((same - mixed) / denom) if denom > 0 else float("nan")

    # ------------------------------------------------------------------ #
    #  ROI1: compartment / compaction observables read straight from a store
    # ------------------------------------------------------------------ #
    def roi1_md_observables(self, store_path, super_states_full=None, roi_start=1400,
                            roi_end=2000, frame_stride=1, contact_cutoff=2.0,
                            q_comp_mode="phi_ab", msm_q_threshold=0.2,
                            c_fraction_threshold=0.4):
        """Per-frame q_comp / loop distance / Rg / MSM state for an ROI."""
        R_all = np.asarray(self.read_frames(store_path), dtype=float)
        n_frames_total, n_beads_total, _ = R_all.shape
        R_all = R_all[::frame_stride, :, :]
        n_frames_used = R_all.shape[0]

        R_roi = R_all[:, roi_start:roi_end, :]
        n_beads_roi = R_roi.shape[1]
        loop_i, loop_j = 0, n_beads_roi - 1

        if super_states_full is not None:
            roi_super = list(super_states_full)[roi_start:roi_end]
        else:
            roi_super = None

        if roi_super is not None and len(roi_super) == n_beads_roi:
            nC = sum(1 for s in roi_super if s == "C")
            fracC = nC / float(n_beads_roi) if n_beads_roi > 0 else 0.0
        else:
            fracC = 0.0

        Rg_series, loop_series, q_series, msm_states = [], [], [], []
        for t in range(n_frames_used):
            coords = R_roi[t, :, :]
            Rg_series.append(self._roi_gyration(coords))
            loop_series.append(self._roi_pair_distance(coords, loop_i, loop_j))
            if roi_super is not None and q_comp_mode == "phi_ab":
                qc = self._q_comp_phi_ab(coords, roi_super, contact_cutoff=contact_cutoff)
            else:
                qc = float("nan")
            q_series.append(qc)

            if np.isnan(qc):
                state = "Mixed"
            elif fracC >= c_fraction_threshold:
                state = "C-like"
            elif qc >= msm_q_threshold:
                state = "A-like"
            elif qc <= -msm_q_threshold:
                state = "B-like"
            else:
                state = "Mixed"
            msm_states.append(state)

        Rg_arr = np.asarray(Rg_series, float)
        loop_arr = np.asarray(loop_series, float)
        qc_arr = np.asarray(q_series, float)

        def nanmean(x):
            x = np.asarray(x, float)
            mask = np.isfinite(x)
            return float(x[mask].mean()) if np.any(mask) else float("nan")

        def nanstd(x):
            x = np.asarray(x, float)
            mask = np.isfinite(x)
            return float(x[mask].std(ddof=1)) if np.sum(mask) > 1 else float("nan")

        cnt = Counter(msm_states)
        total = float(len(msm_states)) if msm_states else 1.0
        fractions = {st: cnt.get(st, 0) / total for st in ["A-like", "B-like", "C-like", "Mixed"]}

        return {"store_path": str(store_path), "roi_name": "ROI1_35_50Mb",
                "roi_start": int(roi_start), "roi_end": int(roi_end),
                "n_beads_roi": int(n_beads_roi), "n_beads_total": int(n_beads_total),
                "n_frames_total": int(n_frames_total), "n_frames_used": int(n_frames_used),
                "frame_stride": int(frame_stride), "contact_cutoff": float(contact_cutoff),
                "loop_ends_roi": [int(loop_i), int(loop_j)],
                "Rg": [float(v) for v in Rg_series],
                "loop_distance": [float(v) for v in loop_series],
                "q_comp": [float(v) if np.isfinite(v) else None for v in qc_arr],
                "msm_state": list(msm_states),
                "summary": {"Rg_mean": nanmean(Rg_arr), "Rg_std": nanstd(Rg_arr),
                            "loop_distance_mean": nanmean(loop_arr),
                            "loop_distance_std": nanstd(loop_arr),
                            "q_comp_mean": nanmean(qc_arr), "q_comp_std": nanstd(qc_arr),
                            "state_fractions": fractions}}

    # ------------------------------------------------------------------ #
    #  ROI2: C-domain contact partitioning
    # ------------------------------------------------------------------ #
    def c_contact_fractions(self, coords_block, epi_block, roi_local_indices, cutoff=2.0):
        """C-C / C-A / C-B contact counts and fractions per frame for a C island."""
        coords_block = np.asarray(coords_block, dtype=float)
        if coords_block.ndim != 3:
            raise ValueError("coords_block must be (n_frames, n_beads, 3), got {0}".format(
                coords_block.shape))
        n_frames, n_block, _ = coords_block.shape

        epi_block = np.asarray(epi_block)
        roi = np.asarray(roi_local_indices, dtype=int)
        roi = roi[(roi >= 0) & (roi < n_block)]
        if roi.size == 0:
            raise ValueError("No ROI beads fall inside block (n_block={0}).".format(n_block))

        is_A = np.array([s in ("A1", "A2") for s in epi_block], dtype=bool)[:n_block]
        is_B = np.array([s in ("B1", "B2") for s in epi_block], dtype=bool)[:n_block]
        is_C = np.array([s == "C" for s in epi_block], dtype=bool)[:n_block]

        roi_mask = np.zeros(n_block, dtype=bool)
        roi_mask[roi] = True
        non_roi = np.where(~roi_mask)[0]

        n_CC = np.zeros(n_frames, dtype=float)
        n_CA = np.zeros(n_frames, dtype=float)
        n_CB = np.zeros(n_frames, dtype=float)
        eps = 1e-12

        for t in range(n_frames):
            block = coords_block[t]
            xyz_roi = block[roi]
            xyz_non = block[non_roi]
            if xyz_roi.shape[0] > 1:
                d_rr = np.linalg.norm(xyz_roi[:, None, :] - xyz_roi[None, :, :], axis=-1)
                internal = float(np.triu(d_rr < cutoff, k=1).sum())
            else:
                internal = 0.0
            if xyz_non.shape[0] > 0:
                d_rn = np.linalg.norm(xyz_roi[:, None, :] - xyz_non[None, :, :], axis=-1)
                rn = d_rn < cutoff
                external = float((rn & is_C[non_roi]).sum())
                n_CA[t] = float((rn & is_A[non_roi]).sum())
                n_CB[t] = float((rn & is_B[non_roi]).sum())
            else:
                external = 0.0
            n_CC[t] = internal + external

        n_total = n_CC + n_CA + n_CB + eps
        qC = (n_CC - (n_CA + n_CB)) / (n_total + eps)
        return {"qC": qC, "n_CC": n_CC, "n_CA": n_CA, "n_CB": n_CB,
                "f_CC": n_CC / n_total, "f_CA": n_CA / n_total, "f_CB": n_CB / n_total}

    # ------------------------------------------------------------------ #
    #  ROI3: mosaic A/B/C mixing
    # ------------------------------------------------------------------ #
    def mosaic_order_parameters(self, coords_block, epi_block, roi_local_indices, cutoff=2.0):
        """Compartment (q_comp) and mixing (q_mix) order parameters per frame."""
        coords_block = np.asarray(coords_block, dtype=float)
        if coords_block.ndim != 3:
            raise ValueError("coords_block must be (n_frames, n_beads, 3), got {0}".format(
                coords_block.shape))
        n_frames, n_block, _ = coords_block.shape

        epi_clean = []
        for s in epi_block:
            epi_clean.append(s.decode().strip() if isinstance(s, bytes) else str(s).strip())
        epi_clean = np.array(epi_clean, dtype=object)

        roi = np.asarray(roi_local_indices, dtype=int)
        roi = roi[(roi >= 0) & (roi < n_block)]
        if roi.size == 0:
            raise ValueError("No ROI beads fall inside block (n_block={0}).".format(n_block))

        def coarse(label):
            if label in ("A1", "A2"):
                return "A"
            if label in ("B1", "B2"):
                return "B"
            if label == "C":
                return "C"
            return "NA"

        coarse_roi = np.array([coarse(s) for s in epi_clean], dtype=object)[roi]

        q_comp = np.zeros(n_frames, dtype=float)
        q_mix = np.zeros(n_frames, dtype=float)
        f_AA = np.zeros(n_frames, dtype=float)
        f_BB = np.zeros(n_frames, dtype=float)
        f_CC = np.zeros(n_frames, dtype=float)
        f_mixed = np.zeros(n_frames, dtype=float)
        eps = 1e-12

        for t in range(n_frames):
            xyz_roi = coords_block[t][roi]
            if xyz_roi.shape[0] < 2:
                continue
            dist = np.linalg.norm(xyz_roi[:, None, :] - xyz_roi[None, :, :], axis=-1)
            contact = np.triu(dist < cutoff, k=1)
            if not contact.any():
                continue
            ii, jj = np.where(contact)
            s_i, s_j = coarse_roi[ii], coarse_roi[jj]

            N_AA = N_BB = N_CC = N_AB = N_AC = N_BC = 0
            for si, sj in zip(s_i, s_j):
                if si == "NA" or sj == "NA":
                    continue
                if si == sj:
                    if si == "A":
                        N_AA += 1
                    elif si == "B":
                        N_BB += 1
                    elif si == "C":
                        N_CC += 1
                else:
                    pair = {si, sj}
                    if pair == {"A", "B"}:
                        N_AB += 1
                    elif pair == {"A", "C"}:
                        N_AC += 1
                    elif pair == {"B", "C"}:
                        N_BC += 1

            N_same = N_AA + N_BB + N_CC
            N_mixed = N_AB + N_AC + N_BC
            N_total = N_same + N_mixed + eps
            f_AA[t], f_BB[t], f_CC[t] = N_AA / N_total, N_BB / N_total, N_CC / N_total
            f_mixed[t] = N_mixed / N_total
            q_mix[t] = N_mixed / N_total
            denom_AB = (N_AA + N_BB) + N_AB + eps
            q_comp[t] = 0.0 if denom_AB <= eps else ((N_AA + N_BB) - N_AB) / denom_AB

        return {"q_comp": q_comp, "q_mix": q_mix, "f_AA": f_AA, "f_BB": f_BB,
                "f_CC": f_CC, "f_mixed": f_mixed}

    # ------------------------------------------------------------------ #
    #  ROI4: TAD compaction
    # ------------------------------------------------------------------ #
    def tad_compaction(self, xyz_roi):
        """End-to-end / Rg per frame plus compact-vs-relaxed state series."""
        xyz_roi = np.asarray(xyz_roi, float)
        if xyz_roi.ndim != 3 or xyz_roi.shape[0] == 0:
            return {"q_loop": [], "Rg": [], "state_series": [],
                    "dwell_compact": [], "dwell_relaxed": [], "summary": {}}

        q_loop, Rg = [], []
        for frame in xyz_roi:
            q_loop.append(float(np.linalg.norm(frame[-1] - frame[0])))
            com = frame.mean(axis=0)
            Rg.append(float(np.sqrt(np.mean(np.sum((frame - com) ** 2, axis=1)))))

        Rg_arr = np.asarray(Rg, float)
        Rg_thresh = float(np.median(Rg_arr))
        states = ["compact" if r <= Rg_thresh else "relaxed" for r in Rg_arr]

        def dwell(states_list):
            comp, relax = [], []
            if not states_list:
                return comp, relax
            cur, length = states_list[0], 1
            for s in states_list[1:]:
                if s == cur:
                    length += 1
                else:
                    (comp if cur == "compact" else relax).append(length)
                    cur, length = s, 1
            (comp if cur == "compact" else relax).append(length)
            return comp, relax

        dwell_compact, dwell_relaxed = dwell(states)

        def stats(arr):
            arr = np.asarray(arr, float)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                return None, None
            if arr.size == 1:
                return float(arr[0]), 0.0
            return float(arr.mean()), float(arr.std(ddof=1))

        q_mean, q_std = stats(np.asarray(q_loop, float))
        rg_mean, rg_std = stats(Rg_arr)
        mean_dwell_compact, _ = stats(dwell_compact)
        mean_dwell_relaxed, _ = stats(dwell_relaxed)

        return {"q_loop": q_loop, "Rg": Rg, "state_series": states,
                "dwell_compact": dwell_compact, "dwell_relaxed": dwell_relaxed,
                "summary": {"q_loop_mean": q_mean, "q_loop_std": q_std,
                            "Rg_mean": rg_mean, "Rg_std": rg_std, "Rg_threshold": Rg_thresh,
                            "frac_compact": float(states.count("compact") / len(states)),
                            "frac_relaxed": float(states.count("relaxed") / len(states)),
                            "mean_dwell_compact": mean_dwell_compact,
                            "mean_dwell_relaxed": mean_dwell_relaxed}}

    # ------------------------------------------------------------------ #
    #  ROI5: boundary insulation
    # ------------------------------------------------------------------ #
    def boundary_insulation(self, xyz_roi, boundary_local_index, window_size=20, cutoff=2.0):
        """Cross-boundary contact fraction and insulated/partial/fused states."""
        xyz_roi = np.asarray(xyz_roi, float)
        if xyz_roi.ndim != 3 or xyz_roi.shape[0] == 0:
            return {"q_boundary": [], "state_series": [], "dwell_insulated": [],
                    "dwell_partial": [], "dwell_fused": [], "summary": {}}

        n_frames, n_roi, _ = xyz_roi.shape
        b = int(boundary_local_index)
        left_idx = np.arange(max(b - window_size, 0), max(b, 0), dtype=int)
        right_idx = np.arange(min(b, n_roi - 1), min(b + window_size, n_roi), dtype=int)
        if left_idx.size == 0 or right_idx.size == 0:
            raise ValueError("Boundary window too small for ROI size.")

        q_boundary = []
        for t in range(n_frames):
            coords = xyz_roi[t]
            xl, xr = coords[left_idx], coords[right_idx]
            if xl.shape[0] > 1:
                d_ll = np.linalg.norm(xl[:, None, :] - xl[None, :, :], axis=-1)
                N_LL = float(np.triu(d_ll < cutoff, k=1).sum())
            else:
                N_LL = 0.0
            if xr.shape[0] > 1:
                d_rr = np.linalg.norm(xr[:, None, :] - xr[None, :, :], axis=-1)
                N_RR = float(np.triu(d_rr < cutoff, k=1).sum())
            else:
                N_RR = 0.0
            d_lr = np.linalg.norm(xl[:, None, :] - xr[None, :, :], axis=-1)
            N_LR = float((d_lr < cutoff).sum())
            denom = N_LL + N_RR + N_LR
            q_boundary.append(0.0 if denom <= 0 else N_LR / denom)

        q_arr = np.asarray(q_boundary, float)
        q_valid = q_arr[np.isfinite(q_arr)]
        if q_valid.size == 0:
            return {"q_boundary": q_boundary, "state_series": [], "dwell_insulated": [],
                    "dwell_partial": [], "dwell_fused": [], "summary": {}}

        q_low = float(np.quantile(q_valid, 1.0 / 3.0))
        q_high = float(np.quantile(q_valid, 2.0 / 3.0))
        states = ["insulated" if q <= q_low else ("fused" if q >= q_high else "partial")
                  for q in q_arr]

        def dwell(states_list, label):
            runs = []
            if not states_list:
                return runs
            cur, length = states_list[0], 1
            for s in states_list[1:]:
                if s == cur:
                    length += 1
                else:
                    if cur == label:
                        runs.append(length)
                    cur, length = s, 1
            if cur == label:
                runs.append(length)
            return runs

        dwell_ins = dwell(states, "insulated")
        dwell_par = dwell(states, "partial")
        dwell_fus = dwell(states, "fused")

        def stats(arr):
            arr = np.asarray(arr, float)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                return None, None
            if arr.size == 1:
                return float(arr[0]), 0.0
            return float(arr.mean()), float(arr.std(ddof=1))

        q_mean, q_std = stats(q_arr)
        n_tot = len(states)
        mean_ins, _ = stats(dwell_ins)
        mean_par, _ = stats(dwell_par)
        mean_fus, _ = stats(dwell_fus)

        return {"q_boundary": q_boundary, "state_series": states,
                "dwell_insulated": dwell_ins, "dwell_partial": dwell_par,
                "dwell_fused": dwell_fus,
                "summary": {"q_boundary_mean": q_mean, "q_boundary_std": q_std,
                            "q_boundary_low": q_low, "q_boundary_high": q_high,
                            "frac_insulated": states.count("insulated") / n_tot,
                            "frac_partial": states.count("partial") / n_tot,
                            "frac_fused": states.count("fused") / n_tot,
                            "mean_dwell_insulated": mean_ins,
                            "mean_dwell_partial": mean_par,
                            "mean_dwell_fused": mean_fus}}
