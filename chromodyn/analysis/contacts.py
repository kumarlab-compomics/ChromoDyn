"""Contact-based observables.

In-silico Hi-C maps (global, between bead sets, and per compartment), an
insulation profile, voxel occupancy/overlap, the dynamical cross-correlation
matrix, and a family of contact-persistence (survival) statistics.

The contact kernel is the same soft tanh used in the energy model:
``P_ij = 0.5 * (1 + tanh(mu * (rc - r_ij)))``.
"""

from __future__ import annotations

import numpy as np


class ContactMixin:
    """Everything derived from pairwise distances / contacts."""

    # ------------------------------------------------------------------ #
    #  In-silico Hi-C
    # ------------------------------------------------------------------ #
    def simulated_hic(self, xyz, mu=3.22, rc=1.78):
        """Trajectory-averaged contact-probability matrix ``(N, N)``."""
        from scipy.spatial import distance

        def kernel(data):
            return 0.5 * (1.0 + np.tanh(mu * (rc - distance.cdist(data, data, "euclidean"))))

        size = len(xyz[0])
        total = np.zeros((size, size))
        count = 0
        for i in range(len(xyz)):
            total += kernel(xyz[i])
            count += 1
            if i % 500 == 0:
                print("Reading frame {0} of {1}".format(i, len(xyz)))
        return np.divide(total, count)

    def local_hic_between_sets(self, xyz, beads_A, beads_B, mu=3.22, rc=1.78, verbose=True):
        """Contact map restricted to the rectangle ``beads_A x beads_B``."""
        from scipy.spatial import distance

        xyz = np.asarray(xyz, dtype=float)
        beads_A = np.asarray(beads_A, dtype=int)
        beads_B = np.asarray(beads_B, dtype=int)
        if xyz.ndim != 3 or xyz.shape[2] != 3:
            raise ValueError("xyz must have shape (frames, beads, 3), got {0}".format(xyz.shape))

        n_frames, n_beads, _ = xyz.shape
        beads_A = beads_A[(beads_A >= 0) & (beads_A < n_beads)]
        beads_B = beads_B[(beads_B >= 0) & (beads_B < n_beads)]
        if len(beads_A) == 0 or len(beads_B) == 0:
            raise ValueError("bead set is empty after filtering valid indices.")

        H = np.zeros((len(beads_A), len(beads_B)), dtype=float)
        for t in range(n_frames):
            dmat = distance.cdist(xyz[t, beads_A, :], xyz[t, beads_B, :], "euclidean")
            H += 0.5 * (1.0 + np.tanh(mu * (rc - dmat)))
            if verbose and t % 500 == 0:
                print("Reading frame {0} of {1}".format(t, n_frames))
        return H / float(n_frames)

    def local_hic_per_compartment(self, xyz, compartments, mu=3.22, rc=1.78, verbose=True):
        """Pairwise contact maps between every pair of compartments."""
        from scipy.spatial import distance

        xyz = np.asarray(xyz, dtype=float)
        if xyz.ndim != 3 or xyz.shape[2] != 3:
            raise ValueError("xyz must have shape (frames, beads, 3).")
        n_frames, n_beads, _ = xyz.shape

        names = sorted(compartments.keys())
        H = {}
        for i, c1 in enumerate(names):
            beads1 = np.asarray(compartments[c1], dtype=int)
            beads1 = beads1[(beads1 >= 0) & (beads1 < n_beads)]
            if len(beads1) == 0:
                print("Warning: compartment '{0}' is empty after filtering.".format(c1))
                continue
            for j in range(i, len(names)):
                c2 = names[j]
                beads2 = np.asarray(compartments[c2], dtype=int)
                beads2 = beads2[(beads2 >= 0) & (beads2 < n_beads)]
                if len(beads2) == 0:
                    print("Warning: compartment '{0}' is empty after filtering.".format(c2))
                    continue
                if verbose and (i + j) % 2 == 0:
                    print("Calculating contact map between {0} and {1}".format(c1, c2))
                block = np.zeros((len(beads1), len(beads2)), dtype=float)
                for t in range(n_frames):
                    dmat = distance.cdist(xyz[t, beads1, :], xyz[t, beads2, :], "euclidean")
                    block += 0.5 * (1.0 + np.tanh(mu * (rc - dmat)))
                block /= float(n_frames)
                H[(c1, c2)] = block
                if c1 != c2:
                    H[(c2, c1)] = block.T
        return H

    def insulation_profile(self, xyz, beads=range(700, 751), window=5, contact_cutoff=2.5):
        """Contact-based insulation score per bead (mean/std/sem across frames)."""
        import pandas as pd

        xyz = np.asarray(xyz, dtype=float)
        if xyz.ndim != 3 or xyz.shape[2] != 3:
            raise ValueError("xyz must have shape (frames, beads, 3), got {0}".format(xyz.shape))

        n_frames, n_beads, _ = xyz.shape
        rows = []
        for bead in beads:
            upstream = np.arange(bead - window, bead, dtype=int)
            downstream = np.arange(bead, bead + window, dtype=int)
            upstream = upstream[(upstream >= 0) & (upstream < n_beads)]
            downstream = downstream[(downstream >= 0) & (downstream < n_beads)]
            if upstream.size == 0 or downstream.size == 0:
                rows.append({"bead": int(bead), "insulation_mean": np.nan,
                             "insulation_std": np.nan, "insulation_sem": np.nan,
                             "n_frames": int(n_frames)})
                continue
            scores = np.zeros(n_frames, dtype=float)
            for t in range(n_frames):
                U = xyz[t, upstream, :]
                D = xyz[t, downstream, :]
                dist = np.linalg.norm(U[:, None, :] - D[None, :, :], axis=2)
                scores[t] = np.mean(dist < contact_cutoff)
            rows.append({"bead": int(bead),
                         "insulation_mean": float(np.nanmean(scores)),
                         "insulation_std": float(np.nanstd(scores, ddof=1)),
                         "insulation_sem": float(np.nanstd(scores, ddof=1) / np.sqrt(n_frames)),
                         "n_frames": int(n_frames)})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    #  Dynamical cross-correlation
    # ------------------------------------------------------------------ #
    def cross_correlation_matrix(self, xyz, selection=None):
        """Normalised dynamical cross-correlation of bead displacements."""
        coords = np.asarray(xyz, float)
        if selection is None:
            selection = np.arange(coords.shape[1])
        sel = np.asarray(selection, int)
        X = coords[:, sel, :]
        U = X - X.mean(axis=0, keepdims=True)

        u2 = np.sum(U * U, axis=2)
        denom = np.sqrt(np.outer(u2.sum(axis=0), u2.sum(axis=0))) + 1e-12
        numer = np.tensordot(np.transpose(U, (1, 2, 0)),
                             np.transpose(U, (0, 2, 1)), axes=([1, 2], [1, 0]))
        C = numer / denom
        np.fill_diagonal(C, 1.0)
        return C

    # ------------------------------------------------------------------ #
    #  Contact time series and survival
    # ------------------------------------------------------------------ #
    def _binary_contacts(self, xyz, pairs, r_contact):
        xyz = np.asarray(xyz)
        T = xyz.shape[0]
        C = np.zeros((T, len(pairs)), dtype=bool)
        for p, (i, j) in enumerate(pairs):
            rij = np.linalg.norm(xyz[:, i, :] - xyz[:, j, :], axis=1)
            C[:, p] = rij < r_contact
        return C

    def contact_autocorrelation(self, xyz, pairs, r_contact, max_lag=None):
        """Average contact autocorrelation C(tau) over given pairs."""
        C = self._binary_contacts(xyz, pairs, r_contact).astype(float)
        T, _ = C.shape
        if max_lag is None:
            max_lag = T // 2
        ac = []
        for lag in range(max_lag + 1):
            ac.append((C[:T - lag, :] * C[lag:, :]).mean())
        ac = np.asarray(ac)
        below = np.where(ac <= 0.5 * ac[0])[0]
        tau_half = float(below[0]) if len(below) else np.nan
        return np.arange(max_lag + 1), ac, tau_half

    def _true_run_lengths(self, x):
        x = np.asarray(x, dtype=bool)
        if x.size == 0:
            return []
        pads = np.r_[False, x, False]
        edges = np.diff(pads.astype(int))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        return (ends - starts).tolist()

    def contact_dwell_and_wait(self, xyz, pairs, r_contact):
        """Per-pair contact lifetime and inter-contact waiting time distributions."""
        C = self._binary_contacts(xyz, pairs, r_contact)
        lifetimes, waits = [], []
        for p in range(C.shape[1]):
            cp = C[:, p]
            lifetimes.append(np.array(self._true_run_lengths(cp), float))
            waits.append(np.array(self._true_run_lengths(~cp), float))
        all_life = np.concatenate([a for a in lifetimes if a.size > 0]) if lifetimes else np.array([])
        all_wait = np.concatenate([a for a in waits if a.size > 0]) if waits else np.array([])
        return {"lifetimes": lifetimes, "waits": waits,
                "mean_lifetime": float(np.nanmean(all_life)) if all_life.size else np.nan,
                "mean_wait": float(np.nanmean(all_wait)) if all_wait.size else np.nan}

    @staticmethod
    def _runs_from_binary(binary_series):
        x = np.asarray(binary_series, dtype=np.int8)
        if x.size == 0:
            return []
        padded = np.concatenate(([0], x, [0]))
        changes = np.diff(padded)
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]
        return (ends - starts).astype(int).tolist()

    @staticmethod
    def _survival_curve(dwell_lengths):
        d = np.asarray(dwell_lengths, dtype=int)
        d = d[d > 0]
        if d.size == 0:
            return np.array([], dtype=int), np.array([], dtype=float)
        Lmax = int(d.max())
        L = np.arange(1, Lmax + 1, dtype=int)
        S = np.array([(d >= l).mean() for l in L], dtype=float)
        return L, S

    def contact_survival_from_frames(self, xyz, anchors, targets=None, rc=1.5,
                                     contact_mode="any", targets_mode="all_except_anchors",
                                     dt_per_frame=1.0, min_dwell_frames=1):
        """Contact dwell-length survival curve for a set of anchor beads."""
        xyz = np.asarray(xyz, dtype=float)
        if xyz.ndim != 3 or xyz.shape[2] != 3:
            raise ValueError("xyz must have shape (T, N, 3)")

        T, N, _ = xyz.shape
        anchors = np.asarray(anchors, dtype=int)
        anchors = anchors[(anchors >= 0) & (anchors < N)]
        if anchors.size == 0:
            return {"L_frames": np.array([], dtype=int), "S": np.array([], dtype=float),
                    "L_time": np.array([], dtype=float), "S_time": np.array([], dtype=float),
                    "dwell_lengths_frames": [], "n_events": 0, "rc": float(rc),
                    "contact_mode": str(contact_mode), "targets_mode": str(targets_mode)}

        if targets is None:
            if targets_mode == "all_except_anchors":
                mask = np.ones(N, dtype=bool)
                mask[anchors] = False
                targets = np.where(mask)[0]
            elif targets_mode == "all":
                targets = np.arange(N, dtype=int)
            elif targets_mode == "within_anchors":
                targets = anchors.copy()
            else:
                raise ValueError("targets_mode must be all_except_anchors, all or within_anchors")
        else:
            targets = np.asarray(targets, dtype=int)
            targets = targets[(targets >= 0) & (targets < N)]
            if targets.size == 0:
                raise ValueError("targets is empty after bounds filtering")

        if contact_mode not in {"any", "pair"}:
            raise ValueError('contact_mode must be "any" or "pair"')

        def dist_to_targets(i, tgt):
            diff = xyz[:, i, None, :] - xyz[:, tgt, :]
            return np.sqrt(np.sum(diff * diff, axis=2))

        dwell_all = []
        if contact_mode == "any":
            for i in anchors:
                tset = targets[targets != i] if targets_mode == "within_anchors" else targets
                if tset.size == 0:
                    continue
                contact_any = (dist_to_targets(int(i), tset) <= rc).any(axis=1).astype(np.int8)
                d = self._runs_from_binary(contact_any)
                if min_dwell_frames > 1:
                    d = [x for x in d if x >= min_dwell_frames]
                dwell_all.extend(d)
        else:
            if targets_mode == "within_anchors":
                roi = np.unique(targets)
                for a in range(len(roi)):
                    i = int(roi[a])
                    for b in range(a + 1, len(roi)):
                        j = int(roi[b])
                        diff = xyz[:, i, :] - xyz[:, j, :]
                        contact = (np.sqrt(np.sum(diff * diff, axis=1)) <= rc).astype(np.int8)
                        d = self._runs_from_binary(contact)
                        if min_dwell_frames > 1:
                            d = [x for x in d if x >= min_dwell_frames]
                        dwell_all.extend(d)
            else:
                for i in anchors:
                    contact = (dist_to_targets(int(i), targets) <= rc).astype(np.int8)
                    for k in range(contact.shape[1]):
                        d = self._runs_from_binary(contact[:, k])
                        if min_dwell_frames > 1:
                            d = [x for x in d if x >= min_dwell_frames]
                        dwell_all.extend(d)

        L, S = self._survival_curve(dwell_all)
        out = {"L_frames": L, "S": S, "dwell_lengths_frames": dwell_all,
               "n_events": int(len(dwell_all)), "rc": float(rc),
               "contact_mode": str(contact_mode), "targets_mode": str(targets_mode)}
        if dt_per_frame is None:
            out["L_time"] = np.array([], dtype=float)
            out["S_time"] = np.array([], dtype=float)
        else:
            out["L_time"] = L.astype(float) * float(dt_per_frame)
            out["S_time"] = S.copy()
        return out

    def contact_survival(self, filename, frames=(1, None, 1), anchors=None, targets=None,
                         rc=1.5, contact_mode="any", targets_mode="all_except_anchors",
                         dt_per_frame=1.0, min_dwell_frames=1, XYZ=(0, 1, 2)):
        """Convenience wrapper: load frames from a file, then compute survival."""
        if anchors is None:
            raise ValueError("anchors must be provided (e.g., ROI bead indices)")
        xyz = self.read_frames(filename, frames=frames, beadSelection=None, XYZ=XYZ)
        return self.contact_survival_from_frames(
            xyz=xyz, anchors=anchors, targets=targets, rc=rc, contact_mode=contact_mode,
            targets_mode=targets_mode, dt_per_frame=dt_per_frame, min_dwell_frames=min_dwell_frames)

    def contact_survival_by_compartment(self, filename, frames=(1, None, 1), anchors=None,
                                        targets=None, rc=1.5, contact_mode="any",
                                        targets_mode="all_except_anchors", dt_per_frame=1.0,
                                        min_dwell_frames=1, XYZ=(0, 1, 2)):
        """Same as :meth:`contact_survival` but split by A / B anchor compartment."""
        if anchors is None:
            raise ValueError("anchors must be provided")

        self.load_store(filename)
        xyz = self.read_frames(filename, frames=frames, beadSelection=None, XYZ=XYZ)

        types = np.asarray(self.ChromSeq, dtype=int)
        anchors = np.asarray(anchors, dtype=int)
        anchors = anchors[(anchors >= 0) & (anchors < xyz.shape[1])]

        A_codes = [self.Type_conversion["A1"], self.Type_conversion["A2"]]
        B_codes = [self.Type_conversion["B1"], self.Type_conversion["B2"], self.Type_conversion["B3"]]
        A_beads = np.where(np.isin(types, A_codes))[0]
        B_beads = np.where(np.isin(types, B_codes))[0]
        anchor_groups = {"A": np.intersect1d(anchors, A_beads),
                         "B": np.intersect1d(anchors, B_beads)}

        print("Total anchors:", len(anchors))
        print("A anchors:", len(anchor_groups["A"]))
        print("B anchors:", len(anchor_groups["B"]))

        blank = {"L_frames": np.array([], dtype=int), "S": np.array([], dtype=float),
                 "L_time": np.array([], dtype=float), "S_time": np.array([], dtype=float),
                 "dwell_lengths_frames": [], "n_events": 0, "n_anchors": 0,
                 "q50_frames": np.nan, "q90_frames": np.nan, "q95_frames": np.nan,
                 "q99_frames": np.nan, "tail_amp_q90_q50": np.nan, "tail_amp_q95_q50": np.nan,
                 "tail_amp_q99_q50": np.nan, "S_ge_5": np.nan, "S_ge_10": np.nan, "S_ge_20": np.nan}

        out = {}
        for name, comp_anchors in anchor_groups.items():
            if len(comp_anchors) == 0:
                print("WARNING: no {0} anchors found".format(name))
                out[name] = dict(blank)
                continue
            res = self.contact_survival_from_frames(
                xyz=xyz, anchors=comp_anchors, targets=targets, rc=rc, contact_mode=contact_mode,
                targets_mode=targets_mode, dt_per_frame=dt_per_frame, min_dwell_frames=min_dwell_frames)
            dwell = np.asarray(res["dwell_lengths_frames"], dtype=float)
            if dwell.size > 0:
                q50, q90, q95, q99 = (float(np.percentile(dwell, q)) for q in (50, 90, 95, 99))
                res.update(q50_frames=q50, q90_frames=q90, q95_frames=q95, q99_frames=q99,
                           tail_amp_q90_q50=q90 / q50 if q50 > 0 else np.nan,
                           tail_amp_q95_q50=q95 / q50 if q50 > 0 else np.nan,
                           tail_amp_q99_q50=q99 / q50 if q50 > 0 else np.nan,
                           S_ge_5=float(np.mean(dwell >= 5)), S_ge_10=float(np.mean(dwell >= 10)),
                           S_ge_20=float(np.mean(dwell >= 20)))
            else:
                res.update({k: np.nan for k in (
                    "q50_frames", "q90_frames", "q95_frames", "q99_frames",
                    "tail_amp_q90_q50", "tail_amp_q95_q50", "tail_amp_q99_q50",
                    "S_ge_5", "S_ge_10", "S_ge_20")})
            res["n_anchors"] = int(len(comp_anchors))
            out[name] = res
        return out

    # ------------------------------------------------------------------ #
    #  Voxel occupancy
    # ------------------------------------------------------------------ #
    def voxel_occupancy(self, xyz, selection=None, box=None, nbins=32):
        """3D occupancy histogram (normalised to sum 1) for a bead selection."""
        coords = np.asarray(xyz)
        if selection is None:
            selection = np.arange(coords.shape[1])
        pts = coords[:, selection, :].reshape(-1, 3)

        if box is None:
            mn = np.nanmin(pts, axis=0)
            mx = np.nanmax(pts, axis=0)
            span = mx - mn
            mn = mn - 0.05 * span
            mx = mx + 0.05 * span
            box = np.vstack([mn, mx]).T

        bins = (nbins, nbins, nbins) if np.isscalar(nbins) else tuple(nbins)
        H, edges = np.histogramdd(pts, bins=bins,
                                  range=[(box[0, 0], box[0, 1]),
                                         (box[1, 0], box[1, 1]),
                                         (box[2, 0], box[2, 1])])
        H = H.astype(float)
        H /= H.sum() + 1e-12
        return H, edges

    def voxel_overlap(self, H_A, H_B, threshold=0.0):
        """Jaccard-like and dot-product overlap between two occupancy maps."""
        A = H_A.copy()
        B = H_B.copy()
        if threshold > 0:
            A[A < threshold] = 0.0
            B[B < threshold] = 0.0
        J = np.minimum(A, B).sum() / (np.maximum(A, B).sum() + 1e-12)
        return float(J), float((A * B).sum())
