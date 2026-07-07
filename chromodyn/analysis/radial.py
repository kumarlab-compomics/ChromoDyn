"""Radial organisation of the chromosome relative to its centre / nucleus.

Compartment-resolved r/R histograms, per-type radial dynamics over time, and
the classic radial distribution probability g(r).
"""

from __future__ import annotations

import numpy as np


class RadialMixin:
    """Radial-coordinate descriptors, resolved by compartment / bead type."""

    def radial_profile_by_compartment(self, xyz, bead_types, R,
                                      compartments=("A1", "A2", "B1", "B2"),
                                      bins=60, center_mode="frame_mean",
                                      manual_center=(0.0, 0.0, 0.0), clip=True,
                                      out_prefix=None):
        """Histogram rho = r/R separately for each compartment label."""
        xyz = np.asarray(xyz, dtype=float)
        if xyz.ndim != 3 or xyz.shape[2] != 3:
            raise ValueError("xyz must be (T,N,3); got {0}".format(xyz.shape))

        T, N, _ = xyz.shape
        bead_types = np.asarray(bead_types, dtype=object)
        if bead_types.shape[0] != N:
            raise ValueError("bead_types length {0} must match xyz N {1}".format(
                bead_types.shape[0], N))

        if center_mode == "origin":
            centred = xyz
        elif center_mode == "manual":
            c = np.asarray(manual_center, dtype=float).reshape(1, 1, 3)
            centred = xyz - c
        elif center_mode == "frame_mean":
            centred = xyz - xyz.mean(axis=1, keepdims=True)
        elif center_mode == "global_mean":
            centred = xyz - xyz.mean(axis=(0, 1), keepdims=True)
        else:
            raise ValueError("center_mode must be origin, manual, frame_mean or global_mean")

        rho = np.sqrt((centred ** 2).sum(axis=2)) / float(R)

        edges = np.linspace(0.0, 1.0, int(bins) + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        width = edges[1] - edges[0]

        densities, summary = {}, {}
        for comp in compartments:
            mask = bead_types == comp
            vals = rho[:, mask].ravel()
            if vals.size == 0:
                densities[comp] = np.zeros_like(centers)
                summary[comp] = {"n_values": 0, "frac_rho_gt_1": 0.0}
                continue
            frac_gt1 = float(np.mean(vals > 1.0))
            if clip:
                vals = np.clip(vals, 0.0, 1.0)
            counts, _ = np.histogram(vals, bins=edges, density=False)
            densities[comp] = counts.astype(float) / (max(vals.size, 1) * width)
            summary[comp] = {"n_values": int(vals.size), "frac_rho_gt_1": frac_gt1}

        out = {"R": float(R), "bins": int(bins), "center_mode": center_mode,
               "manual_center": tuple(manual_center), "bin_left": edges[:-1],
               "bin_right": edges[1:], "bin_center": centers,
               "density": densities, "summary": summary}

        if out_prefix is not None:
            hist_path = "{0}_rho_compartments.tsv".format(out_prefix)
            header = ["bin_left", "bin_right", "bin_center"] + \
                     ["density_{0}".format(c) for c in compartments]
            with open(hist_path, "w") as w:
                w.write("\t".join(header) + "\n")
                for i in range(len(centers)):
                    row = [edges[i], edges[i + 1], centers[i]] + \
                          [densities[c][i] for c in compartments]
                    w.write("\t".join("{0:.6g}".format(x) for x in row) + "\n")
            summ_path = "{0}_rho_summary.tsv".format(out_prefix)
            with open(summ_path, "w") as w:
                w.write("compartment\tn_values\tfrac_rho_gt_1\n")
                for c in compartments:
                    w.write("{0}\t{1}\t{2:.6g}\n".format(
                        c, summary[c]["n_values"], summary[c]["frac_rho_gt_1"]))
        return out

    def radial_position_dynamics(self, xyz, types=None, type_groups=None, radius=None,
                                 ref="centroid", center=None, return_per_bead=False):
        """Mean r/R over time, aggregated by bead type or custom groups."""
        xyz = np.asarray(xyz)
        if xyz.ndim != 3 or xyz.shape[2] != 3:
            raise ValueError("xyz must have shape (n_frames, n_beads, 3). Got {0}".format(xyz.shape))

        n_frames, n_beads, _ = xyz.shape

        if types is None:
            if hasattr(self, "ChromSeq"):
                types = np.array(self.ChromSeq)
            else:
                raise ValueError("types is None and self.ChromSeq is unset; call load_store first.")
        else:
            types = np.array(types)
        if len(types) != n_beads:
            raise ValueError("types length ({0}) must match beads ({1}).".format(len(types), n_beads))

        if types.dtype.kind in ("U", "S", "O"):
            def _to_str(x):
                return x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x)
            types_str = np.array([_to_str(x) for x in types])
            codes = np.array([self.Type_conversion.get(t, self.Type_conversion.get("NA", -1))
                              for t in types_str], dtype=int)
        else:
            codes = types.astype(int)

        if type_groups is None:
            group_indices = {}
            for u in np.unique(codes):
                name = self.Type_conversionInv.get(int(u), str(int(u))) \
                    if hasattr(self, "Type_conversionInv") else str(int(u))
                group_indices[name] = np.where(codes == u)[0]
        else:
            group_indices = {}
            for gname, gtypes in type_groups.items():
                if gtypes is None:
                    continue
                arr = np.array(gtypes)
                if arr.dtype.kind in ("U", "S", "O"):
                    g_codes = []
                    for t in arr:
                        if isinstance(t, (bytes, np.bytes_)):
                            t = t.decode("utf-8")
                        t = str(t)
                        if t in self.Type_conversion:
                            g_codes.append(self.Type_conversion[t])
                        else:
                            try:
                                g_codes.append(int(t))
                            except Exception:  # noqa: BLE001
                                pass
                    g_codes = np.array(g_codes, dtype=int)
                else:
                    g_codes = arr.astype(int)
                group_indices[gname] = np.where(np.isin(codes, g_codes))[0]

        if ref.lower() == "centroid":
            centers = xyz.mean(axis=1)
        elif ref.lower() == "origin":
            centers = np.zeros((n_frames, 3), dtype=float)
        elif ref.lower() == "fixed":
            if center is None:
                raise ValueError("ref='fixed' requires center=(x,y,z).")
            centers = np.repeat(np.asarray(center, dtype=float).reshape(1, 3), n_frames, axis=0)
        else:
            raise ValueError("ref must be 'centroid', 'origin' or 'fixed'.")

        dists = np.linalg.norm(xyz - centers[:, None, :], axis=2)
        R = float(np.nanmax(dists)) if radius is None else float(radius)
        if R == 0.0:
            R = 1.0
        r_over_R = dists / R

        out = {"time": np.arange(n_frames), "radius": R,
               "group_mean": {}, "group_std": {}, "group_n": {},
               "group_indices": group_indices}
        for gname, idxs in group_indices.items():
            if idxs is None or len(idxs) == 0:
                out["group_mean"][gname] = np.full(n_frames, np.nan)
                out["group_std"][gname] = np.full(n_frames, np.nan)
                out["group_n"][gname] = 0
                continue
            vals = r_over_R[:, idxs]
            out["group_mean"][gname] = np.nanmean(vals, axis=1)
            out["group_std"][gname] = np.nanstd(vals, axis=1)
            out["group_n"][gname] = int(len(idxs))
        if return_per_bead:
            out["r_over_R"] = r_over_R
        return out

    def radial_distribution(self, xyz, beadSelection=None, radius=20.0, bins=200):
        """Radial distribution probability g(r) about the per-frame centroid."""
        def dist(a, b):
            return np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

        def shell_count(ref, pos, R, dr):
            g_r = np.zeros(int(R / dr))
            dd = np.array([dist(p, ref) for p in pos])
            radius_cursor = dr
            k = 0
            while radius_cursor <= R:
                for i in range(0, len(pos)):
                    if dd[i] >= radius_cursor and dd[i] < radius_cursor + dr:
                        g_r[k] += 1
                g_r[k] = g_r[k] / ((4 / 1) * np.pi * dr * radius_cursor ** 2)
                radius_cursor += dr
                k += 1
            return g_r

        R_nucleus = radius
        delta = R_nucleus / bins
        n_frames = 0
        g_rdf = np.zeros(bins)

        if beadSelection is None:
            beadSelection = np.arange(len(xyz[0]))

        for i in range(len(xyz)):
            frame = xyz[i]
            centroid = np.mean(frame, axis=0)[None, :][0]
            n_frames += 1
            g_rdf += shell_count(centroid, frame[beadSelection], R_nucleus, delta)

        rx = [r for r in np.arange(0, int(R_nucleus + delta), delta)]
        return rx, g_rdf / n_frames

    def radial_distance_by_type(self, xyz, types, type_groups, center_mode="com_all",
                                beadSelection=None, return_per_frame_counts=False):
        """Per-group radial distance r(t) (mean/std/sem) over frames."""
        xyz = np.asarray(xyz, dtype=float)
        if xyz.ndim != 3 or xyz.shape[-1] != 3:
            raise ValueError("xyz must have shape (n_frames, n_beads, 3)")

        n_frames, n_beads, _ = xyz.shape
        types = np.asarray(types)
        if types.shape[0] != n_beads:
            raise ValueError("types length ({0}) != n_beads ({1})".format(types.shape[0], n_beads))

        if beadSelection is None:
            include = np.ones(n_beads, dtype=bool)
        else:
            include = np.zeros(n_beads, dtype=bool)
            include[np.asarray(beadSelection, dtype=int)] = True

        if center_mode in ("com_all", "com_selected"):
            if center_mode == "com_selected" and beadSelection is None:
                raise ValueError("center_mode='com_selected' requires beadSelection")
            center = np.nanmean(xyz[:, include, :], axis=1)
        elif center_mode == "origin":
            center = np.zeros((n_frames, 3), dtype=float)
        else:
            raise ValueError("center_mode must be com_all, com_selected or origin")

        diff = xyz - center[:, None, :]
        r_all = np.sqrt(np.sum(diff * diff, axis=2))

        out = {"time": np.arange(n_frames, dtype=int),
               "group_mean": {}, "group_std": {}, "group_sem": {}}
        if return_per_frame_counts:
            out["group_n"] = {}

        for group, allowed in type_groups.items():
            mask = include & np.isin(types, list(set(allowed)))
            if not np.any(mask):
                out["group_mean"][group] = np.full(n_frames, np.nan)
                out["group_std"][group] = np.full(n_frames, np.nan)
                out["group_sem"][group] = np.full(n_frames, np.nan)
                if return_per_frame_counts:
                    out["group_n"][group] = np.zeros(n_frames, dtype=int)
                continue
            r_grp = r_all[:, mask]
            mean_t = np.nanmean(r_grp, axis=1)
            std_t = np.nanstd(r_grp, axis=1)
            n_t = np.sum(np.isfinite(r_grp), axis=1)
            out["group_mean"][group] = mean_t
            out["group_std"][group] = std_t
            out["group_sem"][group] = np.where(n_t > 0, std_t / np.sqrt(n_t), np.nan)
            if return_per_frame_counts:
                out["group_n"][group] = n_t.astype(int)
        return out
