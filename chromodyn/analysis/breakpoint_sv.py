"""Structural-variant / breakpoint-centric order parameters.

Tools for studying a deletion or fusion junction: local distance features,
domain radii of gyration, cross-boundary contact, voxel overlap, velocity
correlation, a composite fusion index S(t), and survival/hazard helpers for the
resulting state labels.
"""

from __future__ import annotations

import numpy as np


class SVMixin:
    """Breakpoint-localised structural observables."""

    # ------------------------------------------------------------------ #
    #  Small numeric helpers
    # ------------------------------------------------------------------ #
    def _pdist_blocks(self, A, B):
        diff = A[:, None, :] - B[None, :, :]
        return np.sqrt(np.sum(diff * diff, axis=2))

    def _window_gyration(self, block):
        if block.ndim != 3 or block.shape[1] < 2:
            return np.full((block.shape[0],), np.nan)
        cm = block.mean(axis=1, keepdims=True)
        dev = block - cm
        return np.sqrt(np.mean(np.sum(dev * dev, axis=2), axis=1))

    def _euclid(self, a, b):
        d = a - b
        return np.sqrt((d * d).sum(-1))

    def _block_gyration(self, X):
        c = X.mean(axis=-2, keepdims=True)
        dif = X - c
        return np.sqrt((dif * dif).sum(-1).mean())

    def _frame_contacts(self, X, cutoff):
        D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
        C = (D < cutoff).astype(np.int8)
        np.fill_diagonal(C, 0)
        return C

    def _resolve_flanks(self, nbeads, left_idx=722, right_idx=727, deleted_span=(723, 726)):
        span_len = deleted_span[1] - deleted_span[0] + 1
        if nbeads == 1000:
            return left_idx, right_idx
        return left_idx, right_idx - span_len

    def _robust_scale(self, x, qmin=1.0, qmax=99.0):
        x = np.asarray(x)
        try:
            xf = x.astype(float, copy=False)
        except Exception:  # noqa: BLE001
            xf = x.astype(np.float64, copy=False)
        finite = np.isfinite(xf)
        if not np.any(finite):
            return np.full_like(xf, np.nan, dtype=float), 0.0, 1.0
        xfin = xf[finite]
        lo = np.nanpercentile(xfin, qmin)
        hi = np.nanpercentile(xfin, qmax)
        if not np.isfinite(lo):
            lo = np.nanmin(xfin)
        if not np.isfinite(hi):
            hi = np.nanmax(xfin)
        if hi <= lo:
            hi = lo + 1e-9
        xs = (xf - lo) / (hi - lo)
        xs[~finite] = np.nan
        return xs, float(lo), float(hi)

    # ------------------------------------------------------------------ #
    #  Feature construction and clustering around the breakpoint
    # ------------------------------------------------------------------ #
    def breakpoint_features(self, xyz, idx_left, idx_right, half_width=20, contact_rc=1.8):
        """Per-frame features near a breakpoint: distance, contact, local Rg."""
        if xyz is None or xyz.ndim != 3 or xyz.shape[2] != 3:
            raise ValueError("xyz must be (frames, beads, 3), got {0}".format(
                None if xyz is None else xyz.shape))

        T, N, _ = xyz.shape
        if not (0 <= idx_left < N and 0 <= idx_right < N):
            raise ValueError("idx_left/idx_right out of bounds for N={0}".format(N))
        if idx_right <= idx_left:
            print("[WARN] idx_right ({0}) <= idx_left ({1}); proceeding.".format(idx_right, idx_left))

        Ls = max(0, idx_left - half_width)
        Le = min(N, idx_left + half_width + 1)
        Rs = max(0, idx_right - half_width)
        Re = min(N, idx_right + half_width + 1)
        if Le - Ls < 2 or Re - Rs < 2:
            raise ValueError("Breakpoint windows too small after clamping.")

        left_block = xyz[:, Ls:Le, :]
        right_block = xyz[:, Rs:Re, :]

        d_lr = np.linalg.norm(xyz[:, idx_left, :] - xyz[:, idx_right, :], axis=1)
        sum_xb = np.empty((T,), float)
        mean_dvec = np.empty((T,), float)
        for t in range(T):
            D = self._pdist_blocks(left_block[t], right_block[t])
            sum_xb[t] = np.mean((D < contact_rc).astype(float))
            mean_dvec[t] = np.linalg.norm(D.mean(axis=1))

        local_rg = 0.5 * (self._window_gyration(left_block) + self._window_gyration(right_block))
        X = np.column_stack([d_lr, sum_xb, local_rg, mean_dvec])
        return {"d_lr": d_lr, "sum_xb": sum_xb, "localRg": local_rg,
                "mean_dvec": mean_dvec, "X": X}

    def embed_features(self, X, method="pca", n_components=2, random_state=0):
        """Low-dimensional embedding (PCA by default, UMAP if available)."""
        from sklearn.decomposition import PCA
        method = (method or "pca").lower()
        if method == "pca":
            return PCA(n_components=n_components, random_state=random_state).fit_transform(X), "pca"
        try:
            import umap
            return umap.UMAP(n_components=n_components, random_state=random_state).fit_transform(X), "umap"
        except Exception:  # noqa: BLE001
            return PCA(n_components=n_components, random_state=random_state).fit_transform(X), "pca"

    def scan_k(self, X, k_min=2, k_max=8, random_state=0):
        """Sweep K for KMeans, returning inertia/silhouette and a chosen best_k."""
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score

        Ks, inertia, sil, models = [], [], [], {}
        for K in range(k_min, k_max + 1):
            km = KMeans(n_clusters=K, n_init=20, random_state=random_state)
            labels = km.fit_predict(X)
            models[K] = (km, labels)
            Ks.append(K)
            inertia.append(km.inertia_)
            if len(np.unique(labels)) > 1 and X.shape[0] > K:
                try:
                    sil.append(silhouette_score(X, labels))
                except Exception:  # noqa: BLE001
                    sil.append(np.nan)
            else:
                sil.append(np.nan)

        Ks = np.array(Ks, dtype=int)
        inertia = np.array(inertia, dtype=float)
        sil = np.array(sil, dtype=float)
        if np.isfinite(sil).any():
            best_k = int(Ks[np.nanargmax(sil)])
        elif len(inertia) >= 2:
            idx = int(np.argmin(np.abs(np.diff(inertia))))
            best_k = max(int(k_min), int(Ks[max(0, idx)]))
        else:
            best_k = int(k_min)
        return {"Ks": Ks, "inertia": inertia, "silhouette": sil,
                "best_k": best_k, "models": models}

    def label_breakpoint_clusters(self, X, features, k, random_state=0):
        """Cluster frames and name states Insulated/Fused by a fusion score."""
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=k, n_init=50, random_state=random_state)
        labels = km.fit_predict(X)
        d_lr, sum_xb = features["d_lr"], features["sum_xb"]

        means_d = np.array([np.nanmean(d_lr[labels == c]) for c in range(k)])
        means_xb = np.array([np.nanmean(sum_xb[labels == c]) for c in range(k)])
        r_dist = (-means_d).argsort().argsort() + 1
        r_xb = (means_xb).argsort().argsort() + 1
        fusion_score = r_dist + r_xb
        order = np.argsort(fusion_score)

        mapping = {}
        if k == 2:
            mapping[int(order[0])] = "Insulated"
            mapping[int(order[1])] = "Fused"
        else:
            mapping[int(order[0])] = "Insulated"
            mapping[int(order[-1])] = "Fused"
            for i, cid in enumerate(order[1:-1], start=1):
                mapping[int(cid)] = "Mid{0}".format(i)

        named = np.array([mapping[int(c)] for c in labels], dtype=object)
        names = sorted(set(mapping.values()), key=lambda s: (s != "Insulated", s != "Fused", s))
        fracs = {name: float(np.mean(named == name)) for name in names}
        return {"labels": labels, "named_labels": named, "mapping": mapping, "fractions": fracs,
                "cluster_means": {"d_lr": {int(c): float(means_d[c]) for c in range(k)},
                                  "sum_xb": {int(c): float(means_xb[c]) for c in range(k)},
                                  "fusion_score": {int(c): float(fusion_score[c]) for c in range(k)}},
                "centroids": km.cluster_centers_}

    # ------------------------------------------------------------------ #
    #  Local order parameters around a 4-bead deletion
    # ------------------------------------------------------------------ #
    def sv_order_parameters(self, R, cutoff=1.8, pad=20, left_idx=722, right_idx=727,
                            deleted_span=(723, 726)):
        """Bridge distance, flank Rg, cross-contact, insulation and P(s) slope."""
        R = np.asarray(R)
        if R.ndim == 2:
            R = R[None, ...]
        T, N, _ = R.shape
        Li, Ri = self._resolve_flanks(N, left_idx, right_idx, deleted_span)

        l0, l1 = max(0, Li - pad), min(N, Li + pad + 1)
        r0, r1 = max(0, Ri - pad), min(N, Ri + pad + 1)

        bridge = self._euclid(R[:, Li, :], R[:, Ri, :])
        rg_left = np.array([self._block_gyration(R[t, l0:l1, :]) for t in range(T)])
        rg_right = np.array([self._block_gyration(R[t, r0:r1, :]) for t in range(T)])
        cross_fraction = np.zeros(T, dtype=float)
        insulation = np.zeros(T, dtype=float)
        ps_slope = np.zeros(T, dtype=float)

        for t in range(T):
            Xt = R[t]
            Dl, Dr = Xt[l0:l1], Xt[r0:r1]
            DlDr = np.linalg.norm(Dl[:, None, :] - Dr[None, :, :], axis=-1)
            cross_fraction[t] = (DlDr < cutoff).sum() / max(1, DlDr.size)

            w0, w1 = max(0, Li - pad), min(N, Ri + pad + 1)
            C = self._frame_contacts(Xt[w0:w1], cutoff)
            k = Li - w0
            left_block = C[:k, :k].sum()
            right_block = C[k:, k:].sum()
            cross_block = C[:k, k:].sum() + C[k:, :k].sum()
            denom = (left_block + right_block + cross_block) or 1.0
            insulation[t] = (left_block + right_block) / denom

            ps = []
            for s in range(1, min(2 * pad, C.shape[0] - 1)):
                diag = np.diag(C, k=s)
                if diag.size:
                    ps.append((s, diag.mean()))
            if len(ps) >= 3:
                ss = np.array([p[0] for p in ps], dtype=float)
                yy = np.array([max(p[1], 1e-12) for p in ps], dtype=float)
                ps_slope[t] = np.polyfit(np.log(ss), np.log(yy), 1)[0]

        return {"bridge_distance": bridge, "rg_left": rg_left, "rg_right": rg_right,
                "cross_contact_fraction": cross_fraction, "local_insulation": insulation,
                "ps_slope": ps_slope,
                "means": {"bridge_distance": float(bridge.mean()),
                          "rg_left": float(rg_left.mean()), "rg_right": float(rg_right.mean()),
                          "cross_contact_fraction": float(cross_fraction.mean()),
                          "local_insulation": float(insulation.mean()),
                          "ps_slope": float(ps_slope.mean())}}

    # ------------------------------------------------------------------ #
    #  Survival / autocorrelation / hazard of state labels
    # ------------------------------------------------------------------ #
    def label_survival(self, labels, state=1, tmax=None):
        """No-exit survival S_state(t) from a 0/1 label series."""
        lab = np.asarray(labels, dtype=int)
        runs, run = [], 0
        for v in lab:
            if v == state:
                run += 1
            elif run > 0:
                runs.append(run)
                run = 0
        if run > 0:
            runs.append(run)
        if len(runs) == 0:
            return np.arange(1), np.zeros(1), 0.0, []

        runs = np.array(runs, dtype=int)
        if tmax is None:
            tmax = max(int(np.percentile(runs, 95)), int(runs.max()))
        t = np.arange(tmax + 1)

        counts = np.bincount(runs)
        idx = np.arange(len(counts))
        denom = np.sum(counts * idx)
        tail_counts = counts[::-1].cumsum()[::-1]
        tail_L_counts = (counts * idx)[::-1].cumsum()[::-1]

        num = np.zeros_like(t, dtype=float)
        valid = t < len(counts) - 1
        num[valid] = tail_L_counts[t[valid] + 1] - t[valid] * tail_counts[t[valid] + 1]
        S = num / denom if denom > 0 else np.zeros_like(num)
        return t, S, float(np.trapz(S, t)), runs.tolist()

    def indicator_autocorr(self, labels, state=1, tmax=None):
        """FFT-based autocorrelation of the indicator s(t)=1[labels==state]."""
        lab = np.asarray(labels, dtype=int)
        s = (lab == state).astype(float)
        T = len(s)
        if T == 0:
            return np.arange(1), np.zeros(1)
        if tmax is None:
            tmax = T - 1
        n = 1 << (2 * T - 1).bit_length()
        F = np.fft.rfft(s, n=n)
        ac = np.fft.irfft(F * F.conjugate(), n=n)[:T]
        ac /= np.arange(T, 0, -1)
        return np.arange(tmax + 1), ac[:tmax + 1] / (s.mean() + 1e-12)

    def hazard_from_survival(self, t, S, smooth_window=1):
        """Discrete hazard h(t) ~ -dS/S(t), optionally smoothed."""
        S = np.asarray(S, dtype=float)
        t = np.asarray(t, dtype=float)
        dS = np.diff(S, prepend=S[:1])
        if smooth_window and smooth_window > 1:
            from scipy.ndimage import uniform_filter1d
            dS = uniform_filter1d(dS, size=int(smooth_window), mode="nearest")
        with np.errstate(divide="ignore", invalid="ignore"):
            h = -dS / np.maximum(S, 1e-12)
        return t, h

    # ------------------------------------------------------------------ #
    #  Fusion index S(t)
    # ------------------------------------------------------------------ #
    def bead_distance_series(self, xyz, i, j):
        """d(t) = ||r_i - r_j|| over all frames."""
        return np.linalg.norm(xyz[:, i, :] - xyz[:, j, :], axis=1)

    def cross_boundary_contact(self, xyz, left_idx, right_idx, mu=3.22, rc=1.78, reduce="mean"):
        """Per-frame tanh-kernel contact between left and right bead sets."""
        from scipy.spatial import distance
        L, R = xyz[:, left_idx, :], xyz[:, right_idx, :]
        T = xyz.shape[0]
        vals = np.empty(T, float)
        for t in range(T):
            P = 0.5 * (1.0 + np.tanh(mu * (rc - distance.cdist(L[t], R[t], "euclidean"))))
            vals[t] = np.nanmean(P) if reduce == "mean" else np.nansum(P)
        return vals

    def voxel_overlap_series(self, xyz, left_idx, right_idx, voxel_size=1.0, padding=2.0,
                             jaccard=True):
        """Per-frame voxel overlap (Jaccard) between two domains."""
        T = xyz.shape[0]
        mins = xyz.reshape(-1, 3).min(axis=0) - padding
        out = np.empty(T, float)
        for t in range(T):
            vL = np.floor((xyz[t, left_idx, :] - mins) / voxel_size).astype(int)
            vR = np.floor((xyz[t, right_idx, :] - mins) / voxel_size).astype(int)
            sL, sR = set(map(tuple, vL)), set(map(tuple, vR))
            u, inter = len(sL | sR), len(sL & sR)
            out[t] = (inter / u) if (jaccard and u > 0) else float(inter)
        return out

    def lr_velocity_correlation(self, xyz, left_idx, right_idx, window=5):
        """Window-averaged velocity cosine similarity of two domains."""
        V = np.diff(xyz, axis=0)
        Tm1 = V.shape[0]
        out = np.full(Tm1, np.nan)
        for t in range(Tm1):
            t0 = max(0, t - window + 1)
            vL = V[t0:t + 1, left_idx, :].mean(axis=(0, 1))
            vR = V[t0:t + 1, right_idx, :].mean(axis=(0, 1))
            out[t] = np.dot(vL, vR) / (np.linalg.norm(vL) * np.linalg.norm(vR) + 1e-12)
        return np.r_[out, [np.nan]]

    def fusion_index(self, xyz, idx_left=721, idx_right=726, half_width=20,
                     weights=(1.0, 1.0, 1.0, 1.0), mu=3.22, rc=1.78, voxel_size=1.0,
                     vel_window=5, qmin=1.0, qmax=99.0):
        """Composite fusion index S(t) from distance, contact, overlap, velocity."""
        n = xyz.shape[1]
        L = np.arange(max(0, idx_left - half_width), min(n, idx_left + half_width + 1))
        R = np.arange(max(0, idx_right - half_width), min(n, idx_right + half_width + 1))

        d = self.bead_distance_series(xyz, idx_left, idx_right)
        C = self.cross_boundary_contact(xyz, L, R, mu=mu, rc=rc)
        J = self.voxel_overlap_series(xyz, L, R, voxel_size=voxel_size)
        v = self.lr_velocity_correlation(xyz, L, R, window=vel_window)

        dN, d_lo, d_hi = self._robust_scale(d, qmin=qmin, qmax=qmax)
        CN, C_lo, C_hi = self._robust_scale(C, qmin=qmin, qmax=qmax)
        JN, J_lo, J_hi = self._robust_scale(J, qmin=qmin, qmax=qmax)
        v01 = (np.nan_to_num(v) + 1.0) * 0.5
        vN, v_lo, v_hi = self._robust_scale(v01, qmin=qmin, qmax=qmax)

        w = np.asarray(weights, dtype=float)
        w = w / (w.sum() + 1e-12)
        inv_d = 1.0 - dN
        S = w[0] * inv_d + w[1] * CN + w[2] * JN + w[3] * vN

        return {"indices": {"left": int(idx_left), "right": int(idx_right),
                            "half_width": int(half_width)},
                "weights": w.tolist(),
                "raw": {"d_pair": d.tolist(), "C_cross": C.tolist(),
                        "J_vox": J.tolist(), "v_corr": v.tolist()},
                "scaled": {"inv_d": inv_d.tolist(), "C": CN.tolist(),
                           "J": JN.tolist(), "v": vN.tolist()},
                "minmax": {"d_pair": [d_lo, d_hi], "C_cross": [C_lo, C_hi],
                           "J_vox": [J_lo, J_hi], "v_corr_mapped": [v_lo, v_hi]},
                "S": S.tolist()}

    def classify_fusion_frames(self, xyz, idx_left, idx_right, half_width=20, threshold_d=0.5,
                               threshold_C=0.5, threshold_J=0.5, threshold_v=0.5,
                               weights=(1.0, 1.0, 1.0, 1.0)):
        """Label frames insulated/fused from a simple S(t) score; return indices."""
        d_lr = np.linalg.norm(xyz[:, idx_left] - xyz[:, idx_right], axis=1)

        def contact_sum(frame_xyz):
            d = np.linalg.norm(frame_xyz[:, None, :] - frame_xyz[None, :, :], axis=2)
            block = d[idx_left - half_width: idx_left + half_width,
                      idx_right - half_width: idx_right + half_width]
            return np.sum(block < 1.5)

        C_vals = np.array([contact_sum(frame) for frame in xyz])
        J_vals = np.abs(d_lr - np.mean(d_lr))
        v_vals = np.zeros_like(d_lr)
        v_vals[1:] = np.abs(d_lr[1:] - d_lr[:-1])

        def norm(x):
            lo = np.nanpercentile(x, 1)
            hi = np.nanpercentile(x, 99)
            return np.clip((x - lo) / (hi - lo + 1e-12), 0, 1)

        w1, w2, w3, w4 = weights
        S = (w1 * (1 - norm(d_lr)) + w2 * norm(C_vals)
             + w3 * norm(J_vals) + w4 * norm(v_vals))
        labels = np.zeros_like(S, dtype=int)
        labels[S > np.median(S)] = 1
        return {"insulated_frames": [i for i, lab in enumerate(labels) if lab == 0],
                "fused_frames": [i for i, lab in enumerate(labels) if lab == 1],
                "S": S.tolist(), "labels": labels.tolist()}
