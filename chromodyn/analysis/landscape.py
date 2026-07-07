"""Free-energy landscapes, clustering and Markov-state modelling.

Tools for turning a trajectory into reaction coordinates (Q, PMFs), clustering
frames into states, and building simple discrete-time Markov-state models with
implied timescales.  Heavier optional dependencies (scikit-learn, matplotlib)
are imported lazily so the rest of the package loads without them.
"""

from __future__ import annotations

import numpy as np


class LandscapeMixin:
    """Reaction coordinates, state clustering and Markov-state models."""

    # ------------------------------------------------------------------ #
    #  Reaction coordinate Q and its free energy
    # ------------------------------------------------------------------ #
    def q_free_energy(self, traj, delta_power=0.15, bins=50):
        """Per-frame Q (vs first frame) and the free energy profile F(Q)."""
        reference = traj[0]
        N = reference.shape[0]
        q_vals = []
        for frame in traj:
            q_sum = 0.0
            count = 0
            for i in range(N):
                for j in range(i + 2, N):
                    rij_sim = np.linalg.norm(frame[i] - frame[j])
                    rij_ref = np.linalg.norm(reference[i] - reference[j])
                    delta = np.abs(i - j) ** delta_power
                    q_sum += np.exp(-((rij_sim - rij_ref) ** 2) / (2 * delta ** 2))
                    count += 1
            q_vals.append(q_sum / count)
        q_vals = np.array(q_vals)

        hist, edges = np.histogram(q_vals, bins=bins, density=True)
        centers = 0.5 * (edges[1:] + edges[:-1])
        F = -np.log(hist + 1e-10)
        F -= np.min(F)
        return q_vals, centers, F

    # ------------------------------------------------------------------ #
    #  Feature engineering and clustering
    # ------------------------------------------------------------------ #
    def local_distance_features(self, xyz, center_idx, half_width=20):
        """Z-scored pairwise-distance features in a window around a bead."""
        T, N, _ = xyz.shape
        lo = max(0, center_idx - half_width)
        hi = min(N, center_idx + half_width + 1)
        seg = xyz[:, lo:hi, :]
        L = seg.shape[1]
        iu = np.triu_indices(L, k=1)
        feat = np.empty((T, iu[0].size), dtype=float)
        for t in range(T):
            X = seg[t]
            D = np.linalg.norm(X[None, :, :] - X[:, None, :], axis=2)
            feat[t] = D[iu]
        mu = np.nanmean(feat, axis=0, keepdims=True)
        sd = np.nanstd(feat, axis=0, keepdims=True) + 1e-12
        return (feat - mu) / sd

    def pca_kmeans(self, features, n_components=10, k=2, random_state=0):
        """PCA embedding followed by k-means; returns ``(labels, Z)``."""
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        Z = PCA(n_components=n_components, random_state=random_state).fit_transform(features)
        labels = KMeans(n_clusters=k, n_init=50, random_state=random_state).fit_predict(Z)
        return labels.astype(int), Z

    def pair_distance_series(self, xyz, i, j):
        """Time series of the 3D distance between beads i and j."""
        return np.linalg.norm(xyz[:, i, :] - xyz[:, j, :], axis=1)

    def order_labels_by_distance(self, labels, dist_series):
        """Force label 0 = insulated (larger distance), 1 = fused (smaller)."""
        labels = np.asarray(labels, int)
        if labels.size == 0:
            return labels
        med0 = np.median(dist_series[labels == 0]) if np.any(labels == 0) else np.inf
        med1 = np.median(dist_series[labels == 1]) if np.any(labels == 1) else np.inf
        if med0 < med1:
            labels = 1 - labels
        return labels

    def label_fractions(self, labels):
        """Fractions in the insulated (0) and fused (1) states."""
        labels = np.asarray(labels, int)
        n = labels.size
        if n == 0:
            return {"insulated": float("nan"), "fused": float("nan")}
        p0 = float(np.sum(labels == 0) / n)
        return {"insulated": p0, "fused": 1.0 - p0}

    def _binary_dwells(self, labels):
        out = {0: [], 1: []}
        if len(labels) == 0:
            return out
        cur = labels[0]
        run = 1
        for t in range(1, len(labels)):
            if labels[t] == cur:
                run += 1
            else:
                out[int(cur)].append(run)
                cur = labels[t]
                run = 1
        out[int(cur)].append(run)
        return out

    def two_state_kinetics(self, labels, dt=1.0):
        """Mean dwell times, rates and stationary fractions of a 2-state series."""
        L = np.asarray(labels, int)
        if L.size < 2:
            return {"tau0": np.nan, "tau1": np.nan, "k01": np.nan,
                    "k10": np.nan, "p0": np.nan, "p1": np.nan}
        dw = self._binary_dwells(L)
        tau0 = np.mean(dw[0]) * dt if dw[0] else float("nan")
        tau1 = np.mean(dw[1]) * dt if dw[1] else float("nan")
        k01 = 1.0 / tau0 if (np.isfinite(tau0) and tau0 > 0) else float("nan")
        k10 = 1.0 / tau1 if (np.isfinite(tau1) and tau1 > 0) else float("nan")
        p0 = float(np.mean(L == 0))
        return {"tau0": tau0, "tau1": tau1, "k01": k01, "k10": k10, "p0": p0, "p1": 1.0 - p0}

    # ------------------------------------------------------------------ #
    #  PMFs
    # ------------------------------------------------------------------ #
    def pmf_profile_kbt(self, x, nbins=60, temp_K=300.0, kBT_units=True, smooth_sigma=1.0):
        """1D PMF from a series, in kBT (default) or kJ/mol units."""
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        hist, edges = np.histogram(x, bins=nbins, density=True)
        if smooth_sigma and smooth_sigma > 0:
            try:
                from scipy.ndimage import gaussian_filter1d
                hist = gaussian_filter1d(hist, smooth_sigma)
            except Exception:  # noqa: BLE001
                pass
        P = np.clip(hist, 1e-300, None)
        if kBT_units:
            F = -np.log(P)
        else:
            F = -np.log(P) * (0.008314462618 * temp_K)
        F -= np.min(F)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return centers, F

    def pmf_profile(self, x, bins=50, density=True, eps=1e-12):
        """PMF F(z) = -log P(z) of a 1D series; returns a dict of arrays."""
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        if x.size < 10:
            return {"centers": [], "prob": [], "F": [], "F0": []}
        hist, edges = np.histogram(x, bins=bins, density=density)
        centers = 0.5 * (edges[:-1] + edges[1:])
        prob = hist / (np.trapz(hist, centers) + eps)
        F = -np.log(prob + eps)
        return {"centers": centers.tolist(), "prob": prob.tolist(),
                "F": F.tolist(), "F0": (F - np.nanmin(F)).tolist()}

    # ------------------------------------------------------------------ #
    #  Markov-state modelling
    # ------------------------------------------------------------------ #
    def embed_and_discretize(self, features, n_components=5, n_micro=50, random_state=0):
        """PCA + k-means discretization into microstates; returns ``(micro, Z)``."""
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        Z = PCA(n_components=n_components, random_state=random_state).fit_transform(features)
        micro = KMeans(n_clusters=n_micro, n_init=50, random_state=random_state).fit_predict(Z)
        return micro.astype(int), Z

    def count_transitions(self, micro, lag=1, n_micro=None):
        """Count microstate transitions at a given lag; returns count matrix."""
        micro = np.asarray(micro, int)
        if n_micro is None:
            n_micro = int(np.max(micro) + 1) if micro.size else 0
        C = np.zeros((n_micro, n_micro), dtype=float)
        for t in range(len(micro) - lag):
            C[micro[t], micro[t + lag]] += 1.0
        return C

    def transition_matrix(self, C):
        """Row-normalised transition matrix from a count matrix."""
        T = C.sum(axis=1, keepdims=True)
        T[T == 0] = 1.0
        return C / T

    def implied_timescales(self, P, dt_lag):
        """Implied timescales from the eigenvalues of a transition matrix."""
        w = np.sort(np.real(np.linalg.eigvals(P)))[::-1]
        ts = []
        for lam in w[1:]:
            ts.append(np.inf if (lam <= 0 or lam >= 1) else -dt_lag / np.log(lam))
        return np.asarray(ts)

    def analyze_heterogeneity(self, xyz, idx_left, idx_right, half_width=20, dt_per_frame=1.0,
                              ncomp_cluster=10, ncomp_msm=5, n_micro=50, lag_frames=10):
        """Full single-condition state/kinetics/PMF/MSM analysis."""
        center_idx = (idx_left + idx_right) // 2
        features = self.local_distance_features(xyz, center_idx=center_idx, half_width=half_width)
        labels, _ = self.pca_kmeans(features, n_components=ncomp_cluster, k=2, random_state=0)
        d_lr = self.pair_distance_series(xyz, idx_left, idx_right)
        labels = self.order_labels_by_distance(labels, d_lr)
        pops = self.label_fractions(labels)
        kin = self.two_state_kinetics(labels, dt=dt_per_frame)
        pmf_centers, pmf_F = self.pmf_profile_kbt(d_lr, nbins=60, temp_K=300.0,
                                                  kBT_units=True, smooth_sigma=1.0)
        micro, _ = self.embed_and_discretize(features, n_components=ncomp_msm,
                                              n_micro=n_micro, random_state=0)
        C = self.count_transitions(micro, lag=lag_frames)
        P = self.transition_matrix(C)
        its = self.implied_timescales(P, dt_lag=lag_frames * dt_per_frame)
        return {"labels": labels.tolist(), "populations": pops, "kinetics": kin,
                "pmf": {"centers": pmf_centers.tolist(), "F_kBT": pmf_F.tolist()},
                "msm": {"lag_frames": lag_frames, "implied_timescales": its.tolist()}}

    def compare_heterogeneity(self, xyz_nosv, xyz_sv, idx_left=721, idx_right=726, half_width=20,
                              dt_per_frame=1.0, ncomp_cluster=10, ncomp_msm=5, n_micro=50,
                              lag_frames=10):
        """Run :meth:`analyze_heterogeneity` for two conditions and diff them."""
        outN = self.analyze_heterogeneity(xyz_nosv, idx_left, idx_right, half_width, dt_per_frame,
                                          ncomp_cluster, ncomp_msm, n_micro, lag_frames)
        outS = self.analyze_heterogeneity(xyz_sv, idx_left, idx_right, half_width, dt_per_frame,
                                          ncomp_cluster, ncomp_msm, n_micro, lag_frames)
        popsN, popsS = outN["populations"], outS["populations"]
        kinN, kinS = outN["kinetics"], outS["kinetics"]
        return {
            "populations": {"NOSV": popsN, "SV": popsS,
                            "Delta_fused": float(popsS["fused"] - popsN["fused"])
                            if all(v is not None for v in [popsS["fused"], popsN["fused"]]) else None},
            "kinetics": {"NOSV": kinN, "SV": kinS,
                         "Delta_tau_insulated": (kinS["tau0"] - kinN["tau0"])
                         if all(isinstance(x, (float, int)) for x in [kinS["tau0"], kinN["tau0"]]) else None,
                         "Delta_tau_fused": (kinS["tau1"] - kinN["tau1"])
                         if all(isinstance(x, (float, int)) for x in [kinS["tau1"], kinN["tau1"]]) else None},
            "pmf": {"NOSV": outN["pmf"], "SV": outS["pmf"]},
            "msm": {"NOSV": outN["msm"], "SV": outS["msm"]}}

    # ------------------------------------------------------------------ #
    #  k-means diagnostics and PMF convergence
    # ------------------------------------------------------------------ #
    def kmeans_scan(self, X, K_range=(1, 6), random_state=0, n_init=10, max_iter=300):
        """Elbow / silhouette diagnostics across a range of K."""
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score

        X = np.asarray(X, float)
        n_samples = X.shape[0]
        K_list = list(range(K_range[0], K_range[1] + 1))
        inertia, sil = [], []

        total_ss = np.sum((X - np.mean(X, axis=0, keepdims=True)) ** 2)
        if 1 in K_list:
            inertia.append(float(total_ss))
            sil.append(np.nan)
        for K in K_list:
            if K == 1:
                continue
            km = KMeans(n_clusters=K, random_state=random_state, n_init=n_init, max_iter=max_iter)
            labels = km.fit_predict(X)
            inertia.append(float(km.inertia_))
            sil.append(float(silhouette_score(X, labels)) if len(np.unique(labels)) > 1 else np.nan)

        inertia = np.array(inertia, float)
        sil = np.array(sil, float) if len(sil) else np.array([])
        ratio = inertia / inertia[0]
        return {"K": K_list, "n_samples": int(n_samples), "inertia": inertia.tolist(),
                "inertia_per_point": (inertia / max(1, n_samples)).tolist(),
                "inertia_ratio": ratio.tolist(), "explained_fraction": (1.0 - ratio).tolist(),
                "silhouette": sil.tolist()}

    @staticmethod
    def _pmf_segment(d, edges, kBT=1.0, smooth_sigma=0.0):
        hist, _ = np.histogram(d, bins=edges, density=True)
        hist = np.clip(hist, 1e-12, None)
        F = -kBT * np.log(hist)
        F -= np.nanmin(F)
        if smooth_sigma and smooth_sigma > 0:
            try:
                from scipy.ndimage import gaussian_filter1d
                F = gaussian_filter1d(F, smooth_sigma, mode="nearest")
            except Exception:  # noqa: BLE001
                pass
        centers = 0.5 * (edges[:-1] + edges[1:])
        return centers, F

    @staticmethod
    def _masked_rmse(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        if not np.any(m):
            return np.nan
        return np.sqrt(np.mean((a[m] - b[m]) ** 2))

    @staticmethod
    def _finite_std(arrs):
        with np.errstate(invalid="ignore"):
            return np.nanstd(np.vstack(arrs), axis=0)

    @staticmethod
    def _finite_mean(arrs):
        with np.errstate(invalid="ignore"):
            return np.nanmean(np.vstack(arrs), axis=0)

    def compare_pmf_convergence(self, xyz_nosv, xyz_sv, idx_left, idx_right, n_segments=4,
                                bins=100, kBT=1.0, titles=("NOSV", "SV"), savepath=None):
        """Compare segmented PMF convergence between two conditions (optional plot)."""
        import matplotlib.pyplot as plt

        def segments(xyz, iL, iR, nseg, edges):
            n_frames = xyz.shape[0]
            seg_len = max(1, n_frames // nseg)
            d = np.linalg.norm(xyz[:, iL, :] - xyz[:, iR, :], axis=1)
            centers = 0.5 * (edges[1:] + edges[:-1])
            seg_F = []
            for i in range(nseg):
                start = i * seg_len
                end = (i + 1) * seg_len if i < nseg - 1 else n_frames
                hi, _ = np.histogram(d[start:end], bins=edges, density=True)
                hi = np.clip(hi, 1e-12, None)
                Fi = -kBT * np.log(hi)
                Fi -= np.nanmin(Fi)
                seg_F.append(Fi)
            h_full, _ = np.histogram(d, bins=edges, density=True)
            h_full = np.clip(h_full, 1e-12, None)
            Ffull = -kBT * np.log(h_full)
            Ffull -= np.nanmin(Ffull)
            return centers, seg_F, Ffull

        dN = np.linalg.norm(xyz_nosv[:, idx_left, :] - xyz_nosv[:, idx_right, :], axis=1)
        dS = np.linalg.norm(xyz_sv[:, idx_left, :] - xyz_sv[:, idx_right, :], axis=1)
        edges = np.linspace(np.min(np.concatenate([dN, dS])),
                            np.max(np.concatenate([dN, dS])), int(bins) + 1)

        cN, segN, fullN = segments(xyz_nosv, idx_left, idx_right, n_segments, edges)
        cS, segS, fullS = segments(xyz_sv, idx_left, idx_right, n_segments, edges)
        centers = cN

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
        colors = plt.cm.viridis(np.linspace(0, 1, n_segments))
        for ax, label, seg_F, Ffull in [(axes[0], titles[0], segN, fullN),
                                        (axes[1], titles[1], segS, fullS)]:
            for i, Fi in enumerate(seg_F):
                ax.plot(centers, Fi, color=colors[i], lw=1.6, alpha=0.9,
                        label="Segment {0}".format(i + 1) if ax is axes[0] else None)
            ax.plot(centers, Ffull, "k--", lw=2.2,
                    label="Full trajectory" if ax is axes[0] else None)
            ax.set_title(label)
            ax.set_xlabel("Distance between beads (units)")
            ax.grid(True, alpha=0.25)
        axes[0].set_ylabel("PMF F(d) [kBT units]")
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            axes[0].legend(handles, labels, loc="upper right", frameon=True)
        fig.suptitle("PMF convergence comparison (beads {0}-{1}, {2} segments)".format(
            idx_left + 1, idx_right + 1, n_segments))
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        if savepath:
            fig.savefig(savepath, dpi=300)
        plt.close(fig)
        return {"bins": centers.tolist(),
                "nosv": {"segments": [x.tolist() for x in segN], "full": fullN.tolist()},
                "sv": {"segments": [x.tolist() for x in segS], "full": fullS.tolist()}}

    def pmf_convergence_metrics(self, xyz, i_bead=721, j_bead=726, bins=80, dmin=0.2, dmax=5.0,
                                n_segments=4, kBT=1.0, smooth_sigma=1.0, rmse_tol=0.05, rmse_win=3,
                                slope_eps=0.05, flat_win_bins=3, save_plot=None):
        """Quantify PMF convergence over time and flatness along the coordinate."""
        d_series = np.linalg.norm(xyz[:, i_bead, :] - xyz[:, j_bead, :], axis=1)
        edges = np.linspace(dmin, dmax, bins + 1)
        centers, F_full = self._pmf_segment(d_series, edges, kBT=kBT, smooth_sigma=smooth_sigma)

        T = len(d_series)
        n_cum = max(10, min(30, T // max(1, T // 30)))
        cum_frames = np.unique(np.linspace(int(0.1 * T), T, n_cum, dtype=int))
        rmse_vals = []
        for n in cum_frames:
            _, F_part = self._pmf_segment(d_series[:n], edges, kBT=kBT, smooth_sigma=smooth_sigma)
            rmse_vals.append(self._masked_rmse(F_part, F_full))
        rmse_vals = np.array(rmse_vals)

        conv_idx = None
        for k in range(0, len(rmse_vals) - rmse_win + 1):
            if np.all(rmse_vals[k:k + rmse_win] < rmse_tol):
                conv_idx = k
                break
        first_converged = int(cum_frames[conv_idx]) if conv_idx is not None else None

        seg_len = T // n_segments
        seg_F = []
        for s in range(n_segments):
            lo = s * seg_len
            hi = T if s == n_segments - 1 else (s + 1) * seg_len
            _, Fseg = self._pmf_segment(d_series[lo:hi], edges, kBT=kBT, smooth_sigma=smooth_sigma)
            seg_F.append(Fseg)
        std_per_bin = self._finite_std(seg_F)
        mean_std = float(np.nanmean(std_per_bin))

        grad = np.gradient(F_full, centers)
        i_min = int(np.nanargmin(F_full))
        left = i_min
        while left > 0 and np.isfinite(grad[left - 1]) and abs(grad[left - 1]) <= slope_eps:
            left -= 1
        right = i_min
        while right < len(grad) - 1 and np.isfinite(grad[right + 1]) and abs(grad[right + 1]) <= slope_eps:
            right += 1
        if (right - left + 1) < flat_win_bins:
            left = right = i_min
        d_lo, d_hi = float(centers[left]), float(centers[right])

        if save_plot is not None:
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(12, 4))
            gs = fig.add_gridspec(1, 3, width_ratios=[2, 1, 1])
            ax0, ax1, ax2 = (fig.add_subplot(gs[0, c]) for c in range(3))
            ax0.plot(centers, F_full, "k-", lw=2, label="Full PMF")
            ax0.axvspan(d_lo, d_hi, color="tab:green", alpha=0.15, label="Flat band")
            for s, Fs in enumerate(seg_F, 1):
                ax0.plot(centers, Fs, lw=1, alpha=0.6, label="Segment {0}".format(s))
            ax0.set_xlabel("d (distance)")
            ax0.set_ylabel("PMF F(d) [kBT]")
            ax0.set_title("PMF & flat band")
            ax0.legend(loc="upper left", fontsize=8)
            ax0.grid(alpha=0.2)
            ax1.plot(cum_frames, rmse_vals, "-o", ms=3)
            if first_converged is not None:
                ax1.axvline(first_converged, ls="--", color="tab:orange", label="Converged")
            ax1.axhline(rmse_tol, ls=":", color="k", label="tol")
            ax1.set_xlabel("Frames used")
            ax1.set_ylabel("RMSE vs full PMF [kBT]")
            ax1.set_title("PMF convergence")
            ax1.legend(fontsize=8)
            ax1.grid(alpha=0.2)
            ax2.plot(centers, std_per_bin, "-", lw=1)
            ax2.set_xlabel("d (distance)")
            ax2.set_ylabel("STD across segments [kBT]")
            ax2.set_title("Segment consistency (mean STD={0:.3f})".format(mean_std))
            ax2.grid(alpha=0.2)
            fig.tight_layout()
            fig.savefig(save_plot, dpi=200)
            plt.close(fig)

        return {"centers": centers.tolist(), "F_full": F_full.tolist(),
                "cumulative": {"frames": [int(x) for x in cum_frames],
                               "rmse": [float(x) for x in rmse_vals],
                               "rmse_tol": float(rmse_tol),
                               "first_converged_frames": first_converged},
                "segments": {"std_per_bin": [float(x) for x in std_per_bin],
                             "mean_std": mean_std, "n_segments": int(n_segments)},
                "flat_band": {"d_lo": d_lo, "d_hi": d_hi, "width": float(d_hi - d_lo),
                              "slope_eps": float(slope_eps)}}

    # ------------------------------------------------------------------ #
    #  Score-based populations and MSM
    # ------------------------------------------------------------------ #
    def populations_from_score(self, S, method="otsu", percentiles=(45, 55), fixed=None):
        """Threshold a fusion score S(t) into insulated/fused fractions."""
        def otsu(y, nbins=128):
            y = np.asarray(y, float)
            y = y[np.isfinite(y)]
            if y.size < 10:
                return np.nan
            h, e = np.histogram(y, bins=nbins)
            if h.sum() == 0:
                return np.nan
            p = h / h.sum()
            idx = np.arange(nbins) + 0.5
            w = np.cumsum(p)
            mu = np.cumsum(p * idx)
            denom = w * (1 - w)
            denom[denom == 0] = np.nan
            sb2 = (mu[-1] * w - mu) ** 2 / denom
            k = np.nanargmax(sb2)
            return 0.5 * (e[k] + e[k + 1])

        S = np.asarray(S, float)
        if method == "otsu":
            thr = otsu(S)
            if not np.isfinite(thr):
                thr = np.nanmedian(S)
        elif method == "percentile":
            thr = 0.5 * 1
        elif method == "fixed":
            thr = float(fixed if fixed is not None else np.nanmedian(S))
        else:
            raise ValueError("method must be 'otsu', 'percentile' or 'fixed'")
        labels = (S > thr).astype(int)
        p_fused = float(np.nanmean(labels == 1))
        return {"threshold": float(thr), "fraction_insulated": 1.0 - p_fused,
                "fraction_fused": p_fused, "labels": labels}

    def msm_from_score(self, S, n_bins=10, lag=10, binning="quantile"):
        """Discrete-time MSM built by binning a 1D score S(t)."""
        S = np.asarray(S, float)
        S = S[np.isfinite(S)]
        if len(S) < lag + 2:
            return {"edges": [], "assign": [], "P": [], "evals": [], "timescales": []}

        if binning == "quantile":
            edges = np.nanquantile(S, np.linspace(0, 1, n_bins + 1))
        else:
            edges = np.linspace(np.nanmin(S), np.nanmax(S), n_bins + 1)
        edges[0], edges[-1] = -np.inf, np.inf
        assign = np.clip(np.digitize(S, edges) - 1, 0, n_bins - 1)

        P = np.zeros((n_bins, n_bins), float)
        for t in range(0, len(assign) - lag):
            P[assign[t], assign[t + lag]] += 1.0
        P = P / (P.sum(axis=1, keepdims=True) + 1e-12)

        evals = np.real(np.linalg.eig(P.T)[0])
        evals = evals[np.argsort(-np.abs(evals))]
        lam = np.clip(evals, 1e-12, 1.0 - 1e-12)
        return {"edges": edges.tolist(), "assign": assign.tolist(), "P": P.tolist(),
                "evals": evals.tolist(), "timescales": (-lag / np.log(lam)).tolist()}
