"""Single-chain shape and dynamics observables.

Radius of gyration, end-to-end distance, mean-squared displacement (via FFT),
chirality, static structure factor and inter-domain orientation.  Each method
takes an ``(T, N, 3)`` coordinate stack as produced by
:meth:`LoaderMixin.read_frames`.
"""

from __future__ import annotations

import numpy as np


class ShapeMixin:
    """Geometric descriptors of conformation and their time dependence."""

    def gyration_radius(self, xyz):
        """Per-frame radius of gyration; returns shape ``(T,)``."""
        rcm = np.mean(xyz, axis=1, keepdims=True)
        deviation = xyz - np.tile(rcm, (xyz.shape[1], 1))
        return np.sqrt(np.mean(np.linalg.norm(deviation, axis=2) ** 2, axis=1))

    def end_to_end(self, xyz):
        """Distance between the first and last bead, per frame ``(T,)``."""
        xyz = np.asarray(xyz)
        return np.linalg.norm(xyz[:, -1, :] - xyz[:, 0, :], axis=1)

    def end_to_end_across(self, xyz, idx_left, idx_right):
        """End-to-end distance across a specific pair, with quartile stats."""
        xyz = np.asarray(xyz)
        d = np.linalg.norm(xyz[:, idx_left, :] - xyz[:, idx_right, :], axis=1)
        q25, q50, q75 = np.percentile(d, [25, 50, 75])
        stats = {"median": float(q50), "iqr": float(q75 - q25),
                 "q25": float(q25), "q75": float(q75)}
        return d, stats

    def ks_end_to_end(self, d_a, d_b):
        """Two-sample Kolmogorov-Smirnov test between two distance distributions."""
        from scipy.stats import ks_2samp
        D, p = ks_2samp(d_a, d_b, alternative="two-sided", mode="auto")
        return {"D": float(D), "p": float(p)}

    # ------------------------------------------------------------------ #
    #  Mean-squared displacement (FFT based, Weiner-Khinchin)
    # ------------------------------------------------------------------ #
    def mean_squared_displacement(self, xyz):
        """MSD of every bead over the trajectory; returns shape ``(N, T)``."""
        per_bead = [self._msd_single(xyz[:, b, :]) for b in range(xyz.shape[1])]
        return np.array(per_bead)

    def _autocorr_fft(self, x):
        n = len(x)
        F = np.fft.fft(x, n=2 * n)
        result = np.fft.ifft(F * F.conjugate())
        result = result[:n].real
        return result / (n - np.arange(0, n))

    def _msd_single(self, r):
        n = len(r)
        squares = np.square(r).sum(axis=1)
        squares = np.append(squares, 0)
        s2 = sum(self._autocorr_fft(r[:, i]) for i in range(r.shape[1]))
        q = 2 * squares.sum()
        s1 = []
        for m in range(n):
            q = q - squares[m - 1] - squares[n - m]
            s1.append(q / (n - m))
        return np.array(s1) - 2 * s2

    # ------------------------------------------------------------------ #
    #  Chirality
    # ------------------------------------------------------------------ #
    def chirality(self, xyz, neig_beads=4):
        """Local chirality parameter :math:`\\Psi` per bead, per frame."""
        psi = []
        for frame in range(len(xyz)):
            coords = xyz[frame]
            per_bead = []
            for i in range(0, np.shape(xyz)[0] - np.ceil(1.25 * neig_beads).astype("int")):
                a = i
                b = int(np.round(i + 0.5 * neig_beads))
                c = int(np.round(i + 0.75 * neig_beads))
                d = int(np.round(i + 1.25 * neig_beads))

                AB = coords[b] - coords[a]
                CD = coords[d] - coords[c]
                E = (coords[b] - coords[a]) / 2.0 + coords[a]
                F = (coords[d] - coords[c]) / 2.0 + coords[c]
                per_bead.append(np.dot((F - E), np.cross(CD, AB))
                                / (np.linalg.norm(F - E) * np.linalg.norm(AB)
                                   * np.linalg.norm(CD)))
            psi.append(per_bead)
        return np.asarray(psi)

    # ------------------------------------------------------------------ #
    #  Structure factor
    # ------------------------------------------------------------------ #
    def structure_factor(self, xyz, q_range=(0.1, 5.0), n_q=50, n_directions=30):
        """Direction-averaged static structure factor S(q) for one frame."""
        N = xyz.shape[0]
        q_vals = np.linspace(q_range[0], q_range[1], n_q)
        s_q = np.zeros(n_q)

        for i, q_mag in enumerate(q_vals):
            samples = []
            for _ in range(n_directions):
                phi = np.random.uniform(0, 2 * np.pi)
                cos_t = np.random.uniform(-1, 1)
                sin_t = np.sqrt(1 - cos_t ** 2)
                q_vec = q_mag * np.array([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t])
                phase = np.exp(1j * np.dot(xyz, q_vec))
                rho_q = np.sum(phase)
                samples.append(np.abs(rho_q) ** 2 / N)
            s_q[i] = np.mean(samples) / N
        return q_vals, s_q

    # ------------------------------------------------------------------ #
    #  Inter-domain orientation
    # ------------------------------------------------------------------ #
    def domain_orientation_angle(self, xyz, domainA_idx, domainB_idx):
        """Angle (deg) between principal inertia axes of two domains, per frame."""
        xyz = np.asarray(xyz)
        A = np.asarray(domainA_idx, dtype=int)
        B = np.asarray(domainB_idx, dtype=int)

        def principal_axis(coords):
            centred = coords - coords.mean(axis=0, keepdims=True)
            inertia = np.zeros((3, 3))
            for r in centred:
                inertia += np.outer(r, r)
            vals, vecs = np.linalg.eigh(inertia)
            return vecs[:, np.argmax(vals)]

        angles = []
        for t in range(xyz.shape[0]):
            vA = principal_axis(xyz[t, A, :])
            vB = principal_axis(xyz[t, B, :])
            cos_ang = np.clip(np.abs(np.dot(vA, vB)
                              / (np.linalg.norm(vA) * np.linalg.norm(vB))), 0.0, 1.0)
            angles.append(np.degrees(np.arccos(cos_ang)))
        angles = np.asarray(angles, float)
        return angles, {"mean_deg": float(np.nanmean(angles)),
                        "std_deg": float(np.nanstd(angles))}
