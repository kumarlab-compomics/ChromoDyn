"""Gradient-based refinement of the type-interaction parameters.

:class:`AdamRefiner` ingests an experimental Hi-C contact map, accumulates a
simulated contact map frame by frame, and uses an Adam (optionally
quasi-hyperbolic Adam) update to nudge the Lagrange multipliers toward
agreement.  It is intentionally decoupled from the integration engine — it only
ever sees coordinate arrays handed to :meth:`accumulate`.

Method follows Zhang & Wolynes, "Topology, structures, and energy landscapes of
human chromosomes", PNAS 112.19 (2015): 6062-6067.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
from scipy.spatial import distance

from .config import AdamConfig


class AdamRefiner:
    """Adam optimiser over pairwise crosslink affinities."""

    def __init__(self, config: Optional[AdamConfig] = None, **overrides):
        self.cfg = config or AdamConfig()
        for key, value in overrides.items():
            if hasattr(self.cfg, key):
                setattr(self.cfg, key, value)

        # moment / velocity accumulators (lazy-initialised on first step)
        self._moment = None
        self._velocity = None
        self._t = self.cfg.iteration
        self.n_frames = 0

        # where resumable state is parked between iterations
        base = self.cfg.store_path or "Adam"
        self.store_dir = os.path.join(os.getcwd(), base)
        os.makedirs(self.store_dir, exist_ok=True)

        self._restore()

    # convenience read-only aliases for the legacy attribute names
    @property
    def mu(self):
        return self.cfg.mu

    @property
    def rc(self):
        return self.cfg.rc

    @property
    def contact_sum(self):
        return self._contact_sum

    # ------------------------------------------------------------------ #
    #  Persisted optimiser state
    # ------------------------------------------------------------------ #
    def _persist(self, iteration, moment, velocity):
        if not self.cfg.resume:
            return
        with open(os.path.join(self.store_dir, "iteration.txt"), "w") as f:
            f.write(str(iteration))
        np.savetxt(os.path.join(self.store_dir, "moment.txt"), moment)
        np.savetxt(os.path.join(self.store_dir, "velocity.txt"), velocity)

    def _restore(self):
        if not self.cfg.resume:
            print("Resume disabled (resume=False); starting fresh.")
            return
        marker = os.path.join(self.store_dir, "iteration.txt")
        if not os.path.exists(marker) or os.stat(marker).st_size == 0:
            print("No saved iteration found; starting from iteration 1.")
            self._t = 1
            return
        with open(marker, "r") as f:
            try:
                self._t = int(f.read().strip())
            except ValueError:
                print("Corrupt iteration marker; starting from iteration 1.")
                self._t = 1
        if self._t == 1:
            return
        self._moment = np.loadtxt(os.path.join(self.store_dir, "moment.txt"))
        self._velocity = np.loadtxt(os.path.join(self.store_dir, "velocity.txt"))

    # ------------------------------------------------------------------ #
    #  Hi-C ingestion
    # ------------------------------------------------------------------ #
    def load_hic(self, path, drop_center=False, center_range=(0, 0), normalize=True,
                 floor=0.0, ceiling=1.0, kr_balance=False, skip_neighbors=0):
        """Read a dense Hi-C matrix and convert counts to contact probabilities."""
        ext = os.path.splitext(path)[1]
        raw = np.load(path) if ext == ".npy" else np.loadtxt(path)

        if kr_balance:
            raw = self._knight_ruiz(raw)

        if normalize:
            r = self._normalize(raw)
            for i in range(len(r) - 1):
                top = r[i][i + 1]
                if top != np.max(r[i]):
                    for j in range(len(r[i])):
                        r[i][j] = float(r[i][j] / top) if top != 0.0 else 0.0
                        if r[i][j] > 1.0:
                            r[i][j] = np.mean(np.diag(r, k=i))
            self.exp_map = r + np.transpose(r) + np.diag(np.ones(len(r)))
        else:
            self.exp_map = raw

        if drop_center:
            band = range(center_range[0], center_range[1])
            self.exp_map[band, :] = 0.0
            self.exp_map[:, band] = 0.0

        if floor > 0.0:
            self.exp_map[self.exp_map < floor] = 0.0
        if ceiling < 1.0:
            self.exp_map[self.exp_map > ceiling] = 0.0

        size = len(self.exp_map)
        near = np.abs(np.subtract.outer(np.arange(size), np.arange(size))) <= skip_neighbors
        self.exp_map[near] = 0.0

        self.mask = self.exp_map == 0.0
        self.phi_exp = self.exp_map
        self.reset()

    def _normalize(self, matrix):
        matrix = np.nan_to_num(matrix, nan=0, posinf=0, neginf=0)
        np.fill_diagonal(matrix, 0.0)
        peaks = np.amax(np.triu(matrix), axis=1)
        peaks[peaks == 0] = 1e-7
        upper = np.triu(matrix) / peaks[:, np.newaxis]
        out = upper + np.triu(upper, k=1).T
        np.fill_diagonal(out, 1.0)
        return out

    def _knight_ruiz(self, matrix, tol=1e-5, max_iter=100):
        A = np.array(matrix, dtype=float)
        for _ in range(max_iter):
            rows = np.sqrt(np.sum(A, axis=1))
            A /= rows[:, None]
            cols = np.sqrt(np.sum(A, axis=0))
            A /= cols
            if np.all(np.abs(rows - 1) < tol) and np.all(np.abs(cols - 1) < tol):
                break
        return A

    # ------------------------------------------------------------------ #
    #  Simulated contact accumulation
    # ------------------------------------------------------------------ #
    def reset(self):
        if not hasattr(self, "phi_exp"):
            print("Cannot reset; load a Hi-C map first.")
            return
        self._contact_sum = np.zeros(self.phi_exp.shape)
        self.n_frames = 0

    def accumulate(self, coords):
        """Fold one snapshot's contact probabilities into the running sum."""
        pij = 0.5 * (1.0 + np.tanh(
            self.cfg.mu * (self.cfg.rc - distance.cdist(coords, coords, "euclidean"))))
        self._contact_sum += pij
        self.n_frames += 1

    # ------------------------------------------------------------------ #
    #  Optimiser step
    # ------------------------------------------------------------------ #
    def _step(self, weights, gradient):
        if self._moment is None:
            self._moment = np.zeros(np.shape(gradient))
            self._velocity = np.zeros(np.shape(gradient))

        b1, b2, eps = self.cfg.decay_first, self.cfg.decay_second, self.cfg.epsilon
        self._moment = b1 * self._moment + (1 - b1) * gradient
        self._velocity = b2 * self._velocity + (1 - b2) * (gradient ** 2)

        m_hat = self._moment / (1 - b1 ** self._t)
        v_hat = self._velocity / (1 - b2 ** self._t)

        if self.cfg.flavour == "qh":
            nu1, nu2 = self.cfg.qh_nu1, self.cfg.qh_nu2
            weights = weights - (self.cfg.learning_rate * (
                (1 - nu1) * gradient + nu1 * m_hat)
                / (np.sqrt((1 - nu2) * np.power(gradient, 2) + nu2 * v_hat) + eps))
        else:
            weights = weights - self.cfg.learning_rate * (m_hat / (np.sqrt(v_hat) + eps))

        self._t += 1
        self._persist(self._t, self._moment, self._velocity)
        return weights

    def updated_lambdas(self, lambda_file, frozen=None):
        """Return the refined affinity table for the next iteration."""
        self.phi_sim = self._contact_sum / self.n_frames
        self.phi_sim[self.mask] = 0.0

        gradient = -self.phi_sim + self.phi_exp
        table = pd.read_csv(lambda_file, sep=None, engine="python")
        stepped = self._step(table.values, gradient)

        if frozen is None:
            result = pd.DataFrame(stepped, columns=list(table.columns.values))
        else:
            for pair in frozen:
                self.mask[pair] = True
            blended = np.where(self.mask, table.values, stepped)
            result = pd.DataFrame(blended, columns=list(table.columns.values))

        self.error = (np.sum(np.absolute(
            np.triu(self.phi_sim, k=3) - np.triu(self.phi_exp, k=3)))
            / np.sum(np.triu(self.phi_exp, k=3)))
        return result
