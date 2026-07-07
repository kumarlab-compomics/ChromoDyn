"""Maximum-entropy (inverse-covariance) parameter refinement.

:class:`MaxEntRefiner` is an alternative to the Adam optimiser: it estimates
Lagrange multipliers by inverting the contact-probability covariance matrix
(a maximum-entropy / iterative-Boltzmann style update), separately for the
type-to-type interactions and for the ideal-chromosome sequence-distance term.

Method follows Zhang & Wolynes, PNAS 112.19 (2015): 6062-6067.
"""

from __future__ import annotations

import itertools
import os
import random

import numpy as np
import pandas as pd
import scipy as sc
from scipy.spatial import distance
from scipy.stats import pearsonr


class MaxEntRefiner:
    """Inverse-covariance refinement of crosslink affinities and IC profile."""

    def __init__(self, ChromSeq="chr_beads.txt", TypesTable=None, mu=3.22, rc=1.78,
                 cutoff=0.0, IClist=None, dinit=3, dend=200):
        self.ChromSeq = self._read_sequence(ChromSeq)
        self.size = len(self.ChromSeq)
        self.P = np.zeros((self.size, self.size))
        self.Pold = np.zeros((self.size, self.size))
        self.r_cut = rc
        self.mu = mu

        table = pd.read_csv(TypesTable, sep=None, engine="python")
        self.header_types = list(table.columns.values)
        self.diff_types = set(self.ChromSeq)

        if not self.diff_types.issubset(set(self.header_types)):
            missing = [t for t in self.diff_types if t not in set(self.header_types)]
            raise ValueError("Types: {0} are not present in TypesTables: {1}\n".format(
                missing, self.header_types))

        self.lambdas_old = np.triu(table.values) + np.triu(table.values, k=1).T
        self.n_types = len(self.diff_types)
        self.n_inter = int(self.n_types * (self.n_types - 1) / 2 + self.n_types)
        self.Pold_type = np.zeros((self.n_types, self.n_types))
        self.PiPj_type = np.zeros((self.n_inter, self.n_inter))
        self.Nframes = 0
        self.PiPj_IC = np.zeros((dend - dinit, dend - dinit))
        self.dinit = dinit
        self.dend = dend
        self.cutoff = cutoff

        if IClist is not None:
            try:
                open(str(IClist), "r").close()
                self.IClist = IClist
            except IOError:
                print("Error opening the Ideal Chromosome interactions file!")

    # ------------------------------------------------------------------ #
    #  Sequence / matrix helpers
    # ------------------------------------------------------------------ #
    def _read_sequence(self, filename):
        labels = []
        with open(filename, "r") as handle:
            for line in handle.read().splitlines():
                labels.append(line.split()[1])
        return np.array(labels)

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

    def _normalize(self, matrix):
        matrix = np.nan_to_num(matrix, nan=0, posinf=0, neginf=0)
        np.fill_diagonal(matrix, 0.0)
        peaks = np.amax(np.triu(matrix), axis=1)
        peaks[peaks == 0] = 1e-7
        upper = np.triu(matrix) / peaks[:, np.newaxis]
        out = upper + np.triu(upper, k=1).T
        np.fill_diagonal(out, 1.0)
        return out

    # ------------------------------------------------------------------ #
    #  Experimental Hi-C ingestion
    # ------------------------------------------------------------------ #
    def load_hic(self, HiC, centerRemove=False, centrange=(0, 0), norm=True,
                 cutoff_low=0.0, cutoff_high=1.0, KR=False, neighbors=0):
        """Read and normalise the experimental Hi-C map into ``expHiC``/``phi_exp``."""
        ext = os.path.splitext(HiC)[1]
        allmap = np.load(HiC) if ext == ".npy" else np.loadtxt(HiC)

        if KR:
            allmap = self._knight_ruiz(allmap)

        if norm:
            r = self._normalize(allmap)
            for i in range(len(r) - 1):
                top = r[i][i + 1]
                if top != np.max(r[i]):
                    for j in range(len(r[i])):
                        r[i][j] = float(r[i][j] / top) if top != 0.0 else 0.0
                        if r[i][j] > 1.0:
                            r[i][j] = 0.5
            self.expHiC = r + np.transpose(r) + np.diag(np.ones(len(r)))
        else:
            self.expHiC = allmap

        if centerRemove:
            band = range(centrange[0], centrange[1])
            self.expHiC[band, :] = 0.0
            self.expHiC[:, band] = 0.0
        if cutoff_low > 0.0:
            self.expHiC[self.expHiC < cutoff_low] = 0.0
        if cutoff_high < 1.0:
            self.expHiC[self.expHiC > cutoff_high] = 0.0

        M = self.expHiC
        near = np.abs(np.subtract.outer(np.arange(len(M)), np.arange(len(M)))) <= neighbors
        M[near] = 0.0
        self.expHiC = M
        self.mask = self.expHiC == 0.0
        self.phi_exp = self.expHiC

    # ------------------------------------------------------------------ #
    #  Ideal-chromosome (sequence-distance) accumulation and update
    # ------------------------------------------------------------------ #
    def accumulate_ic(self, state):
        """Fold one frame's contacts into the ideal-chromosome statistics."""
        dmax = self.dend - self.dinit
        self.Pold += self.P
        self.P = 0.5 * (1.0 + np.tanh(self.mu * (self.r_cut - distance.cdist(state, state, "euclidean"))))
        self.P[self.P < self.cutoff] = 0.0

        Pi = np.array([])
        for i in range(dmax):
            Pi = np.append(Pi, np.mean(np.diagonal(self.P, offset=(i + self.dinit))))
        self.PiPj_IC += np.outer(Pi, Pi)
        self.Nframes += 1

    def _sim_profile_ic(self):
        dmax = self.dend - self.dinit
        phi = np.zeros(dmax)
        Pmean = self.Pold / self.Nframes
        for i in range(dmax):
            phi[i] = np.mean(np.diagonal(Pmean, offset=(i + self.dinit)))
        return phi

    def _sim_pipj_ic(self):
        return self.PiPj_IC / self.Nframes

    def _exp_profile_ic(self):
        dmax = self.dend - self.dinit
        phi = np.zeros(dmax)
        for i in range(dmax):
            phi[i] = np.mean(np.diagonal(self.expHiC, offset=(i + self.dinit)))
        return phi

    def ideal_chromosome_lambdas(self, exp_map="file.dense", damp=3 * 10 ** -7, write_error=True):
        """Maximum-entropy update of the ideal-chromosome interaction profile."""
        dmax = self.dend - self.dinit
        self.load_hic(exp_map)

        phi_exp = self._exp_profile_ic()
        phi_sim = self._sim_profile_ic()
        g = -phi_sim + phi_exp

        B = np.zeros((dmax, dmax))
        pipj = self._sim_pipj_ic()
        for i, j in itertools.product(range(dmax), range(dmax)):
            B[i, j] = pipj[i, j] - (phi_sim[i] * phi_sim[j])

        self.lambdas_new = np.dot(sc.linalg.pinv(B), g)
        self.lambdas_old = np.genfromtxt(str(self.IClist))
        lambdas_final = self.lambdas_old[:dmax] - damp * self.lambdas_new

        if write_error:
            self.tolerance = np.sum(np.absolute(g)) / np.sum(phi_exp)
            self.pearson = self._pearson()
            with open("tolerance_and_pearson_IC", "a") as tf:
                tf.write("Tolerance: %f  Pearson's Correlation: %f\n" % (self.tolerance, self.pearson))
        return lambdas_final

    # ------------------------------------------------------------------ #
    #  Type-to-type accumulation and update
    # ------------------------------------------------------------------ #
    def accumulate_types(self, state):
        """Fold one frame's contacts into the type-to-type statistics."""
        n = int(self.n_types)
        p_instant = np.zeros((n, n))
        interaction = {}
        ind = np.triu_indices(n)
        for tt in self.header_types:
            interaction[tt] = [i for i, e in enumerate(self.ChromSeq) if e == tt]

        self.Pold += self.P
        self.P = 0.5 * (1.0 + np.tanh(self.mu * (self.r_cut - distance.cdist(state, state, "euclidean"))))
        self.P[self.P < self.cutoff] = 0.0

        vec = []
        for pcount, q in enumerate(itertools.combinations_with_replacement(interaction.keys(), r=2)):
            p_instant[ind[0][pcount], ind[1][pcount]] = np.average(
                self.P[np.ix_(interaction[q[0]], interaction[q[1]])])
            vec.append(p_instant[ind[0][pcount], ind[1][pcount]])
        vec = np.array(vec)

        self.Pold_type += p_instant
        self.PiPj_type += np.outer(vec, vec)
        self.Nframes += 1

    def _exp_profile_types(self):
        n = int(self.n_types)
        phi = np.zeros((n, n))
        interaction = {}
        ind = np.triu_indices(n)
        print("n: {0}".format(n))
        print("phi.shape: {0}".format(phi.shape))
        for tt in self.header_types:
            interaction[tt] = [i for i, e in enumerate(self.ChromSeq) if e == tt]

        for pcount, q in enumerate(itertools.combinations_with_replacement(interaction.keys(), r=2)):
            nt = 0
            for i, j in itertools.product(interaction[q[0]], interaction[q[1]]):
                phi[ind[0][pcount], ind[1][pcount]] += self.expHiC[i, j]
                nt += 1
            phi[ind[0][pcount], ind[1][pcount]] = phi[ind[0][pcount], ind[1][pcount]] / nt
        return phi

    def _sim_profile_types(self):
        return self.Pold_type / self.Nframes

    def _sim_pipj_types(self):
        return self.PiPj_type / self.Nframes

    def simulated_hic(self):
        """Trajectory-averaged simulated contact map accumulated so far."""
        return self.Pold / self.Nframes

    def _pearson(self):
        r1 = self.simulated_hic()
        r2 = self.expHiC
        for r in (r1, r2):
            r[np.isinf(r)] = 0.0
            r[np.isnan(r)] = 0.0
            r[r <= 0.001] = 0.0
        np.fill_diagonal(r1, 0.0)
        np.fill_diagonal(r2, 0.0)

        seed = 100
        random.seed(seed)
        a1 = r1[np.triu_indices(np.shape(r1)[0])]
        random.seed(seed)
        a2 = r2[np.triu_indices(np.shape(r1)[0])]
        return pearsonr(a1, a2)[0]

    def type_lambdas(self, exp_map, damp=5 * 10 ** -7, write_error=True):
        """Maximum-entropy update of the type-to-type lambda matrix."""
        self.load_hic(exp_map)

        phi_exp = np.nan_to_num(self._exp_profile_types())
        if np.isnan(phi_exp).any():
            raise ValueError("NaN values found in phi_exp")
        phi_sim = self._sim_profile_types()
        if np.isnan(phi_sim).any():
            raise ValueError("NaN values found in phi_sim")
        g = -phi_sim + phi_exp

        pipj = self._sim_pipj_types()
        if np.isnan(pipj).any():
            raise ValueError("NaN values found in PiPj_mean")

        ind = np.triu_indices(self.n_types)
        phi_sim_linear = []
        for pcount, _ in enumerate(itertools.combinations_with_replacement(range(self.n_types), r=2)):
            phi_sim_linear.append(phi_sim[ind[0][pcount], ind[1][pcount]])
        phi_sim_linear = np.array(phi_sim_linear)
        if np.isnan(phi_sim_linear).any():
            raise ValueError("NaN values found in phi_sim_linear")

        B = pipj - np.outer(phi_sim_linear, phi_sim_linear)
        if np.isnan(B).any():
            raise ValueError("NaN values found in B")
        invB = sc.linalg.pinv(B)
        if np.isnan(invB).any():
            raise ValueError("NaN values found in invB")

        if write_error:
            tolerance = np.sum(np.absolute(g)) / np.sum(phi_exp)
            pearson = self._pearson()
            with open("tolerance_and_pearson_types", "a") as tf:
                tf.write("Tolerance: %f  Pearson's Correlation: %f\n" % (tolerance, pearson))

        g_vec = []
        for pcount, _ in enumerate(itertools.combinations_with_replacement(range(self.n_types), r=2)):
            g_vec.append(g[ind[0][pcount], ind[1][pcount]])
        g_vec = np.array(g_vec)
        if np.isnan(g_vec).any():
            raise ValueError("NaN values found in g_vec")

        lambdas = np.matmul(invB, g_vec)
        if np.isnan(lambdas).any():
            raise ValueError("NaN values found in lambdas")

        self.lambdas_new = np.zeros((self.n_types, self.n_types))
        inds = np.triu_indices_from(self.lambdas_new)
        self.lambdas_new[inds] = lambdas
        self.lambdas_new[(inds[1], inds[0])] = lambdas

        lambdas_final = self.lambdas_old - damp * self.lambdas_new
        if np.isnan(lambdas_final).any():
            raise ValueError("NaN values found in lambdas_final")
        return pd.DataFrame(lambdas_final, columns=self.header_types)
