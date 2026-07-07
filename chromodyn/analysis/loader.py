"""Trajectory ingestion: opening .cndb/.ndb files and pulling out frames.

The :class:`LoaderMixin` is the foundation every other mixin builds on — it
populates ``ChromSeq``/``Nbeads``/``Nframes`` and exposes :meth:`read_frames`,
the workhorse that returns an ``(T, N, 3)`` coordinate stack.
"""

from __future__ import annotations

import os

import h5py
import numpy as np

from ._externals import Chrom_utils, require


class LoaderMixin:
    """Open trajectory containers and slice coordinates out of them."""

    def load_cndb(self, filename):
        """Open a ``.cndb`` (or ``.ndb``, auto-converted) trajectory file."""
        stem, ext = os.path.splitext(filename)
        if ext == ".ndb":
            filename = require(Chrom_utils, "Chrom_utils").ndb2cndb(stem)

        self.cndb = h5py.File(filename, "r")

        self.ChromSeq = list(self.cndb["types"])
        self.uniqueChromSeq = set(self.ChromSeq)

        self.dictChromSeq = {}
        for label in self.uniqueChromSeq:
            self.dictChromSeq[label] = [i for i, e in enumerate(self.ChromSeq) if e == label]
            print(label)

        self.Nbeads = len(self.ChromSeq)
        print(self.Nbeads)
        self.Nframes = len(self.cndb.keys()) - 1
        print(self.Nframes)
        return self

    def read_frames(self, filename, frames=(1, None, 1), beadSelection=None, XYZ=(0, 1, 2)):
        """Extract selected beads' coordinates across a frame range.

        Returns an array of shape ``(n_frames, n_selected_beads, len(XYZ))``.
        """
        stem, ext = os.path.splitext(filename)
        if ext == ".ndb":
            filename = require(Chrom_utils, "Chrom_utils").ndb2cndb(stem)

        self.cndb = h5py.File(filename, "r")

        if beadSelection is None:
            selection = np.arange(self.Nbeads)
        else:
            selection = np.array(beadSelection)

        frames = list(frames)
        if frames[1] is None:
            frames[1] = self.Nframes

        stack = []
        for i in range(frames[0], frames[1], frames[2]):
            picked = np.take(np.array(self.cndb[str(i)]), selection, axis=0)
            stack.append(np.take(picked, list(XYZ), axis=1))
        return np.array(stack)

    # back-compat alias so older call sites using ``.xyz(...)`` keep working
    xyz = read_frames

    def read_bead_labels(self, seq_file, beadSelection=None, id_col=0, type_col=1,
                         one_based="auto"):
        """Load per-bead compartment labels from a 2-column sequence file.

        Returns an object array of labels aligned to ``beadSelection`` (or to all
        beads, in file order, when ``beadSelection`` is ``None``).
        """
        bead_ids, labels = [], []
        with open(seq_file, "r") as handle:
            for line in handle:
                line = line.strip()
                if (not line) or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) <= max(id_col, type_col):
                    continue
                try:
                    bid = int(float(parts[id_col]))
                except Exception:  # noqa: BLE001
                    continue
                bead_ids.append(bid)
                labels.append(parts[type_col])

        if not bead_ids:
            raise ValueError("Sequence/type file is empty or invalid: {0}".format(seq_file))

        bead_ids = np.asarray(bead_ids, dtype=int)
        labels = np.asarray(labels, dtype=object)

        if one_based == "auto":
            uniq = np.unique(bead_ids)
            one_based = bool(uniq.min() == 1 and uniq.max() == len(uniq))
        if one_based:
            bead_ids = bead_ids - 1

        n_beads = int(bead_ids.max()) + 1
        full = np.empty(n_beads, dtype=object)
        full[:] = "NA"
        full[bead_ids] = labels

        if beadSelection is None:
            return full
        return full[np.asarray(beadSelection, dtype=int)]

    def __repr__(self):
        return ("<{0}.{1} object at {2}>\nTrajectory holds {3} frames, "
                "{4} beads and types {5}".format(
                    self.__module__, type(self).__name__, hex(id(self)),
                    getattr(self, "Nframes", "?"), getattr(self, "Nbeads", "?"),
                    getattr(self, "uniqueChromSeq", "?")))
