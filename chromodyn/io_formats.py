"""Readers and writers for the chromosome coordinate file zoo.

Input  : ``.pdb`` and ``.ndb`` coordinate files, plus loop-anchor lists.
Output : ``.xyz``, ``.pdb`` snapshots and a streaming
         ``.cndb`` (HDF5) trajectory container.

None of these helpers touch OpenMM; they trade purely in numpy arrays and the
chain map produced by :mod:`chromodyn.geometry`.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import h5py
import numpy as np

# Map a PDB residue name back onto a chromatin annotation class.
_RESIDUE_TO_TYPE = {
    "ASP": "A1", "GLU": "A2", "HIS": "B1",
    "LYS": "B2", "ARG": "B3", "ASN": "NA",
}
_TYPE_TO_RESIDUE = {"A1": "ASP", "A2": "GLU", "B1": "HIS",
                    "B2": "LYS", "B3": "ARG", "B4": "ARG", "NA": "ASN"}
_CODE_TO_TYPE = {0: "A1", 1: "A2", 2: "B1", 3: "B2", 4: "B3", 5: "B4", 6: "NA"}


def _residue_to_type(residue: str) -> str:
    return _RESIDUE_TO_TYPE.get(residue, "NA")


# --------------------------------------------------------------------------- #
#  Readers
# --------------------------------------------------------------------------- #
def read_ndb(files: Sequence[str]):
    """Load one or more ``.ndb`` files.

    Returns ``(coords, chains, per_bead_types, distinct_types)``.
    """
    xs, ys, zs, labels, chains = [], [], [], [], []
    start = 0
    running = 0

    for path in files:
        with open(path, "r") as handle:
            for raw in handle.read().splitlines():
                row = raw.split()
                if row[0] == "CHROM":
                    xs.append(float(row[5]))
                    ys.append(float(row[6]))
                    zs.append(float(row[7]))
                    labels.append(row[2])
                    running += 1
                elif row[0] in ("TER", "END"):
                    break
        chains.append((start, running - 1, 0))
        start = running

    if set(labels) == {"SQ"}:
        labels = ["bead{:}".format(i) for i in range(1, len(labels) + 1)]

    coords = np.vstack([xs, ys, zs]).T
    return coords, chains, labels, list(set(labels))


def read_pdb(files: Sequence[str], sequence_files: Optional[Sequence[str]] = None):
    """Load ``.pdb`` coordinate files, optionally overriding the annotation.

    Returns ``(coords, chains, per_bead_types, distinct_types)``.
    """
    xs, ys, zs, labels, chains = [], [], [], [], []
    start = 0
    running = 0

    for path in files:
        with open(path, "r") as handle:
            lines = handle.read().splitlines()
        for k in range(len(lines)):
            try:
                float(lines[k].split()[5])
                float(lines[k].split()[6])
                float(lines[k].split()[7])
                cols = lines[k].split()
            except (ValueError, IndexError):
                cols = [str(lines[k][0:6]).split()[0], lines[k][6:11],
                        lines[k][12:6], lines[k][17:20], lines[k][22:26],
                        lines[k][30:38], lines[k][38:46], lines[k][46:54]]
            if cols[0] == "ATOM":
                xs.append(float(cols[5]))
                ys.append(float(cols[6]))
                zs.append(float(cols[7]))
                labels.append(_residue_to_type(cols[3]))
                running += 1
        chains.append((start, running - 1, 0))
        start = running

    if sequence_files is not None:
        if len(sequence_files) != len(files):
            raise ValueError("one sequence file is required per coordinate file")
        labels = []
        for seq_path in sequence_files:
            with open(seq_path, "r") as handle:
                for line in handle:
                    labels.append(line.split()[1])

    if len(labels) != len(xs):
        raise ValueError("annotation length does not match coordinate count")

    coords = np.vstack([xs, ys, zs]).T
    return coords, chains, labels, list(set(labels))


def read_loop_anchors(files: Sequence[str], chains) -> List[List[int]]:
    """Read loop-anchor index pairs, shifting them onto absolute bead indices."""
    anchors: List[List[int]] = []
    for path, chain in zip(files, chains):
        with open(path, "r") as handle:
            rows = handle.read().splitlines()
        offset = int(chain[0])
        for row in rows:
            a, b = row.split()[:2]
            anchors.append([int(a) + offset, int(b) + offset])
    return anchors


# --------------------------------------------------------------------------- #
#  Writers
# --------------------------------------------------------------------------- #
def write_xyz(filepath: str, data: np.ndarray) -> None:
    lines = [str(len(data)) + "\n"]
    for bead in data:
        lines.append("{0:.3f} {1:.3f} {2:.3f}\n".format(*bead))
    with open(filepath, "w") as handle:
        handle.writelines(lines)


def write_pdb(folder: str, name: str, step: int, chains, per_bead_types,
              data: np.ndarray) -> None:
    atom = ("ATOM  {0:5d} {1:^4s}{2:1s}{3:3s} {4:1s}{5:4d}{6:1s}   "
            "{7:8.3f}{8:8.3f}{9:8.3f}{10:6.2f}{11:6.2f}          {12:>2s}{13:2s}")
    ter = "TER   {0:5d}      {1:3s} {2:1s}{3:4d}{4:1s}"
    model = "MODEL     {0:4d}"
    title = "TITLE     {0:70s}"
    residue = dict(_TYPE_TO_RESIDUE)

    for idx, chain in enumerate(chains):
        filepath = os.path.join(folder, "{0}_{1}_block{2}.pdb".format(name, idx, step))
        block = data[chain[0]:chain[1] + 1]
        labels = per_bead_types[chain[0]:chain[1] + 1]

        out = [title.format("{0} - chain {1}".format(name, idx)), model.format(0)]
        counter = 1
        last = "GLY"
        for label, bead in zip(labels, block):
            residue.setdefault(label, "GLY")
            last = residue[label]
            out.append(atom.format(counter, "CA", "", last, "", counter, "",
                                   bead[0], bead[1], bead[2], 1.00, 0.00, "C", ""))
            counter += 1
        out.append(ter.format(counter, last, "", counter, ""))
        out.append("ENDMDL")
        np.savetxt(filepath, out, fmt="%s")


def write_gro(folder: str, name: str, step: int, chains, per_bead_types,
              data: np.ndarray) -> None:
    row_fmt = "{0:5d}{1:5s}{2:5s}{3:5d}{4:8.3f}{5:8.3f}{6:8.3f}"
    box_fmt = "{0:10.5f}{1:10.5f}{2:10.5f}"
    residue = dict(_TYPE_TO_RESIDUE)
    atom_name = {k: "CA" for k in _TYPE_TO_RESIDUE}

    for idx, chain in enumerate(chains):
        filepath = os.path.join(folder, "{0}_{1}_block{2}.gro".format(name, idx, step))
        block = data[chain[0]:chain[1] + 1]
        labels = per_bead_types[chain[0]:chain[1] + 1]

        out = ["{0}_{1}".format(name, idx), len(block)]
        counter = 1
        for label, bead in zip(labels, block):
            residue.setdefault(label, "GLY")
            atom_name.setdefault(label, "CA")
            out.append(str(row_fmt.format(counter, residue[label], atom_name[label],
                                          counter, float(bead[0]), float(bead[1]),
                                          float(bead[2]))))
            counter += 1
        out.append(str(box_fmt.format(0.0, 0.0, 0.0)))
        np.savetxt(filepath, out, fmt="%s")


def write_ndb(folder: str, name: str, step: int, chains, per_bead_types,
              data: np.ndarray, distinct_types=None, total_beads=None,
              loop_anchors=None) -> None:
    body = ("{0:6s} {1:8d} {2:2s} {3:6s} {4:4s} {5:8d} {6:8.3f} {7:8.3f} "
            "{8:8.3f} {9:10d} {10:10d} {11:8.3f}")
    header = "{0:6s}    {1:40s}{2:9s}   {3:4s}"
    title = "{0:6s}  {1:2s}{2:80s}"
    author = "{0:6s}  {1:2s}{2:79s}"
    expdata = "{0:6s}  {1:2s}{2:79s}"
    seqchr = "{0:6s} {1:3d} {2:2s} {3:5d}  {4:69s}"
    loops = "{0:6s}{1:6d} {2:6d}"

    def chunk(seq, n):
        n = max(1, n)
        return [seq[i:i + n] for i in range(0, len(seq), n)]

    for idx, chain in enumerate(chains):
        filepath = os.path.join(folder, "{0}_{1}_block{2}.ndb".format(name, idx, step))
        block = data[chain[0]:chain[1] + 1]

        out = [
            header.format("HEADER", "NDB File genereted by chromodyn", " ", " "),
            title.format("TITLE ", "  ", "A Scalable Computational Approach for "),
            title.format("TITLE ", "2 ", "Simulating Complexes of Multiple Chromosomes"),
            expdata.format("EXPDTA", "  ", "Cell Line  @50k bp resolution"),
            expdata.format("EXPDTA", "  ", "Simulation - chromodyn"),
            author.format("AUTHOR", "  ", "chromodyn"),
        ]

        seq = per_bead_types[chain[0]:chain[1] + 1]
        if distinct_types is not None and total_beads is not None:
            if len(distinct_types) == total_beads:
                seq = ["SQ" for _ in range(len(per_bead_types))]

        for num, line in enumerate(chunk(seq, 23)):
            out.append(seqchr.format("SEQCHR", num + 1, "C1", len(seq), " ".join(line)))
        out.append("MODEL 1")

        for i, bead in enumerate(block):
            out.append(body.format("CHROM", i + 1, seq[i], " ", "C1", i + 1,
                                   bead[0], bead[1], bead[2],
                                   int(i * 50000) + 1, int(i * 50000 + 50000), 0))
        out.append("END")

        if loop_anchors is not None:
            local = sorted(loop_anchors[chain[0]:chain[1] + 1])
            for pair in local:
                out.append(loops.format("LOOPS", pair[0], pair[1]))

        np.savetxt(filepath, out, fmt="%s")


# --------------------------------------------------------------------------- #
#  Streaming HDF5 trajectory container (.cndb)
# --------------------------------------------------------------------------- #
class CndbTrajectory:
    """Per-chain HDF5 writer mirroring the legacy ``.cndb`` storage."""

    def __init__(self):
        self._handles: List[h5py.File] = []

    def open(self, folder: str, filename: str, chains, per_bead_types, mode="w"):
        if mode not in ("w", "w-", "r+"):
            raise ValueError("mode must be one of 'w', 'w-', 'r+'")
        if mode == "w-" and any(
                os.path.exists(os.path.join(folder, "{0}_{1}.cndb".format(filename, k)))
                for k in range(len(chains))):
            raise IOError("file already exists; use mode='w' to overwrite")

        self._handles = []
        for k, chain in enumerate(chains):
            path = os.path.join(folder, "{0}_{1}.cndb".format(filename, k))
            handle = h5py.File(path, mode)
            handle["types"] = per_bead_types[chain[0]:chain[1] + 1]
            self._handles.append(handle)
        return self

    def append(self, step: int, chains, data: np.ndarray) -> None:
        for k, chain in enumerate(chains):
            self._handles[k][str(step)] = data[chain[0]:chain[1] + 1]

    def close(self) -> None:
        for handle in self._handles:
            handle.close()

    def __bool__(self) -> bool:
        return bool(self._handles)
