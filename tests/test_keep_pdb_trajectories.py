"""getTrajectoryFiles / getEquilibrationTrajectoryFiles with convert_pdb, and exact-coordinate
frame loading from PDB trajectories (no XTC rounding)."""
import os

import numpy as np
import pandas as pd

from pele_analysis import pele_read, pele_trajectory

# 12 atoms: XTC only applies its precision grid above 9 atoms (smaller systems are stored raw)
_BASE = [(1.234 + 1.1 * i, 5.678 - 0.7 * i, 9.012 + 0.3 * i) for i in range(12)]
COORDS = [[tuple(round(c, 3) for c in a) for a in _BASE],
          [tuple(round(c + 0.001 * (k + 1), 3) for k, c in enumerate(a)) for a in _BASE]]


def _pdb_text():
    out = []
    for m, frame in enumerate(COORDS, start=1):
        out.append("MODEL     %4d" % m)
        for i, (x, y, z) in enumerate(frame, start=1):
            out.append("ATOM  %5d  CA  ALA A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C"
                       % (i, i, x, y, z))
        out.append("ENDMDL")
    out.append("END")
    return "\n".join(out) + "\n"


def _output(tmp_path, folder="0"):
    d = tmp_path / "output" / folder
    d.mkdir(parents=True)
    (d / "trajectory_1.pdb").write_text(_pdb_text())
    (d / "report_1").write_text("#Task Step numberOfAcceptedPeleSteps\n")
    return str(tmp_path / "output"), d


def test_no_conversion_returns_pdb_and_writes_nothing(tmp_path):
    out, d = _output(tmp_path)
    files = pele_read.getTrajectoryFiles(out, convert_pdb=False)
    assert files == {0: {1: str(d / "trajectory_1.pdb")}}
    assert sorted(os.listdir(d)) == ["report_1", "trajectory_1.pdb"]


def test_default_still_converts_and_removes_pdb(tmp_path):
    out, d = _output(tmp_path)
    files = pele_read.getTrajectoryFiles(out)
    assert files == {0: {1: str(d / "trajectory_1.xtc")}}
    assert not (d / "trajectory_1.pdb").exists()


def test_no_conversion_prefers_pdb_over_existing_xtc(tmp_path):
    out, d = _output(tmp_path)
    (d / "trajectory_1.xtc").write_bytes(b"")
    assert pele_read.getTrajectoryFiles(out, convert_pdb=False)[0][1].endswith(".pdb")


def test_equilibration_no_conversion(tmp_path):
    out, d = _output(tmp_path, folder="equilibration_1")
    files = pele_read.getEquilibrationTrajectoryFiles(out, convert_pdb=False)
    assert files == {1: {1: str(d / "trajectory_1.pdb")}}
    assert (d / "trajectory_1.pdb").exists() and not (d / "trajectory_1.xtc").exists()


def _frames(files):
    idx = pd.MultiIndex.from_tuples([(0, 1, 0), (0, 1, 1)],
                                    names=["Epoch", "Trajectory", "Accepted Pele Steps"])
    return pele_trajectory.loadTrajectoryFrames(pd.DataFrame(index=idx), files, None)


def test_pdb_frames_keep_exact_coordinates(tmp_path):
    out, d = _output(tmp_path)
    traj = _frames(pele_read.getTrajectoryFiles(out, convert_pdb=False))
    assert np.abs(traj.xyz * 10 - np.array(COORDS)).max() < 1e-5      # Angstrom


def test_xtc_frames_are_rounded(tmp_path):
    out, d = _output(tmp_path)
    files = pele_read.getTrajectoryFiles(out)
    top = str(tmp_path / "top.pdb")
    (tmp_path / "top.pdb").write_text(_pdb_text().split("ENDMDL")[0] + "ENDMDL\nEND\n")
    idx = pd.MultiIndex.from_tuples([(0, 1, 0), (0, 1, 1)],
                                    names=["Epoch", "Trajectory", "Accepted Pele Steps"])
    traj = pele_trajectory.loadTrajectoryFrames(pd.DataFrame(index=idx), files, top)
    err = np.abs(traj.xyz * 10 - np.array(COORDS)).max()
    assert 1e-4 < err <= 0.0051                                       # the 0.01 A grid
