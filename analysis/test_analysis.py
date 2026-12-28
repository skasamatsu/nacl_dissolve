"""python -m unittest -v で実行。実データも設定も変更しない。"""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from ase.io import read, write

SCRIPT = Path(__file__).resolve().with_name("analyze.py")


class TestAnalysis(unittest.TestCase):
    def test_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            import shutil

            for script in (
                SCRIPT,
                SCRIPT.with_name("practice.py"),
                SCRIPT.with_name("toy.extxyz"),
            ):
                shutil.copy(script, tmp)

            def run(task):
                subprocess.run([sys.executable, SCRIPT.name, task], cwd=tmp, check=True)

            run("practice")
            root = Path(tmp) / "practice"
            out = root / "output"

            def rows(name):
                with (out / name).open() as f:
                    return list(csv.DictReader(f))

            data = rows("series.csv")
            self.assertEqual(len(data), 41 * 4)
            na = [r for r in data if r["idx"] == "0"]
            for k, cl, other, oxygen in [(0, 4, 3, 1), (20, 0, 0, 2), (40, 0, 0, 4)]:
                self.assertEqual(
                    [
                        int(na[k][key])
                        for key in ("opposite_total", "opposite_except_partner", "O")
                    ],
                    [cl, other, oxygen],
                )
            self.assertAlmostEqual(float(na[-1]["dz_A"]), 6)
            self.assertAlmostEqual(
                float(rows("pair.csv")[40]["distance_A"]), np.hypot(2.8, 6)
            )
            self.assertEqual(
                [
                    int(r["neighbor_idx"])
                    for r in rows("neighbors.csv")
                    if r["frame"] == "40"
                    and r["center_idx"] == "0"
                    and r["pair"] == "Na-O"
                ],
                [90, 93, 96, 99],
            )
            with np.load(out / "density.npz") as h:
                for el, n in [("O", 4), ("H", 8)]:
                    self.assertAlmostEqual(h[el].sum() * 0.4 * 0.4 * 16.8, n)
            traj = read(Path(tmp) / "toy.extxyz", ":")
            from practice import make_frame

            self.assertEqual(len(traj), 41)
            for k, a in enumerate(traj):
                np.testing.assert_allclose(
                    a.positions, make_frame(k).positions, atol=1e-7
                )
                np.testing.assert_array_equal(a.arrays["id"], np.arange(1, 103))
                np.testing.assert_allclose(
                    a.get_distances(0, range(102)),
                    a.get_distances(0, range(102), mic=True),
                )
            for k, a in enumerate(traj):
                a.translate([0.1 * k, 0, 0.2 * k])
                a.wrap()
            write(Path(tmp) / "toy.traj", traj)
            src = (out / "analyze_settings.txt").read_text().split("FILE = ")[-1]
            (Path(tmp) / "settings.py").write_text(
                "FILE = " + src.replace("toy.extxyz", "toy.traj")
            )
            run("check")
            run("analyze")
            self.assertAlmostEqual(float(rows("series.csv")[-4]["dz_A"]), 6)
