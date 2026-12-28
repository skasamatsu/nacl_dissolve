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

            for script in (SCRIPT, SCRIPT.with_name("practice.py")):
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
            self.assertEqual(len(data), 40)
            self.assertEqual(data[0]["O"], "1")
            self.assertEqual(data[24]["opposite_except_partner"], "0")
            self.assertEqual(data[24]["opposite_total"], "1")
            self.assertAlmostEqual(float(data[24]["dz_A"]), 6)
            self.assertAlmostEqual(float(rows("pair.csv")[6]["distance_A"]), 2.8)
            self.assertTrue(
                any(
                    r["center_idx"] == "0"
                    and r["neighbor_idx"] == "8"
                    and r["frame"] == "0"
                    for r in rows("neighbors.csv")
                )
            )
            with np.load(out / "density.npz") as h:
                for el, n in [("O", 2), ("H", 4)]:
                    self.assertAlmostEqual(h[el].sum() * 0.4 * 0.4 * 20, n)
            traj = read(root / "toy.extxyz", ":")
            for k, a in enumerate(traj):
                a.translate([0.1 * k, 0, 0.2 * k])
                a.wrap()
            write(root / "toy.traj", traj)
            src = (out / "analyze_settings.txt").read_text().split("FILE = ")[-1]
            (Path(tmp) / "settings.py").write_text(
                "FILE = " + src.replace("toy.extxyz", "toy.traj")
            )
            run("check")
            run("analyze")
            self.assertAlmostEqual(float(rows("series.csv")[24]["dz_A"]), 6)
