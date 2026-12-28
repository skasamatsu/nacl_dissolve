"""算術確認用の人工座標。MDではない。"""

from pathlib import Path
from ase import Atoms
from ase.io import write

root = Path("practice")
root.mkdir(exist_ok=True)
frames = []
for i in range(10):
    dz = min(6, max(0, 2 * (i - 3)))
    xyz = [
        [1, 4, 10 + dz],
        [3.8, 4, 10 + dz],
        [1, 4, 7.2],
        [3.8, 4, 7.2],
        [8, 8, 10],
        [10.8, 8, 10],
        [8, 8, 7.2],
        [10.8, 8, 7.2],
        [18.6, 4, 10],
        [18, 4, 10.7],
        [18, 4, 9.3],
        [1, 4, 18.4],
        [1, 4, 19.3],
        [1.9, 4, 18.2],
    ]
    frames.append(
        Atoms("NaClClNaNaClClNaOH2OH2", positions=xyz, cell=[20, 20, 30], pbc=True)
    )
write(root / "toy.extxyz", frames)
FILE = "practice/toy.extxyz"
OUT = "practice/output"
FRAME_FS = 10
BEFORE = (0, 3)
AFTER = (6, 9)
TARGET = [0, 1]
STEP = [4, 5]
TERRACE = []
MARKS = [0, 4, 6]
SALT, NA_O, CL_O, CL_H = 3.5, 3.2, 3.9, 2.9
