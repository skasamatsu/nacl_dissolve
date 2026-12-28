"""OVITO用の人工座標。再生成する場合だけ python practice.py を実行する。"""

import numpy as np
from ase import Atoms
from ase.io import write

FILE = "toy.extxyz"
OUT = "practice/output"
FRAME_FS = 10
BEFORE = (0, 5)
AFTER = (35, 40)
TARGET = [0, 1]  # Naと、結晶に残る比較用Cl
STEP = [5, 6]
TERRACE = []
MARKS = [0, 10, 20, 30, 40]
SALT, NA_O, CL_O, CL_H = 3.5, 3.2, 3.9, 2.9


def make_frame(k):
    # 6×6の2層と、半分だけ残した最上層。先頭はNaと最近接Cl 4個。
    sites = [
        (2, 2, 2),
        (1, 2, 2),
        (2, 1, 2),
        (2, 3, 2),
        (2, 2, 1),
        (2, 4, 2),
        (2, 5, 2),
    ]
    for z in range(3):
        for x in range(3 if z == 2 else 6):
            for y in range(6):
                if (x, y, z) not in sites:
                    sites.append((x, y, z))
    symbols = ["Cl" if sum(site) % 2 else "Na" for site in sites]
    pos = list(np.array(sites) * 2.8 + [1.4, 1.4, 6.0])

    def ramp(start, stop):
        return np.clip((k - start) / (stop - start), 0, 1)

    anchor = pos[0].copy()
    pos[0][2] += 6 * ramp(5, 35)
    # OをNa側に向けた水。上の1分子は追随し、側方の3分子は順に近づく。
    waters = [(pos[0] + [0, 0, 2.4], [0, 0, 1], [1, 0, 0])]
    for axis, start in [([1, 0, 0], 0), ([-1, 0, 0], 12), ([0, 1, 0], 22)]:
        u = np.array(axis)
        radius = 5.1 - 2.7 * ramp(start, start + 13)
        height = 6 * ramp(5, 35) if start == 0 else 6
        waters.append((anchor + radius * u + [0, 0, height], u, [0, 0, 1]))
    for o, u, v in waters:
        base = o + 0.586 * np.array(u)
        arm = 0.757 * np.array(v)
        pos.extend([o, base + arm, base - arm])
        symbols.extend(["O", "H", "H"])
    a = Atoms(symbols, positions=pos, cell=[16.8, 16.8, 28], pbc=True)
    a.new_array("id", np.arange(1, len(a) + 1))
    return a


if __name__ == "__main__":
    write(FILE, [make_frame(k) for k in range(41)])
