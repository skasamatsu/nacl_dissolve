#!/usr/bin/env python3

import numpy as np
from ase.io import read, write
from ase.neighborlist import neighbor_list


# ============================================================
# 1. Packmol出力を読む
# ============================================================

atoms = read("packed.xyz")
lx, ly, lz = np.loadtxt("cell.dat")

atoms.set_cell(
    [
        [lx, 0.0, 0.0],
        [0.0, ly, 0.0],
        [0.0, 0.0, lz],
    ]
)
atoms.set_pbc([True, True, True])
atoms.wrap()


# ============================================================
# 2. 組成を確認する
# ============================================================

symbols = atoms.get_chemical_symbols()

n_na = symbols.count("Na")
n_cl = symbols.count("Cl")
n_o = symbols.count("O")
n_h = symbols.count("H")

print("Composition")
print("-----------")
print(f"Na: {n_na}")
print(f"Cl: {n_cl}")
print(f"O : {n_o}")
print(f"H : {n_h}")

if n_h != 2 * n_o:
    raise RuntimeError("H原子数がO原子数の2倍ではありません。")

print(f"Number of water molecules: {n_o}")

if n_na != n_cl:
    print("WARNING: Na数とCl数が等しくありません。")
    print("系の形式電荷を確認してください。")


# ============================================================
# 3. 異常な短距離接触を確認する
# ============================================================

# 1.5 Å以内の原子対を列挙する。
# 水分子内O-H結合は約0.96 Åなので、これは正常に含まれる。
i_list, j_list, distances = neighbor_list("ijd", atoms, 1.5)

pairs = [
    (distance, i, j)
    for i, j, distance in zip(i_list, j_list, distances)
    if i < j
]

if not pairs:
    raise RuntimeError("1.5 Å以内の原子対が見つかりません。")

pairs.sort()
minimum_distance, i_min, j_min = pairs[0]

print()
print("Minimum interatomic distance")
print("----------------------------")
print(
    f"{atoms[i_min].symbol}({i_min}) - "
    f"{atoms[j_min].symbol}({j_min}) = "
    f"{minimum_distance:.4f} Å"
)

if minimum_distance < 0.5:
    raise RuntimeError("非常に短い原子間距離があります。")


# ============================================================
# 4. MD用構造として出力する
# ============================================================

write("NaCl_water.extxyz", atoms)
write(
    "POSCAR_NaCl_water",
    atoms,
    format="vasp",
    direct=True,
    sort=False,
)

print()
print("Created:")
print("  NaCl_water.extxyz")
print("  POSCAR_NaCl_water")
