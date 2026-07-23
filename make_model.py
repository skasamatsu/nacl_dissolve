#!/usr/bin/env python3

from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.io import write


# ============================================================
# ユーザーが変更する設定
# ============================================================

# "flat"    : 完全な平坦表面
# "step"    : 単原子層ステップ
# "kink"    : ステップ端に中性なNa-Clペア欠陥
# "vacancy" : 平坦表面に中性なNa-Clペア空孔
MODEL_TYPE = "step"

LATTICE_CONSTANT = 5.64  # Å
NX = 6
NY = 6
NZ = 3

WATER_THICKNESS = 15.0  # 片側の水領域の厚さ [Å]
SURFACE_GAP = 2.2       # 表面と水領域の間隔 [Å]
WATER_DENSITY = 1.0     # g cm^-3


# ============================================================
# 補助関数
# ============================================================

def layer_indices(atoms, z_target, tolerance=0.20):
    """z_target付近の層に属する原子インデックスを返す。"""
    z = atoms.positions[:, 2]
    return np.where(np.abs(z - z_target) < tolerance)[0]


def top_layer_indices(atoms, tolerance=0.20):
    """最上面の原子インデックスを返す。"""
    z_max = np.max(atoms.positions[:, 2])
    return layer_indices(atoms, z_max, tolerance=tolerance)


def remove_indices(atoms, indices):
    """指定したインデックスの原子を削除する。"""
    for index in sorted(set(indices), reverse=True):
        del atoms[index]


def nearest_index(atoms, candidates, target, symbol=None):
    """候補原子のうち、targetに最も近い原子を返す。"""
    target = np.asarray(target, dtype=float)

    filtered = [
        index
        for index in candidates
        if symbol is None or atoms[index].symbol == symbol
    ]

    if not filtered:
        raise RuntimeError(
            f"条件に合う原子が見つかりません: symbol={symbol}"
        )

    distances = [
        np.linalg.norm(atoms[index].position - target)
        for index in filtered
    ]

    return filtered[int(np.argmin(distances))]


def estimate_number_of_water(volume_angstrom3, density=1.0):
    """水領域の体積と密度から水分子数を見積もる。"""
    avogadro = 6.02214076e23
    molar_mass = 18.01528  # g mol^-1

    number = (
        density
        * volume_angstrom3
        * 1.0e-24
        * avogadro
        / molar_mass
    )

    return int(round(number))


# ============================================================
# 1. NaCl結晶を作る
# ============================================================

unit_cell = bulk(
    "NaCl",
    crystalstructure="rocksalt",
    a=LATTICE_CONSTANT,
    cubic=True,
)

slab = unit_cell.repeat((NX, NY, NZ))
slab.set_pbc([True, True, True])

lx, ly, _ = slab.cell.lengths()

print(f"Initial NaCl atoms: {len(slab)}")
print(f"Lx = {lx:.3f} Å")
print(f"Ly = {ly:.3f} Å")


# ============================================================
# 2. 表面欠陥を作る
# ============================================================

if MODEL_TYPE == "flat":
    pass

elif MODEL_TYPE in {"step", "kink"}:
    # 最上面の右半分を除き、周期的なステップ列を作る。
    top = top_layer_indices(slab)
    remove = [
        index
        for index in top
        if slab[index].position[0] > 0.5 * lx
    ]
    remove_indices(slab, remove)

    if MODEL_TYPE == "kink":
        # ステップ形成後の最上面からNaとClを1個ずつ除く。
        top = top_layer_indices(slab)
        z_top = np.max(slab.positions[:, 2])

        target = [
            0.5 * lx - 0.3 * LATTICE_CONSTANT,
            0.5 * ly,
            z_top,
        ]

        na_index = nearest_index(slab, top, target, symbol="Na")
        cl_index = nearest_index(slab, top, target, symbol="Cl")
        remove_indices(slab, [na_index, cl_index])

elif MODEL_TYPE == "vacancy":
    # 平坦な最上面からNaとClを1個ずつ除く。
    top = top_layer_indices(slab)
    z_top = np.max(slab.positions[:, 2])
    target = [0.5 * lx, 0.5 * ly, z_top]

    na_index = nearest_index(slab, top, target, symbol="Na")
    cl_index = nearest_index(slab, top, target, symbol="Cl")
    remove_indices(slab, [na_index, cl_index])

else:
    raise ValueError(f"Unknown MODEL_TYPE: {MODEL_TYPE}")


# ============================================================
# 3. セルのz方向を水領域の分だけ広げる
# ============================================================

z_min_original = np.min(slab.positions[:, 2])
z_max_original = np.max(slab.positions[:, 2])
slab_height = z_max_original - z_min_original

lz = slab_height + 2.0 * WATER_THICKNESS

slab.set_cell(
    [
        [lx, 0.0, 0.0],
        [0.0, ly, 0.0],
        [0.0, 0.0, lz],
    ],
    scale_atoms=False,
)

z_center_now = 0.5 * (
    np.min(slab.positions[:, 2]) + np.max(slab.positions[:, 2])
)
z_center_target = 0.5 * lz
slab.positions[:, 2] += z_center_target - z_center_now
slab.wrap()

z_bottom = np.min(slab.positions[:, 2])
z_top = np.max(slab.positions[:, 2])

print(f"Final slab atoms: {len(slab)}")
print(f"Lz = {lz:.3f} Å")
print(f"Bottom surface z = {z_bottom:.3f} Å")
print(f"Top surface z    = {z_top:.3f} Å")


# ============================================================
# 4. 水分子数を計算する
# ============================================================

bottom_water_zmin = 0.0
bottom_water_zmax = z_bottom - SURFACE_GAP

top_water_zmin = z_top + SURFACE_GAP
top_water_zmax = lz

if bottom_water_zmax <= bottom_water_zmin:
    raise RuntimeError("下側の水領域が確保できていません。")

if top_water_zmax <= top_water_zmin:
    raise RuntimeError("上側の水領域が確保できていません。")

bottom_volume = lx * ly * (bottom_water_zmax - bottom_water_zmin)
top_volume = lx * ly * (top_water_zmax - top_water_zmin)

n_bottom = estimate_number_of_water(bottom_volume, WATER_DENSITY)
n_top = estimate_number_of_water(top_volume, WATER_DENSITY)

print(f"Bottom water volume = {bottom_volume:.1f} Å^3")
print(f"Top water volume    = {top_volume:.1f} Å^3")
print(f"Bottom waters       = {n_bottom}")
print(f"Top waters          = {n_top}")
print(f"Total waters        = {n_bottom + n_top}")


# ============================================================
# 5. NaClスラブを出力する
# ============================================================

write("nacl_slab.xyz", slab)


# ============================================================
# 6. 単一水分子ファイルを出力する
# ============================================================

water_xyz = """3
Single water molecule
O   0.000000   0.000000   0.000000
H   0.957200   0.000000   0.000000
H  -0.239987   0.927297   0.000000
"""

Path("water.xyz").write_text(water_xyz)


# ============================================================
# 7. Packmol入力ファイルを作る
# ============================================================

packmol_input = f"""tolerance 2.0
filetype xyz
output packed.xyz
seed 12345

pbc 0.0 0.0 0.0 {lx:.8f} {ly:.8f} {lz:.8f}

structure nacl_slab.xyz
  number 1
  fixed 0.0 0.0 0.0 0.0 0.0 0.0
end structure

structure water.xyz
  number {n_bottom}
  inside box 0.0 0.0 {bottom_water_zmin:.8f} {lx:.8f} {ly:.8f} {bottom_water_zmax:.8f}
end structure

structure water.xyz
  number {n_top}
  inside box 0.0 0.0 {top_water_zmin:.8f} {lx:.8f} {ly:.8f} {top_water_zmax:.8f}
end structure
"""

Path("packmol.inp").write_text(packmol_input)

Path("cell.dat").write_text(
    f"{lx:.16f}\n{ly:.16f}\n{lz:.16f}\n"
)

print("Created:")
print("  nacl_slab.xyz")
print("  water.xyz")
print("  packmol.inp")
print("  cell.dat")
