# NaCl表面の水中溶解シミュレーション

## 欠陥スラブと水和モデルの作成チュートリアル

このチュートリアルでは、NaCl(001)表面にステップ、キンク、表面空孔を導入し、スラブの上下をPackmolで水分子によって満たした初期構造を作成します。

構造操作にはPythonとASE、水分子の配置には[Packmol](https://m3g.github.io/packmol/)を使用します。

> [!NOTE]
> ソフトウェア名の正式表記は **Packmol** です。

---

## 1. この演習の目的

この演習では、次の操作を行います。

1. NaCl結晶構造を作成する
2. NaCl(001)スラブを作成する
3. 表面にステップ、キンク、空孔を導入する
4. スラブの上下に水分子を配置する
5. 周期境界条件を設定してMD用構造として出力する
6. 組成、密度、原子間距離を確認する

完成するモデルの概念図は次の通りです。

```text
z方向

+----------------------------------+
|                                  |
|              水                  |
|                                  |
|~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~|
|       NaCl表面・ステップ          |
|████████████████████████████      |
|██████████████████████████████████|
|██████████████████████████████████|
|██████████████████████████████████|
|~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~|
|                                  |
|              水                  |
|                                  |
+----------------------------------+
```

本チュートリアルでは、`x`、`y`、`z` のすべての方向に周期境界条件を適用します。セル上端と下端の水領域は、周期境界を通して連続します。

---

## 2. 必要なソフトウェア

### 2.1 Python環境

Python 3.10以降を推奨します。

```bash
python -m pip install numpy ase
```

インストールを確認します。

```bash
python -c "import ase; import numpy; print('ASE is available')"
```

### 2.2 Packmol

Packmolは、指定した空間内に分子を重なりなく配置するプログラムです。

環境によっては、次のコマンドで導入できます。

```bash
python -m pip install packmol
```

インストールを確認します。

```bash
packmol --help
```

環境によっては、公式リポジトリからコンパイルしてインストールしてください。

---

## 3. 作業ディレクトリの作成

```bash
mkdir nacl_water_tutorial
cd nacl_water_tutorial
```

最終的なファイル構成は次のようになります。

```text
nacl_water_tutorial/
├── make_model.py
├── finalize.py
├── water.xyz
├── nacl_slab.xyz
├── packmol.inp
├── packed.xyz
├── cell.dat
├── NaCl_water.extxyz
└── POSCAR_NaCl_water
```

---

## 4. モデルの基本条件

最初の例では、次の条件を使用します。

| 項目 | 設定 |
|---|---:|
| NaCl格子定数 | 5.64 Å |
| 表面方位 | (001) |
| `x`方向の繰り返し | 6 |
| `y`方向の繰り返し | 6 |
| `z`方向の繰り返し | 3 |
| 片側の水層厚さ | 約15 Å |
| 水の初期密度 | 約1.0 g cm⁻³ |
| Packmolの最小距離 | 2.0 Å |

格子定数5.64 Åは初期構造作成用の代表値です。使用する機械学習ポテンシャルで平衡格子定数が得られている場合は、その値を使用してください。

---

## 5. NaClスラブとPackmol入力の作成

以下を `make_model.py` として保存します。

```python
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
```

---

## 6. スクリプトの実行

```bash
python make_model.py
```

正常に終了すると、次のファイルが作成されます。

```text
nacl_slab.xyz
water.xyz
packmol.inp
cell.dat
```

NaCl通常胞を `6 × 6 × 3` 回繰り返しているため、欠陥導入前の原子数は864個です。

---

## 7. NaClスラブの確認

ASE GUIを使う場合は、次のように表示できます。

```bash
ase gui nacl_slab.xyz
```

OVITO、VESTA、VMDなどを使っても構いません。

確認する点は次の通りです。

- NaCl(001)面になっているか
- スラブがセル中央にあるか
- ステップや欠陥が期待した位置にあるか
- NaまたはClが不自然に孤立していないか
- スラブが薄すぎないか

> [!IMPORTANT]
> 周期境界条件下で半分の表面層を除くと、孤立した1本のステップではなく、周期的に繰り返されるステップ列ができます。ステップ間相互作用を弱めるには、ステップに垂直な方向のセルを大きくしてください。

---

## 8. Packmolで水を配置する

```bash
packmol < packmol.inp
```

正常に終了すると、最後に次のようなメッセージが表示されます。

```text
Success!
```

出力ファイルは次です。

```text
packed.xyz
```

---

## 9. 周期セル情報を付け直す

通常のXYZ形式には周期セル情報が保存されません。Packmol出力をASEで読み込み、セル情報と周期境界条件を再設定します。

以下を `finalize.py` として保存します。

```python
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
```

実行します。

```bash
python finalize.py
```

---

## 10. 完成したモデルの可視化

```bash
ase gui NaCl_water.extxyz
```

または、VASP形式を開きます。

```bash
ase gui POSCAR_NaCl_water
```

確認する項目は次の通りです。

- 上下の水領域に大きな空洞がないか
- NaCl内部に水分子が入り込んでいないか
- 表面原子と水原子が重なっていないか
- 水分子の向きがすべて同じになっていないか
- 周期境界付近に不自然な空隙がないか
- NaとClの数が意図した値になっているか
- 水について `N_H = 2N_O` になっているか

> [!NOTE]
> 可視化ソフトでは、周期境界をまたぐ水分子が分断されて見えることがあります。必ずしも構造異常ではありません。

---

## 11. 表面モデルの切り替え

`make_model.py` の `MODEL_TYPE` を変更します。

### 完全表面

```python
MODEL_TYPE = "flat"
```

### ステップ表面

```python
MODEL_TYPE = "step"
```

### キンク表面

```python
MODEL_TYPE = "kink"
```

### Na-Clペア空孔表面

```python
MODEL_TYPE = "vacancy"
```

ここでは、セル全体の形式電荷を変えないようにNaとClをペアで除いています。

単独のNa空孔またはCl空孔を作る場合は、形式電荷、長距離静電相互作用、周期境界条件下の有限サイズ効果を考える必要があります。

---

## 12. 水分子数の見積もり

水分子数は、次式で見積もります。

$$
N_{\mathrm{water}}
=
\frac{\rho V N_\mathrm{A}}{M_\mathrm{water}}
$$

ここで、

- $\rho$：水の密度
- $V$：水領域の体積
- $N_\mathrm{A}$：アボガドロ定数
- $M_\mathrm{water}$：水のモル質量

です。

単位変換は、

$$
1\ \mathrm{\AA^3}=10^{-24}\ \mathrm{cm^3}
$$

です。

密度1.0 g cm⁻³では、おおよそ

$$
N_{\mathrm{water}} \simeq 0.0334V_{\mathrm{\AA^3}}
$$

となります。

例えば、

$$
V=30\times30\times15=13500\ \mathrm{\AA^3}
$$

ならば、

$$
N_{\mathrm{water}}\simeq451
$$

です。

これは初期構造を作るための概算値です。使用するDFT法や機械学習ポテンシャルによって、液体水の平衡密度は変わることがあります。

---

## 13. Packmolの主要設定

### `tolerance`

```text
tolerance 2.0
```

異なる配置対象間の原子が極端に接近しないようにする基準です。

値を小さくすると配置しやすくなりますが、初期構造の反発力が大きくなる可能性があります。

### `seed`

```text
seed 12345
```

乱数シードを固定すると、同じ初期配置を再現しやすくなります。

異なる水配置を作るには、値を変更します。

```text
seed 12346
```

### `pbc`

```text
pbc 0.0 0.0 0.0 Lx Ly Lz
```

直方体セルの周期境界条件をPackmolに考慮させます。

---

## 14. MD開始前の平衡化

Packmolは、幾何学的に分子を配置するプログラムです。出力構造が、使用する機械学習ポテンシャルに対してエネルギー的に平衡であるとは限りません。

### Step 1：エネルギーと原子力の確認

初期構造について、ポテンシャルエネルギーと最大原子力

$$
\max_i |\mathbf{F}_i|
$$

を確認します。

### Step 2：短い構造緩和

NaClの深い層を固定し、水と表面付近だけを短時間緩和します。

ただし、液体水に対してゼロ温度の構造最適化を長く行うと、不自然な局所構造に落ちる場合があります。

### Step 3：低温から加熱

例えば、次のように段階的に加熱します。

```text
50 K で 2 ps
100 K で 2 ps
200 K で 5 ps
300 K で 10–20 ps
```

または、50 Kから300 Kまで連続的に昇温します。

### Step 4：水密度の確認

`x`、`y`方向のセルサイズはNaCl表面によって決まっています。そのため、通常の等方的NPT計算で水だけの密度を調整することはできません。

最初は次の方法が分かりやすいです。

1. 別途バルク水計算で平衡密度を評価する
2. その密度に基づいて水分子数を調整する
3. 固定セルNVTで界面モデルを平衡化する

### Step 5：本計算

異なる水配置と初期速度を用いた複数の独立MDを実行します。

溶解は確率的な現象なので、単一トラジェクトリのみから結論を出さないようにします。

---

## 15. 機械学習ポテンシャルの学習データ

少なくとも、次の構造を学習データに含める必要があります。

### NaCl固体

- 平衡バルクNaCl
- 圧縮・膨張したNaCl
- 熱振動を含むNaCl
- NaCl(001)表面
- ステップ
- キンク
- Na空孔
- Cl空孔
- Na-Clペア空孔

### 水

- 液体水
- 異なる密度の水
- 異なる温度の水
- 歪んだ水分子
- 多様な水素結合環境

### NaCl水溶液

- 水和Na⁺
- 水和Cl⁻
- 接触Na-Clイオン対
- 溶媒分離イオン対
- 異なるNaCl濃度の水溶液

### 固液界面

- 平坦なNaCl-水界面
- ステップ-水界面
- キンク-水界面
- 表面からNaまたはClが離れかけた構造
- 水分子が表面イオンへ配位した構造
- 表面イオンが水和イオンへ移行する中間構造

特に重要なのは、次の一連の環境を覆うことです。

```text
結晶中のイオン
    ↓
表面イオン
    ↓
部分的に水和したイオン
    ↓
完全に水和したイオン
```

---

## 16. 最初に解析する物理量

### 16.1 表面イオンの配位数

Naについて、次の配位数を計算します。

- Na-Cl配位数
- Na-O配位数

Naが溶解する場合は、典型的に

$$
N_{\mathrm{Na-Cl}}\downarrow,
\qquad
N_{\mathrm{Na-O}}\uparrow
$$

という変化が期待されます。

Clについては、次を調べます。

- Cl-Na配位数
- Cl-H近接数

### 16.2 表面からの距離

表面イオンの `z` 座標を時間に対して追跡します。

```text
z
│                  溶液中
│                  ─────
│             ____/
│      ______/
│_____/                 表面
└───────────────── time
```

一度水中へ移動したイオンが、再び表面へ戻ることもあります。大きな変位を直ちに不可逆な溶解と判断しないようにしてください。

### 16.3 溶出サイト

溶出したイオンの初期位置を分類します。

- テラス
- ステップ
- キンク
- 空孔近傍

---

## 17. よくある問題

### Packmolが終了しない

水分子数が多すぎる可能性があります。

対策：

- 水分子数を5～10%減らす
- `tolerance 2.0` を一時的に `1.8` にする
- 水層を厚くする
- 表面とのギャップを調整する

### 水分子がNaCl内部に入る

`inside box` の `z` 座標を確認します。

```text
bottom_water_zmax < z_bottom
top_water_zmin > z_top
```

### 表面近くに大きな空洞がある

`SURFACE_GAP` が大きすぎる可能性があります。

```python
SURFACE_GAP = 2.2
```

を、例えば

```python
SURFACE_GAP = 1.8
```

に変更します。ただし、表面原子との重なりがないか確認してください。

### MD開始直後に温度が急上昇する

原因として、次が考えられます。

- 原子間距離が短すぎる
- 初期構造の最大原子力が大きい
- 時間刻みが大きすぎる
- 機械学習ポテンシャルの適用範囲外である

水素を含むMDでは、最初は

$$
\Delta t=0.25\text{–}0.5\ \mathrm{fs}
$$

程度から確認するのが安全です。

### NaClがすぐに全面崩壊する

次の可能性があります。

- スラブが薄すぎる
- 温度が高すぎる
- ポテンシャルがNaCl固体を安定化できていない
- 水和イオンを過剰に安定化している
- 長距離静電相互作用の記述が不十分
- 初期構造に大きな重なりがある

まず、バルクNaCl、液体水、NaCl水溶液を個別に安定して計算できるか確認してください。

---

## 18. 推奨する比較計算

| モデル | 目的 |
|---|---|
| 完全なNaCl(001)面 | 基準モデル |
| ステップ面 | 低配位サイトの効果 |
| キンク面 | より局所的な低配位サイト |
| Na-Clペア空孔面 | 欠陥周辺の水和と溶解 |

各モデルについて、少なくとも3本程度の独立トラジェクトリを実行します。

```text
flat_seed1
flat_seed2
flat_seed3

step_seed1
step_seed2
step_seed3

kink_seed1
kink_seed2
kink_seed3

vacancy_seed1
vacancy_seed2
vacancy_seed3
```

---

## 19. 演習課題

### 課題1

完全表面とステップ表面を作成し、原子数を比較してください。

### 課題2

ステップ表面について、セルの `x` 方向サイズを2倍にした構造を作成してください。ステップ間隔がどのように変化するか、周期境界条件を含めて説明してください。

### 課題3

水の密度を0.9、1.0、1.1 g cm⁻³とした場合の水分子数を比較してください。

### 課題4

Na空孔のみを1個導入した構造を作成してください。Na数とCl数を数え、形式電荷がどのように変化するか説明してください。

### 課題5

完成した構造について、次の最近接距離を求めてください。

- Na-Cl
- Na-O
- Cl-H
- O-O

異常に短い原子対がないか確認してください。

---

## 20. コマンドのまとめ

```bash
# 必要なパッケージを導入
python -m pip install numpy ase packmol

# スラブとPackmol入力を作成
python make_model.py

# スラブを確認
ase gui nacl_slab.xyz

# 水を配置
packmol < packmol.inp

# 周期セルを付け直して出力
python finalize.py

# 完成構造を確認
ase gui NaCl_water.extxyz
```

---

## 21. まとめ

この演習では、次の順序でNaCl-水界面モデルを作成しました。

```text
NaCl結晶
   ↓
NaCl(001)スラブ
   ↓
欠陥表面
   ↓
水/NaCl固液界面
```

重要な点は次の通りです。

1. ステップやキンクは周期的に繰り返される
2. 原子を除く場合は形式電荷に注意する
3. 水分子数は体積と密度から見積もる
4. Packmol出力後に周期セル情報を再設定する
5. 可視化と原子間距離の確認を必ず行う
6. Packmol構造から直ちに本番MDを始めない
7. 溶解経路が学習データに含まれるか確認する
8. 複数の独立トラジェクトリを比較する

最初の目標は、溶解速度を決定することではなく、次の現象を安定して観察できるモデルを作ることです。

> ステップやキンクにおいて、水和とイオン配位がどのように変化するかを調べる。
