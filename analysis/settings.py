# ファイル名だけなら analysis/ 内から探す。元データの絶対パスでもよい。
FILE = "md_500K.traj"
OUT = "results"
FRAME_FS = None  # 連続する保存コマの間隔（fs）。不明なら None
BEFORE = None  # 例 (100, 299) 両端を含む
AFTER = None
TARGET = []  # 例 [15, 22] 順にNa, Cl。番号は atoms.csv の idx
STEP = []  # 例 [31, 42, 53, 64] Na, Cl混在可
TERRACE = []
MARKS = []  # 画像を取り出すフレーム番号。例 [120, 310, 340, 450]
# 仮のカットオフ (Å)。distances.png を見て調整する
SALT = 3.5
NA_O = 3.2
CL_O = 3.9
CL_H = 2.9
