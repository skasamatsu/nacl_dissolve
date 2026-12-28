"""固定直方体セル、原子順固定、等間隔出力のNaCl水界面を解析する。"""

import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.io import iread, write


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(name, header, rows):
    with (out / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=160)
    plt.close(fig)


def mic(d):
    return d - L * np.rint(d / L)


def frames():
    for k, a in enumerate(iread(c.FILE, index=":")):
        require(
            np.all(a.pbc) and np.allclose(a.cell.array, np.diag(L), rtol=0, atol=1e-5),
            f"{k} コマ目でセルまたは周期条件が違います。固定直方体セルが必要です",
        )
        require(
            np.array_equal(a.numbers, first.numbers) and np.isfinite(a.positions).all(),
            f"{k} コマ目の元素順または座標を確認",
        )
        for key in ("id", "ids"):
            if key in first.arrays:
                require(
                    np.array_equal(first.arrays[key], a.arrays.get(key)),
                    f"{k} コマ目でID順が変化",
                )
        # 初期の結晶内部を基準に並進補正
        drift = np.median(mic(a.positions[core] - first.positions[core]), axis=0)
        yield k, a, (a.positions - drift) % L


def snapshot(a, k):
    from ase import Atoms

    b = Atoms(numbers=a.numbers, positions=a.positions, cell=L, pbc=True)
    b.new_array("id", np.arange(1, len(b) + 1))
    write(out / f"frame_{k}.extxyz", b)


def check():
    for k, a, p in frames():
        if k == 0:
            snapshot(a, k)
    require(k > 0, "1コマしかありません。MDの全軌跡を指定してください")
    snapshot(a, k)
    delta = mic(p - first.positions)
    ranked = sorted(ions, key=lambda i: -np.linalg.norm(delta[i]))
    table(
        "atoms.csv",
        "idx OVITO_ID element x0 y0 z0 dx dy dz",
        ([i, i + 1, s[i], *first.positions[i], *delta[i]] for i in ranked),
    )
    print(
        f"0 〜 {k} コマ、セル {L} Å。始終点の変位が大きい順に idx, 元素",
        [(int(i), str(s[i])) for i in ranked[:6]],
    )


def window(w, last):
    return (
        isinstance(w, (tuple, list))
        and len(w) == 2
        and all(type(x) == int for x in w)
        and 0 <= w[0] <= w[1] <= last
    )


def density():
    require(c.BEFORE is not None, "先に BEFORE を設定してください")
    edges = [np.linspace(0, l, int(np.ceil(l / 0.4)) + 1) for l in L[[0, 2]]]
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    for k, a, p in frames():
        if k == 0:
            hist = np.zeros((2, len(edges[0]) - 1, len(edges[1]) - 1))
        if c.BEFORE[0] <= k <= c.BEFORE[1]:
            if k == c.BEFORE[0]:
                ref = p.copy()
            for j, e in enumerate(["O", "H"]):
                hist[j] += np.histogram2d(*p[s == e][:, [0, 2]].T, bins=edges)[0]
        if k == c.BEFORE[1]:
            break
    require(window(c.BEFORE, k), "BEFORE の範囲を確認")
    hist /= (
        (c.BEFORE[1] - c.BEFORE[0] + 1)
        * L[1]
        * np.diff(edges[0])[0]
        * np.diff(edges[1])[0]
    )
    for ax, h, e in zip(axes, hist, ["O", "H"]):
        im = ax.pcolormesh(*edges, h.T, cmap="magma")
        fig.colorbar(im, ax=ax, label=e + " atoms / Å³")
        for el, color in [("Na", "cyan"), ("Cl", "lime")]:
            ax.scatter(*ref[s == el][:, [0, 2]].T, s=6, c=color, label=el)
        ax.set(ylabel="z (Å)", aspect="equal")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("x (Å)")
    np.savez(
        out / "density.npz", x_edges=edges[0], z_edges=edges[1], O=hist[0], H=hist[1]
    )
    save(fig, "density.png")


def analyze():
    groups = {"target": c.TARGET, "step": c.STEP, "terrace": c.TERRACE}
    ids = sum(groups.values(), [])
    require(
        ids
        and len(set(ids)) == len(ids)
        and all(type(i) == int and i in ions for i in ids),
        "対象または比較用の idx を重複なしで指定",
    )
    require(
        not c.TARGET or list(s[c.TARGET]) == ["Na", "Cl"],
        "TARGET は [Naのidx, Clのidx] の順",
    )
    cuts = {"Na-Cl": c.SALT, "Na-O": c.NA_O, "Cl-O": c.CL_O, "Cl-H": c.CL_H}
    require(all(0 < v < min(L) / 2 for v in cuts.values()), "距離の上限を確認")
    bins = np.linspace(0, 6, 121)
    counts = {key: np.zeros(len(bins) - 1) for key in cuts}
    rows = []
    near = []
    pair = []
    marks = set(c.MARKS) | {0}
    dz = np.zeros(len(ids))
    prev = first.positions[ids]
    for k, a, p in frames():
        if k in marks:
            snapshot(a, k)
        dz += mic(p[ids] - prev)[:, 2]
        prev = p[ids]
        if c.TARGET:
            pair.append(np.linalg.norm(mic(p[c.TARGET[0]] - p[c.TARGET[1]])))
        for j, i in enumerate(ids):
            d = np.linalg.norm(mic(p - p[i]), axis=1)
            partners = {"Na-Cl": "Cl" if s[i] == "Na" else "Na", s[i] + "-O": "O"}
            if s[i] == "Cl":
                partners["Cl-H"] = "H"
            n = []
            for key, el in partners.items():
                mask = s == el
                counts[key] += np.histogram(d[mask], bins)[0]
                nb = np.flatnonzero(mask & (d <= cuts[key]))
                if k in marks:
                    near.extend([k, i, key, m, d[m]] for m in nb)
                n.append(len(nb))
            excluded = int(i in c.TARGET and pair[-1] <= c.SALT)
            rows.append(
                [
                    k,
                    k * dt,
                    i,
                    s[i],
                    n[0],
                    n[0] - excluded,
                    n[1],
                    n[2] if len(n) > 2 else np.nan,
                    dz[j],
                ]
            )
    require(
        k > 0 and all(type(x) == int and 0 <= x <= k for x in marks),
        "MARKS または軌跡の長さを確認",
    )
    table(
        "series.csv",
        "frame "
        + unit
        + " idx element opposite_total opposite_except_partner O H dz_A",
        rows,
    )
    table("neighbors.csv", "frame center_idx pair neighbor_idx distance_A", near)
    fig, axs = plt.subplots(2, 2, figsize=(9, 6))
    for ax, (key, h) in zip(axs.flat, counts.items()):
        ax.plot((bins[1:] + bins[:-1]) / 2, h)
        ax.axvline(cuts[key], color="red", ls="--")
        ax.set(title=key, xlabel="r (Å)", ylabel="counts")
    save(fig, "distances.png")
    data = np.array([r[4:] for r in rows], float).reshape(k + 1, len(ids), 5)
    t = np.arange(k + 1) * dt
    if c.TARGET:
        table("pair.csv", "frame " + unit + " distance_A", zip(range(k + 1), t, pair))
        fig, axes = plt.subplots(5, 1, figsize=(10, 10), sharex=True)
        for j, e in enumerate(["Na", "Cl"]):
            for ax, col in zip(axes, [1, 2, 3, 4]):
                if col != 3 or j:
                    ax.plot(t, data[:, j, col], label=e, lw=1)
        axes[-1].plot(t, pair, label="Na-Cl", color="purple")
        axes[-1].axhline(c.SALT, color="gray", ls="--")
        for ax, label in zip(
            axes, ["Other counterions", "Water O", "Close H", "Δz (Å)", "Pair (Å)"]
        ):
            for m in c.MARKS:
                ax.axvline(t[m], ls=":", color="gray")
            ax.set_ylabel(label)
            ax.legend(loc="upper right")
        axes[-1].set_xlabel(unit)
        save(fig, "timeline.png")
    for name, w in [("before", c.BEFORE), ("after", c.AFTER)]:
        require(w is None or window(w, k), name + " の範囲を確認")
    if c.AFTER and c.BEFORE:
        require(c.AFTER[0] > c.BEFORE[1], "前後の区間が重なっています")
    if not (c.BEFORE or c.AFTER):
        return
    summary = []
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (el, col) in zip(axs.flat, [("Na", 2), ("Cl", 2), ("Na", 0), ("Cl", 0)]):
        label = "water O" if col == 2 else "all counterions"
        x = np.arange(int(data[:, :, col].max()) + 1)
        for group, selected in groups.items():
            ix = [ids.index(i) for i in selected if s[i] == el]
            if not ix:
                continue
            for name, w in [("before", c.BEFORE), ("after", c.AFTER)]:
                if not w:
                    continue
                v = data[w[0] : w[1] + 1, ix, col].astype(int).ravel()
                freq = np.bincount(v, minlength=len(x)) / len(v)
                ax.plot(x, freq, "o-", label=group + " " + name)
                summary.extend(
                    [el, label, group, name, len(ix), len(v), v.mean(), n, freq[n]]
                    for n in x
                )
        ax.set(title=el + " / " + label, xlabel="count", ylabel="fraction", xticks=x)
        if ax.lines:
            ax.legend(fontsize=8)
    table(
        "distribution.csv",
        "element measure group period ions observations mean count fraction",
        summary,
    )
    save(fig, "distribution.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["check", "density", "analyze", "practice"])
    task = parser.parse_args().task
    if task == "practice":
        import practice as c
    else:
        import settings as c
    out = Path(c.OUT)
    out.mkdir(exist_ok=True, parents=True)
    try:
        require(
            Path(c.FILE).is_file(), f"{c.FILE} がありません。settings.py の FILE を確認"
        )
        first = next(iread(c.FILE, index=":"))
        L = first.cell.array.diagonal()
        require(np.all(L > 0), "セル長がありません")
        s = np.array(first.get_chemical_symbols())
        require(set(s) == {"Na", "Cl", "O", "H"}, "Na Cl O H の元素記号を確認")
        ions = np.flatnonzero(np.isin(s, ["Na", "Cl"]))
        z = first.positions[ions, 2]
        core = ions[np.abs(z - np.median(z)) <= 1.6]
        require(len(core) > 0, "結晶中心層が見つかりません")
        dt, unit = (
            (1, "frame_index") if c.FRAME_FS is None else (c.FRAME_FS / 1000, "ps")
        )
        require(dt > 0, "保存間隔を確認")
        for name, fn in {
            "check": check,
            "density": density,
            "analyze": analyze,
        }.items():
            if task in [name, "practice"]:
                fn()
                (out / (name + "_settings.txt")).write_text(
                    Path(c.__file__).read_text()
                )
                print(name, "OK", out)
    except (ValueError, OSError, StopIteration) as exc:
        raise SystemExit(f"解析中断 {exc}。設定と入力を確認してください")
