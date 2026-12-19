"""Find the best 5-D -> 4-D layout (axis permutation + folding) for HyperLeaf2024.

Data is 5-D: (plot, leaf, band, y, x). Compressors like SZ3 accept at most 4-D,
so we (1) reorder the axes and (2) merge neighbouring axes into one until 4-D.
Every such layout is scored with a cheap "locality" statistic; the lowest wins.

Usage: python hyperleaf_layout.py /kaggle/input/HyperLeaf2024
"""
import itertools, sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

AXES = ("P", "L", "B", "Y", "X")      # plot, leaf, band, y, x
N_PLOTS, LEAVES_PER_PLOT = 8, 6        # only a tiny slice of the 16 GB is ever read
CROP_YX = (32, 128)
TARGET_DIMS = 4                        # codec limit (SZ3 / HPEZ)
BAND_AXIS = 2


# ---------- 1. load a small, normalised sample ------------------------------
def read_cube(path):
    """One leaf TIFF -> float32 (band, y, x), centre-cropped/padded to CROP_YX."""
    a = np.squeeze(tifffile.imread(path))
    a = np.moveaxis(a, a.shape.index(204), 0)                  # bands first
    if np.issubdtype(a.dtype, np.integer):
        a = a / np.iinfo(a.dtype).max                          # integers -> [0, 1]
    a = np.nan_to_num(a.astype(np.float32))
    out = np.zeros((a.shape[0], *CROP_YX), np.float32)
    h, w = min(a.shape[1], CROP_YX[0]), min(a.shape[2], CROP_YX[1])
    ys, xs = (a.shape[1] - h) // 2, (a.shape[2] - w) // 2
    yd, xd = (CROP_YX[0] - h) // 2, (CROP_YX[1] - w) // 2
    out[:, yd:yd + h, xd:xd + w] = a[:, ys:ys + h, xs:xs + w]
    return out


def load_sample(root):
    root = Path(root)
    df = pd.read_csv(next(root.rglob("train.csv")))
    tiffs = {int(p.stem): p for p in root.rglob("*") if p.suffix.lower() in (".tif", ".tiff")}
    df = df[df.ImageId.isin(tiffs)]
    # Plot id is not given: leaves of one plot share these plot-level values.
    cult = df[["Heerup", "Kvium", "Rembrandt", "Sheriff"]].idxmax(axis=1)
    key = df.GrainWeight.round(6).astype(str) + df.Fertilizer.round(6).astype(str) + cult
    plots = [g.ImageId.to_numpy() for _, g in df.groupby(key) if len(g) >= LEAVES_PER_PLOT]
    plots = plots[:N_PLOTS]

    x = np.stack([
        np.stack([read_cube(tiffs[ids[i]])
                  for i in np.linspace(0, len(ids) - 1, LEAVES_PER_PLOT).round().astype(int)])
        for ids in plots
    ])                                                         # (P, L, B, Y, X)

    # Per-band standardisation (ignoring zero padding) so no band dominates.
    for b in range(x.shape[BAND_AXIS]):
        v = x[:, :, b]
        nz = v[np.abs(v) > 1e-12]
        v -= nz.mean()
        v /= max(nz.std(), 1e-12)
    return x


# ---------- 2. enumerate layouts --------------------------------------------
def enumerate_layouts(d, m):
    """A layout = (axis order, cut points). Cuts split the reordered axes into m groups,
    and each group is merged into one axis. d=5, m=4 -> 120 orders * 4 cuts = 480 layouts."""
    return [(perm, cuts)
            for perm in itertools.permutations(range(d))
            for cuts in itertools.combinations(range(1, d), m - 1)]


def fold(x, perm, cuts):
    """Reorder axes, then merge each group of neighbouring axes (a reshape)."""
    y = np.transpose(x, perm)
    edges = (0, *cuts, x.ndim)
    return y.reshape([int(np.prod(y.shape[a:b])) for a, b in zip(edges, edges[1:])])


def name(perm, cuts):
    edges = (0, *cuts, len(perm))
    return "|".join("".join(AXES[perm[i]] for i in range(a, b)) for a, b in zip(edges, edges[1:]))


# ---------- 3. score a layout -----------------------------------------------
def subsample(x, max_per_axis=12):
    """Strided subsample so scoring 480 layouts stays fast."""
    return x[tuple(slice(None, None, max(1, n // max_per_axis)) for n in x.shape)]


def locality(y, scale):
    """Mean |neighbour difference| along every axis, divided by data std.
    Low = neighbours in memory are similar = smooth = easier to predict/compress."""
    return np.mean([np.abs(np.diff(y, axis=a)).mean(dtype=np.float64) / scale
                    for a in range(y.ndim) if y.shape[a] > 1])


def best_layout(x, m=TARGET_DIMS):
    px = np.ascontiguousarray(subsample(x), np.float32)
    scale = px.std(dtype=np.float64) + 1e-12
    scored = [(locality(fold(px, p, c), scale), p, c) for p, c in enumerate_layouts(x.ndim, m)]
    return min(scored, key=lambda s: (s[0], s[1], s[2])), scored


if __name__ == "__main__":
    x = load_sample(sys.argv[1])
    print("sample shape", dict(zip(AXES, x.shape)), f"({x.nbytes / 1e6:.0f} MB)")
    (score, perm, cuts), scored = best_layout(x)
    native = next(s for s in scored if s[1] == tuple(range(5)) and s[2] == (2, 3, 4))
    print(f"best   : {name(perm, cuts):10s} score={score:.5f}  perm={perm} cuts={cuts}")
    print(f"native : {name(native[1], native[2]):10s} score={native[0]:.5f}")
    print("folded shape of best:", dict(zip("1234", fold(x, perm, cuts).shape)))
