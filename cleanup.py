"""Experiments in cleaning up "dust" (small specks) for wall-art renders.

  uv run python cleanup.py out/batch/seed1.log --palette harvest --grid 800 --outdir out/clean

The log is the stderr of an earlier squaring.py run (batch.py saves these); use
the same --grid that run used so the picture matches.

Writes one *_both.png per method:
  raw          the normal output
  exact        re-solve the matching repeatedly, charging each pixel for
               disagreeing with its neighbours on both sides; still an exact
               decomposition by translations
  paired       recolour small specks (< --min-size pixels) to their surroundings,
               the same pixels on both sides; colour areas still match exactly,
               but those pixels no longer move by their colour's translation
  independent  fill small specks in each picture separately (a pure image filter)

The independent filter can also be applied straight to a rendered image (any
size; it only needs the colours), e.g. a large print render. --min-size is in
pixels of that image: scale it with the grid squared (6 at grid 800 ~ 600 at 8000).
Writes a PNG and an LZW TIFF with an embedded sRGB profile.

  uv run python cleanup.py --image out/print/seed1_harvest_print.png --palette harvest \\
      --min-size 600 --out out/print/seed1_harvest_clean600
"""

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from squaring import PALETTES, FlowOpts, flow_match, hex_rgb, to_pixels

NB = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
      (-1, -1, 0.7), (-1, 1, 0.7), (1, -1, 0.7), (1, 1, 0.7)]


def label_grids(M, sy, sx, Ta, which):
    Ls = -np.ones((M, M), np.int64)
    Ld = -np.ones((M, M), np.int64)
    Ls[sy, sx] = which
    Ld[sy + Ta[which, 0], sx + Ta[which, 1]] = which
    return Ls, Ld


def disagreement(L, y, x, t, M):
    """Weighted count of neighbours of (y, x) in L with a label other than t (ignoring outside)."""
    c = np.zeros(len(y))
    for dy, dx, w in NB:
        yy, xx = y + dy, x + dx
        ok = (yy >= 0) & (yy < M) & (xx >= 0) & (xx < M)
        nb = np.where(ok, L[np.clip(yy, 0, M - 1), np.clip(xx, 0, M - 1)], -1)
        c += w * ((nb >= 0) & (nb != t))
    return c


def exact_clean(M, sy, sx, Ta, adj, which, rounds, stay, log):
    n, k = adj.shape
    for r in range(rounds):
        Ls, Ld = label_grids(M, sy, sx, Ta, which)
        rows, cols, wts = [], [], []
        for t in range(k):
            ok = adj[:, t] >= 0
            i = np.nonzero(ok)[0]
            dy, dx = sy[i] + Ta[t, 0], sx[i] + Ta[t, 1]
            c = disagreement(Ls, sy[i], sx[i], t, M) + disagreement(Ld, dy, dx, t, M)
            c += stay * (which[i] != t)
            rows.append(i); cols.append(adj[i, t]); wts.append(c + 1.0)  # +1: no explicit zeros
        G = csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        colmatch = min_weight_full_bipartite_matching(G)[1]
        new = np.argmax(adj == colmatch[:, None], axis=1)
        assert (adj[np.arange(n), new] == colmatch).all()
        changed = (new != which).mean()
        which = new
        log(f"  exact round {r + 1}: {changed:.4f} of pixels changed, specks {specks(M, sy, sx, Ta, which)}")
        if changed == 0:
            break
    return which


def small_mask(L, min_size):
    """Pixels of L (>= 0) lying in a 4-connected same-label component smaller than min_size."""
    out = np.zeros(L.shape, bool)
    for t in range(L.max() + 1):
        lab, nlab = ndimage.label(L == t)
        sizes = np.bincount(lab.ravel())
        sizes[0] = 1 << 60
        out |= sizes[lab] < min_size
    return out


def fill_from_surroundings(L, bad):
    """Replace labels at bad pixels with the nearest good pixel's label."""
    good = (L >= 0) & ~bad
    _, (iy, ix) = ndimage.distance_transform_edt(~good, return_indices=True)
    L2 = L.copy()
    L2[bad] = L[iy[bad], ix[bad]]
    return L2


def specks(M, sy, sx, Ta, which, min_size=20):
    Ls, Ld = label_grids(M, sy, sx, Ta, which)
    return int(small_mask(Ls, min_size).sum() + small_mask(Ld, min_size).sum())


def render(sq, disk, Ls_col, Ld_col, pad, rgb, bgc, path):
    """Square and disk side by side, as in squaring.layout, from per-pixel colour labels."""
    def crop(mask, L):
        r = np.nonzero(mask.any(axis=1))[0]; c = np.nonzero(mask.any(axis=0))[0]
        return mask[r[0]:r[-1] + 1, c[0]:c[-1] + 1], L[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    parts = [crop(sq, Ls_col), crop(disk, Ld_col)]
    side = max(max(m.shape) for m, _ in parts) + 2 * pad
    side += side % 2
    k = len(rgb)
    lab = np.full((side, 2 * side), k, np.int64)
    for j, (m, L) in enumerate(parts):
        h, w = m.shape
        y0, x0 = (side - h) // 2, (side - w) // 2 + j * side
        view = lab[y0:y0 + h, x0:x0 + w]
        view[m] = L[m]
    lut = np.concatenate([rgb, bgc[None]])
    Image.fromarray(lut[lab]).save(path)
    return path


def filter_image(args):
    from PIL import ImageCms
    Image.MAX_IMAGE_PIXELS = None
    bg, cols = PALETTES[args.palette]
    pal = np.array([hex_rgb(c) for c in [*cols, bg]], np.uint8)
    a = np.asarray(Image.open(args.image).convert("RGB"))
    key = lambda x: (x[..., 0].astype(np.int64) << 16) | (x[..., 1].astype(np.int64) << 8) | x[..., 2]
    ka, kp = key(a), key(pal)
    L = np.full(ka.shape, -2, np.int64)
    for i, c in enumerate(kp):
        L[ka == c] = i if i < len(cols) else -1
    if (L == -2).any():
        raise SystemExit(f"{args.image} has colours not in palette {args.palette}")
    F = fill_from_surroundings(L, small_mask(L, args.min_size or 600))
    print(f"recoloured {(F != L)[L >= 0].mean():.4f} of shape pixels", file=sys.stderr)
    im = Image.fromarray(pal[np.where(F < 0, len(cols), F)])
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    out = args.out or os.path.splitext(args.image)[0] + "_clean"
    im.save(out + ".tif", compression="tiff_lzw", icc_profile=icc)
    im.save(out + ".png", icc_profile=icc)
    print(out + ".tif")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log_path", nargs="?", help="log of an earlier squaring.py run (for the translations)")
    ap.add_argument("--image", help="filter this rendered image instead of solving from a log")
    ap.add_argument("--out", help="--image: output path without extension")
    ap.add_argument("--grid", type=int, default=800, help="grid to solve at (default: 800)")
    ap.add_argument("--palette", default="harvest", choices=list(PALETTES), help="palette to render in, or that --image uses (default: harvest)")
    ap.add_argument("--outdir", default="out/clean", help="where to write <method>_both.png (default: out/clean)")
    ap.add_argument("--prefix", default="", help="prefix for output file names")
    ap.add_argument("--min-size", type=int, default=None, help="speck size in pixels (default: grid^2 / 16000)")
    ap.add_argument("--rounds", type=int, default=8, help="exact: maximum re-solving rounds (default: 8)")
    ap.add_argument("--stay", type=float, default=0.3, help="exact: cost of changing a pixel's piece per round (default: 0.3)")
    ap.add_argument("--methods", default="raw,exact,paired,independent,exact+paired", help="comma-separated subset of: raw, exact, paired, independent, exact+paired (default: all)")
    args = ap.parse_args()
    if args.image:
        return filter_image(args)
    if not args.log_path:
        ap.error("need a log path or --image")
    log = lambda m: print(m, file=sys.stderr, flush=True)

    line = [l for l in open(args.log_path) if l.startswith("translations (fractions of grid):")][-1]
    Tf = json.loads(line.split(":", 1)[1])
    M = args.grid
    min_size = args.min_size or max(4, M * M // 16000)
    sq, disk, (deficiency, adj, matchL, sy, sx, _) = flow_match(M, 0.5, Tf, FlowOpts(), False, log)
    assert deficiency == 0
    Ta = np.array(to_pixels(Tf, M))
    which = np.argmax(adj == matchL[:, None], axis=1)
    k = len(Tf)
    bg, cols = PALETTES[args.palette]
    rgb = np.array([hex_rgb(c) for c in cols[:k]], np.uint8)
    bgc = np.array(hex_rgb(bg), np.uint8)
    pad = max(1, M // 25)
    os.makedirs(args.outdir, exist_ok=True)

    def out(name, Ls, Ld):
        p = os.path.join(args.outdir, f"{args.prefix}{name}_both.png")
        print(render(sq, disk, Ls, Ld, pad, rgb, bgc, p))

    def paired(which):
        """Recolour pixels in specks (on either side) to the colour that best agrees
        with their neighbours on both sides at once; the same pixels change colour in
        both pictures, so colour areas still match exactly."""
        col = which.copy()
        dyy, dxx = sy + Ta[which, 0], sx + Ta[which, 1]
        for it in range(10):
            Ls_c = -np.ones((M, M), np.int64); Ls_c[sy, sx] = col
            Ld_c = -np.ones((M, M), np.int64); Ld_c[dyy, dxx] = col
            bad = small_mask(Ls_c, min_size)[sy, sx] | small_mask(Ld_c, min_size)[dyy, dxx]
            if not bad.any():
                break
            i = np.nonzero(bad)[0]
            cost = np.stack([disagreement(Ls_c, sy[i], sx[i], t, M) + disagreement(Ld_c, dyy[i], dxx[i], t, M)
                             for t in range(k)], axis=1)
            col[i] = np.argmin(cost, axis=1)
        Ls_c = -np.ones((M, M), np.int64); Ls_c[sy, sx] = col
        Ld_c = -np.ones((M, M), np.int64); Ld_c[dyy, dxx] = col
        left = int(small_mask(Ls_c, min_size).sum() + small_mask(Ld_c, min_size).sum())
        log(f"  paired: {(col != which).mean():.4f} of pixels recoloured, specks left {left}")
        return Ls_c, Ld_c

    methods = args.methods.split(",")
    log(f"raw: specks {specks(M, sy, sx, Ta, which)} (min size {min_size})")
    w_exact = None
    for m in methods:
        if m == "raw":
            out(m, *label_grids(M, sy, sx, Ta, which))
        elif m in ("exact", "exact+paired"):
            if w_exact is None:
                w_exact = exact_clean(M, sy, sx, Ta, adj, which, args.rounds, args.stay, log)
            out(m, *(label_grids(M, sy, sx, Ta, w_exact) if m == "exact" else paired(w_exact)))
        elif m == "paired":
            out(m, *paired(which))
        elif m == "independent":
            Ls, Ld = label_grids(M, sy, sx, Ta, which)
            out(m, fill_from_surroundings(Ls, small_mask(Ls, min_size)),
                fill_from_surroundings(Ld, small_mask(Ld, min_size)))


if __name__ == "__main__":
    main()
