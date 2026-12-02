"""Pixelated "circle squaring" by translations, in the style of the Quanta animation.

Setup: a discrete torus Z_M x Z_M containing a square S and a disk D with exactly
the same number of pixels. We look for k translation vectors t_1..t_k and a
bijection f: S -> D such that f(p) - p is always one of the t_i (mod M). Piece i
is then {p in S : f(p) = p + t_i}; moving each piece by its own vector turns the
square into the disk, no rotations needed.

Finding f is a perfect bipartite matching problem (each square pixel has at most
k candidate disk pixels). We seed it greedily in translation order (which gives
the big coherent pieces) and finish with Hopcroft-Karp (whose augmenting paths
give the shredded, fractal-looking bits). The translation vectors themselves are
found by hill-climbing on the matching deficiency.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from numba import njit
from PIL import Image

# Colours roughly matching the animation.
PALETTE = [
    "#4fe04a",  # green
    "#3aa8f0",  # light blue
    "#f2604a",  # red/orange
    "#f8e6ae",  # cream
    "#7a2a08",  # brown
    "#3434e6",  # dark blue
    "#e04ac8",  # magenta (only used if k > 6)
    "#f0c020",  # yellow
    "#20c0b0",  # teal
    "#a070f0",  # violet
]


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


# ---------------------------------------------------------------------------
# Geometry


def make_shapes(M, frac):
    """Return (square mask, disk mask) on an MxM torus with equal pixel counts."""
    s = int(round(M * frac))
    n = s * s
    sq = np.zeros((M, M), bool)
    o = (M - s) // 2
    sq[o : o + s, o : o + s] = True
    c = (M - 1) / 2
    yy, xx = np.mgrid[0:M, 0:M]
    d2 = (yy - c) ** 2 + (xx - c) ** 2
    # Break distance ties by angle so the pixel disk stays symmetric-ish.
    ang = np.arctan2(yy - c, xx - c)
    order = np.lexsort((ang.ravel(), d2.ravel()))
    disk = np.zeros(M * M, bool)
    disk[order[:n]] = True
    return sq, disk.reshape(M, M)


def build_adjacency(sq, disk, T, shuffle_seed=None):
    """adj[i, j] = index of disk pixel reached from square pixel i by T[j], or -1.

    With shuffle_seed, square pixels are numbered in random order; this changes
    the order augmenting paths are explored in, giving isotropic "noise" instead
    of streaks along the scan direction."""
    M = sq.shape[0]
    did = -np.ones((M, M), np.int64)
    did[disk] = np.arange(disk.sum())
    sy, sx = np.nonzero(sq)
    if shuffle_seed is not None:
        perm = np.random.default_rng(shuffle_seed).permutation(len(sy))
        sy, sx = sy[perm], sx[perm]
    adj = np.empty((len(sy), len(T)), np.int64)
    for j, (ty, tx) in enumerate(T):
        adj[:, j] = did[(sy + ty) % M, (sx + tx) % M]
    return adj, sy, sx


# ---------------------------------------------------------------------------
# Matching (greedy seed + Hopcroft-Karp), all in numba


@njit(cache=True)
def _greedy(adj, matchL, matchR):
    n, k = adj.shape
    for j in range(k):
        for i in range(n):
            if matchL[i] == -1:
                q = adj[i, j]
                if q >= 0 and matchR[q] == -1:
                    matchL[i] = q
                    matchR[q] = i


@njit(cache=True)
def _hopcroft_karp(adj, matchL, matchR):
    n, k = adj.shape
    INF = 1 << 60
    dist = np.empty(n, np.int64)
    queue = np.empty(n, np.int64)
    ptr = np.empty(n, np.int64)
    stack = np.empty(n + 1, np.int64)
    while True:
        # BFS layering from free left vertices.
        qh = 0
        qt = 0
        for i in range(n):
            if matchL[i] == -1:
                dist[i] = 0
                queue[qt] = i
                qt += 1
            else:
                dist[i] = INF
        found = INF
        while qh < qt:
            u = queue[qh]
            qh += 1
            if dist[u] >= found:
                continue
            for j in range(k):
                v = adj[u, j]
                if v < 0:
                    continue
                w = matchR[v]
                if w == -1:
                    if found == INF:
                        found = dist[u] + 1
                elif dist[w] == INF:
                    dist[w] = dist[u] + 1
                    queue[qt] = w
                    qt += 1
        if found == INF:
            break
        # Iterative DFS for vertex-disjoint shortest augmenting paths.
        for i in range(n):
            ptr[i] = 0
        for s in range(n):
            if matchL[s] != -1:
                continue
            sp = 0
            stack[0] = s
            while sp >= 0:
                u = stack[sp]
                advanced = False
                while ptr[u] < k:
                    v = adj[u, ptr[u]]
                    if v < 0:
                        ptr[u] += 1
                        continue
                    w = matchR[v]
                    if w == -1:
                        if dist[u] + 1 == found:
                            # Augment along the stack.
                            for d in range(sp, -1, -1):
                                uu = stack[d]
                                vv = adj[uu, ptr[uu]]
                                matchL[uu] = vv
                                matchR[vv] = uu
                            sp = -1
                            advanced = True
                            break
                        ptr[u] += 1
                    elif dist[w] == dist[u] + 1:
                        sp += 1
                        stack[sp] = w
                        advanced = True
                        break
                    else:
                        ptr[u] += 1
                if sp < 0:
                    break
                if not advanced:
                    dist[u] = INF  # dead end
                    sp -= 1
                    if sp >= 0:
                        ptr[stack[sp]] += 1
    unmatched = 0
    for i in range(n):
        if matchL[i] == -1:
            unmatched += 1
    return unmatched


def match(sq, disk, T, shuffle_seed=None):
    adj, sy, sx = build_adjacency(sq, disk, T, shuffle_seed)
    n = adj.shape[0]
    matchL = -np.ones(n, np.int64)
    matchR = -np.ones(n, np.int64)
    _greedy(adj, matchL, matchR)
    deficiency = _hopcroft_karp(adj, matchL, matchR)
    return deficiency, adj, matchL, sy, sx


# ---------------------------------------------------------------------------
# Searching for good translations


def to_pixels(Tf, M):
    return [(int(round(a * M)), int(round(b * M))) for a, b in Tf]


def hill_climb(M, frac, Tf, rng, iters, step_frac, log, label):
    sq, disk = make_shapes(M, frac)
    cur = match(sq, disk, to_pixels(Tf, M))[0]
    log(f"  [{label} M={M}] start deficiency {cur}")
    for it in range(iters):
        if cur == 0:
            break
        T2 = [list(t) for t in Tf]
        i = rng.integers(len(T2))
        step = step_frac * rng.random()
        T2[i][0] += rng.uniform(-step, step)
        T2[i][1] += rng.uniform(-step, step)
        d = match(sq, disk, to_pixels(T2, M))[0]
        if d <= cur:
            if d < cur:
                log(f"  [{label} M={M}] iter {it}: deficiency {d}")
            Tf, cur = T2, d
    return Tf, cur


def find_translations(M, frac, k, seed, log, search_M=200, max_restarts=50):
    rng = np.random.default_rng(seed)
    for restart in range(max_restarts):
        Tf = rng.uniform(-0.5, 0.5, size=(k, 2)).tolist()
        Tf, d = hill_climb(search_M, frac, Tf, rng, 400, 0.15, log, f"search #{restart}")
        if d != 0:
            continue
        # Scale up, refining with small steps at successively finer grids.
        ok = True
        res = search_M
        while res < M:
            res = min(M, res * 2)
            Tf, d = hill_climb(res, frac, Tf, rng, 200, 4.0 / res, log, "refine")
            if d != 0:
                ok = False
                break
        if ok:
            return Tf
    raise SystemExit("could not find an exact set of translations; try another --seed, --frac or larger --k")


# ---------------------------------------------------------------------------
# Rendering


def render(M, sq, disk, sy, sx, adj, matchL, T, colors, bg, scale, pad, outdir, prefix):
    k = len(T)
    rgb = np.array([hex_rgb(c) for c in colors[:k]], np.uint8)
    bgc = np.array(hex_rgb(bg), np.uint8)

    # Which translation each square pixel uses.
    which = np.argmax(adj == matchL[:, None], axis=1)

    o = int(np.argmax(sq.any(axis=1)))
    s = int(sq.any(axis=1).sum())
    sq_img = np.empty((s, s, 3), np.uint8)
    sq_img[sy - o, sx - o] = rgb[which]

    ty = np.array([T[j][0] for j in which])
    tx = np.array([T[j][1] for j in which])
    dy = (sy + ty) % M
    dx = (sx + tx) % M
    rows = np.nonzero(disk.any(axis=1))[0]
    cols = np.nonzero(disk.any(axis=0))[0]
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    dk_img = np.empty((y1 - y0, x1 - x0, 3), np.uint8)
    dk_img[:] = bgc
    dk_img[dy - y0, dx - x0] = rgb[which]

    # Pad both to a common square canvas.
    side = max(sq_img.shape[0], dk_img.shape[0]) + 2 * pad

    def canvas(img):
        c = np.empty((side, side, 3), np.uint8)
        c[:] = bgc
        oy = (side - img.shape[0]) // 2
        ox = (side - img.shape[1]) // 2
        c[oy : oy + img.shape[0], ox : ox + img.shape[1]] = img
        return c

    before = canvas(sq_img)
    after = canvas(dk_img)
    both = np.concatenate([before, after], axis=1)

    def save(arr, name):
        im = Image.fromarray(arr)
        if scale != 1:
            im = im.resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.NEAREST)
        path = os.path.join(outdir, f"{prefix}{name}.png")
        im.save(path, optimize=False)
        return path

    return [save(before, "square"), save(after, "circle"), save(both, "both")]


# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", type=int, default=800, help="torus resolution M (the pixel grid; detail level)")
    ap.add_argument("--frac", type=float, default=0.5, help="square side as a fraction of the torus side")
    ap.add_argument("--pieces", type=int, default=6, help="number of pieces / translations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--translations", help="JSON list of [dy, dx] pairs as fractions of the grid; skips the search")
    ap.add_argument("--keep-order", action="store_true", help="don't reorder translations by greedy piece size")
    ap.add_argument("--scan-order", action="store_true", help="process pixels in scan order (streaky texture)")
    ap.add_argument("--scale", type=int, default=1, help="nearest-neighbour upscale factor for the output PNGs")
    ap.add_argument("--pad", type=int, default=None, help="margin in grid pixels (default: 4%% of grid)")
    ap.add_argument("--bg", default="#000000")
    ap.add_argument("--colors", help="comma-separated hex colours, one per piece")
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--prefix", default="")
    args = ap.parse_args()

    log = lambda msg: print(msg, file=sys.stderr, flush=True)
    M, frac, k = args.grid, args.frac, args.pieces
    colors = args.colors.split(",") if args.colors else PALETTE
    if len(colors) < k:
        raise SystemExit(f"need at least {k} colours")

    t0 = time.time()
    if args.translations:
        Tf = json.loads(args.translations)
        k = len(Tf)
    else:
        log(f"searching for {k} translations (grid {M}, frac {frac}, seed {args.seed})...")
        Tf = find_translations(M, frac, k, args.seed, log)
    sq, disk = make_shapes(M, frac)
    if not args.keep_order:
        # Biggest overlap first, so the first colour gets the largest coherent piece.
        def overlap(t):
            ty, tx = to_pixels([t], M)[0]
            return (sq & np.roll(disk, (-ty, -tx), axis=(0, 1))).sum()
        Tf = sorted(Tf, key=overlap, reverse=True)
    T = to_pixels(Tf, M)

    deficiency, adj, matchL, sy, sx = match(sq, disk, T, None if args.scan_order else args.seed)
    if deficiency:
        raise SystemExit(f"these translations leave {deficiency} pixels unmatched at grid {M}")
    # Independent check: every square pixel moves by one of the T, and the images
    # tile the disk exactly once.
    which = np.argmax(adj == matchL[:, None], axis=1)
    Ta = np.array(T)
    hits = np.zeros((M, M), np.int64)
    np.add.at(hits, ((sy + Ta[which, 0]) % M, (sx + Ta[which, 1]) % M), 1)
    assert (adj[np.arange(len(sy)), which] == matchL).all()
    assert (hits[disk] == 1).all() and hits[~disk].sum() == 0, "not a bijection onto the disk!"
    log(f"verified exact {k}-piece decomposition of {len(sy)} pixels ({time.time() - t0:.1f}s)")
    log("translations (fractions of grid): " + json.dumps([[round(a, 6), round(b, 6)] for a, b in Tf]))

    os.makedirs(args.outdir, exist_ok=True)
    pad = args.pad if args.pad is not None else max(1, M // 25)
    paths = render(M, sq, disk, sy, sx, adj, matchL, T, colors, args.bg, args.scale, pad, args.outdir, args.prefix)
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
