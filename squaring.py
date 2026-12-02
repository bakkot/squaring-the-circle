"""Pixelated "circle squaring" by translations, in the style of the Quanta animation.

Setup: a pixel grid (by default a window on the plane; with --torus, a torus
Z_M x Z_M, as in the real proofs) containing a square S and a disk D with exactly
the same number of pixels. We look for k translation vectors t_1..t_k and a
bijection f: S -> D such that f(p) - p is always one of the t_i (mod M). Piece i
is then {p in S : f(p) = p + t_i}; moving each piece by its own vector turns the
square into the disk, no rotations needed.

Finding f is a perfect bipartite matching problem (each square pixel has at most
k candidate disk pixels). We seed it greedily in translation order (which gives
the big coherent pieces) and finish with Hopcroft-Karp (whose augmenting paths
give the shredded, fractal-looking bits). The translation vectors themselves are
found by hill-climbing on the matching deficiency.

Usage:
  # Search for translations and write out/square.png, out/circle.png, out/both.png
  uv run python squaring.py --grid 1200 --seed 3

  # Re-use the translations printed by an earlier run (skips the search), at a
  # finer grid, upscaled 2x, plus the animation
  uv run python squaring.py --grid 3000 --translations '[[-0.056451,-0.023002], ...]' \\
      --scale 2 --animate out/anim.mp4

  --grid sets the detail (pixel count of the underlying grid); --scale enlarges
  the output with nearest-neighbour scaling, so images can be arbitrarily large
  and stay crisp. Translations are stored as fractions of the grid, so a set found
  at one --grid generally still works at another (the script verifies this, and
  says so if not). If the search fails, try another --seed or --frac, or more
  --pieces. --animate writes an H.264 video and needs ffmpeg on the PATH.
"""

import argparse
import json
import os
import subprocess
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


def build_adjacency(sq, disk, T, shuffle_seed=None, wrap=False):
    """adj[i, j] = index of disk pixel reached from square pixel i by T[j], or -1.

    With wrap=False the grid is just a window onto the plane: translations that
    leave the grid are disallowed. With wrap=True the grid is a torus.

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
        y, x = sy + ty, sx + tx
        adj[:, j] = did[y % M, x % M]
        if not wrap:
            adj[(y < 0) | (y >= M) | (x < 0) | (x >= M), j] = -1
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


def match(sq, disk, T, shuffle_seed=None, wrap=False):
    adj, sy, sx = build_adjacency(sq, disk, T, shuffle_seed, wrap)
    n = adj.shape[0]
    matchL = -np.ones(n, np.int64)
    matchR = -np.ones(n, np.int64)
    _greedy(adj, matchL, matchR)
    greedy = matchL.copy()
    deficiency = _hopcroft_karp(adj, matchL, matchR)
    return deficiency, adj, matchL, sy, sx, greedy


def piece_stats(adj, matchL, greedy):
    """(dust, areas): dust is the fraction of pixels whose assignment Hopcroft-Karp
    changed or filled in after the greedy pass (these form the noisy, often
    stripy texture); areas are the piece areas as fractions of the total."""
    n, k = adj.shape
    which = np.argmax(adj == matchL[:, None], axis=1)
    return (matchL != greedy).mean(), np.bincount(which, minlength=k) / n


def cost(adj, matchL, greedy, balance):
    dust, areas = piece_stats(adj, matchL, greedy)
    imbalance = 0.5 * np.abs(areas - 1 / len(areas)).sum()  # 0 = all equal
    return dust + balance * imbalance


# ---------------------------------------------------------------------------
# Searching for good translations


def to_pixels(Tf, M):
    return [(int(round(a * M)), int(round(b * M))) for a, b in Tf]


def hill_climb(M, frac, Tf, rng, iters, step_frac, log, label, wrap, seed, balance=None):
    """Randomly nudge (or reorder) translations, keeping changes that don't make
    things worse. Minimises the matching deficiency; with balance given, keeps
    going after reaching an exact solution, minimising cost() among exact ones."""
    sq, disk = make_shapes(M, frac)

    def score(Tf):
        d, adj, matchL, _, _, greedy = match(sq, disk, to_pixels(Tf, M), seed, wrap)
        return (d, cost(adj, matchL, greedy, balance) if balance is not None else 0.0)

    cur = score(Tf)
    log(f"  [{label} M={M}] start deficiency {cur[0]}")
    for it in range(iters):
        if balance is None and cur[0] == 0:
            break
        T2 = [list(t) for t in Tf]
        if balance is not None and rng.random() < 0.15:
            # Swap greedy priority of two translations.
            a, b = rng.choice(len(T2), 2, replace=False)
            T2[a], T2[b] = T2[b], T2[a]
        else:
            i = rng.integers(len(T2))
            step = step_frac * rng.random()
            T2[i][0] += rng.uniform(-step, step)
            T2[i][1] += rng.uniform(-step, step)
        new = score(T2)
        if new <= cur:
            if new < cur:
                log(f"  [{label} M={M}] iter {it}: deficiency {new[0]}"
                    + (f", cost {new[1]:.3f}" if balance is not None else ""))
            Tf, cur = T2, new
    return Tf, cur[0]


def find_translations(M, frac, k, seed, log, wrap, search_M=200, balance=1.0, opt_iters=300, max_restarts=50):
    search_M = min(search_M, M)
    rng = np.random.default_rng(seed)
    # In the plane the shapes share a centre, so only short translations are useful.
    r0, step0 = (0.5, 0.15) if wrap else (0.15, 0.05)
    for restart in range(max_restarts):
        Tf = rng.uniform(-r0, r0, size=(k, 2)).tolist()
        Tf, d = hill_climb(search_M, frac, Tf, rng, 400, step0, log, f"search #{restart}", wrap, seed)
        if d != 0:
            continue
        if opt_iters:
            Tf, d = hill_climb(search_M, frac, Tf, rng, opt_iters, step0 / 2, log, "optimise", wrap, seed, balance)
        # Scale up, refining with small steps at successively finer grids.
        ok = True
        res = search_M
        while res < M:
            res = min(M, res * 2)
            Tf, d = hill_climb(res, frac, Tf, rng, 200, 4.0 / res, log, "refine", wrap, seed)
            if d != 0:
                ok = False
                break
        if ok:
            return Tf
    raise SystemExit("could not find an exact set of translations; try another --seed, --frac or larger --k")


# ---------------------------------------------------------------------------
# Layout and rendering
#
# Everything is drawn on one "both" canvas (square on the left, disk on the
# right) described by a label image: label i (< k) is piece i where it sits in
# the square, k + i is piece i where it lands in the disk, 2k is background.
# A frame is then just a colour lookup table applied to the labels, plus any
# pieces in flight pasted on top.


def layout(M, sq, disk, sy, sx, which, T, pad):
    k = len(T)
    Ta = np.array(T)
    dy = (sy + Ta[which, 0]) % M
    dx = (sx + Ta[which, 1]) % M

    def bbox(mask):
        r = np.nonzero(mask.any(axis=1))[0]
        c = np.nonzero(mask.any(axis=0))[0]
        return r[0], c[0], r[-1] - r[0] + 1, c[-1] - c[0] + 1

    s0y, s0x, sh, sw = bbox(sq)
    d0y, d0x, dh, dw = bbox(disk)
    side = max(sh, sw, dh, dw) + 2 * pad
    side += side % 2  # keep video dimensions even
    # Offsets from grid coordinates to canvas coordinates.
    src = np.stack([sy + (side - sh) // 2 - s0y, sx + (side - sw) // 2 - s0x], axis=1)
    dst = np.stack([dy + (side - dh) // 2 - d0y, dx + (side - dw) // 2 - d0x + side], axis=1)

    lab = np.full((side, 2 * side), 2 * k, np.int16)
    lab[src[:, 0], src[:, 1]] = which
    lab[dst[:, 0], dst[:, 1]] = k + which
    return dict(k=k, side=side, lab=lab, src=src, dst=dst, which=which)


def upscale(a, scale):
    if scale == 1:
        return a
    return np.repeat(np.repeat(a, scale, axis=0), scale, axis=1)


def render_pngs(lay, rgb, bgc, scale, outdir, prefix):
    k, side = lay["k"], lay["side"]
    lut = np.concatenate([rgb, rgb, bgc[None]])
    both = lut[upscale(lay["lab"], scale)]
    w = side * scale
    paths = []
    for name, arr in [("square", both[:, :w]), ("circle", both[:, w:]), ("both", both)]:
        path = os.path.join(outdir, f"{prefix}{name}.png")
        Image.fromarray(np.ascontiguousarray(arr)).save(path)
        paths.append(path)
    return paths


def smoothstep(f):
    return f * f * (3 - 2 * f)


def animate(lay, rgb, bgc, scale, path, fps, move_time, log, gray="#8c8c8c", hole="#1c1c1c", ghost="#161616"):
    """Lift each piece out of the (grey) square in turn, light it up, and slide it
    into place in the disk; finally re-colour the square to show where every
    piece came from."""
    k = lay["k"]
    lab = upscale(lay["lab"], scale)
    H, W = lab.shape
    gray, hole, ghost = (np.array(hex_rgb(c), np.float64) for c in (gray, hole, ghost))

    # Sprites: each piece's pixels grouped by on-screen displacement (one group
    # in the plane; up to four on a torus, where pieces wrap around).
    sprites = [[] for _ in range(k)]
    src, disp = lay["src"], lay["dst"] - lay["src"]
    for i in range(k):
        sel = lay["which"] == i
        if not sel.any():
            continue
        d_i, s_i = disp[sel], src[sel]
        for d in np.unique(d_i, axis=0):
            pts = s_i[(d_i == d).all(axis=1)]
            y0, x0 = pts.min(axis=0)
            h, w = pts.max(axis=0) - (y0, x0) + 1
            m = np.zeros((h, w), bool)
            m[pts[:, 0] - y0, pts[:, 1] - x0] = True
            sprites[i].append((y0 * scale, x0 * scale, upscale(m, scale), d * scale))

    lut = np.zeros((2 * k + 1, 3), np.float64)
    lut[:k] = gray
    lut[k : 2 * k] = ghost
    lut[2 * k] = bgc
    rgbf = rgb.astype(np.float64)

    enc = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "medium", "-movflags", "+faststart"]
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-", *enc, path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    nframes = 0

    def emit(moving=None, f=0.0, count=1):
        nonlocal nframes
        frame = lut.round().astype(np.uint8)[lab]
        if moving is not None:
            e = smoothstep(f)
            for y0, x0, m, d in sprites[moving]:
                oy, ox = int(round(y0 + d[0] * e)), int(round(x0 + d[1] * e))
                frame[oy : oy + m.shape[0], ox : ox + m.shape[1]][m] = rgb[moving]
        data = frame.tobytes()
        for _ in range(count):
            proc.stdin.write(data)
        nframes += count

    sec = lambda t: max(1, int(round(t * fps)))
    emit(count=sec(0.6))
    for i in range(k):
        n = sec(0.35)
        for j in range(n):  # light the piece up in place
            f = (j + 1) / n
            lut[i] = gray * (1 - f) + rgbf[i] * f
            emit()
        lut[i] = hole
        n = sec(move_time)
        for j in range(n + 1):  # slide it over
            emit(i, j / n)
        lut[k + i] = rgbf[i]
        emit(count=sec(0.15))
        log(f"  animated piece {i + 1}/{k}")
    emit(count=sec(0.5))
    n = sec(0.8)
    for j in range(n):  # reveal where every piece came from
        f = smoothstep((j + 1) / n)
        lut[:k] = hole * (1 - f) + rgbf * f
        emit()
    emit(count=sec(2.5))
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    return nframes, W, H


# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", type=int, default=800, help="working grid resolution M (the pixel grid; detail level)")
    ap.add_argument("--frac", type=float, default=0.5, help="square side as a fraction of the grid side")
    ap.add_argument("--pieces", type=int, default=6, help="number of pieces / translations")
    ap.add_argument("--torus", action="store_true",
                    help="let translations wrap around the grid (a torus, as in the actual proofs); "
                         "pieces then don't move rigidly on screen")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--search-grid", type=int, default=200,
                    help="grid used for the initial hill-climb (then refined by doubling up to --grid)")
    ap.add_argument("--translations", help="JSON list of [dy, dx] pairs as fractions of the grid; skips the search")
    ap.add_argument("--balance", type=float, default=1.0,
                    help="when optimising, weight of piece-area evenness vs. less dust (0 = only reduce dust)")
    ap.add_argument("--optimise", type=int, default=300, metavar="ITERS",
                    help="hill-climbing iterations spent improving an exact solution (0 = take the first one)")
    ap.add_argument("--scan-order", action="store_true", help="process pixels in scan order (streaky texture)")
    ap.add_argument("--scale", type=int, default=1, help="nearest-neighbour upscale factor for the output")
    ap.add_argument("--pad", type=int, default=None, help="margin in grid pixels (default: 4%% of grid)")
    ap.add_argument("--bg", default="#000000")
    ap.add_argument("--colors", help="comma-separated hex colours, one per piece")
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--no-png", action="store_true", help="skip the still images")
    ap.add_argument("--animate", metavar="PATH", help="also write an animation (e.g. out/anim.mp4, via ffmpeg)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--move-time", type=float, default=1.1, help="seconds each piece takes to slide over")
    args = ap.parse_args()

    log = lambda msg: print(msg, file=sys.stderr, flush=True)
    M, frac, k, wrap = args.grid, args.frac, args.pieces, args.torus
    colors = args.colors.split(",") if args.colors else PALETTE

    t0 = time.time()
    if args.translations:
        Tf = json.loads(args.translations)
        k = len(Tf)
    else:
        log(f"searching for {k} translations (grid {M}, frac {frac}, seed {args.seed}, "
            f"{'torus' if wrap else 'plane'})...")
        Tf = find_translations(M, frac, k, args.seed, log, wrap, args.search_grid, args.balance, args.optimise)
    if len(colors) < k:
        raise SystemExit(f"need at least {k} colours")
    sq, disk = make_shapes(M, frac)
    T = to_pixels(Tf, M)

    deficiency, adj, matchL, sy, sx, greedy = match(sq, disk, T, None if args.scan_order else args.seed, wrap)
    if deficiency:
        raise SystemExit(f"these translations leave {deficiency} pixels unmatched at grid {M}")
    # Independent check: every square pixel moves by one of the T, and the images
    # tile the disk exactly once.
    which = np.argmax(adj == matchL[:, None], axis=1)
    Ta = np.array(T)
    y, x = sy + Ta[which, 0], sx + Ta[which, 1]
    if not wrap:
        assert ((y >= 0) & (y < M) & (x >= 0) & (x < M)).all()
    hits = np.zeros((M, M), np.int64)
    np.add.at(hits, (y % M, x % M), 1)
    assert (adj[np.arange(len(sy)), which] == matchL).all()
    assert (hits[disk] == 1).all() and hits[~disk].sum() == 0, "not a bijection onto the disk!"
    log(f"verified exact {k}-piece decomposition of {len(sy)} pixels ({time.time() - t0:.1f}s)")
    dust, areas = piece_stats(adj, matchL, greedy)
    log(f"dust {dust:.3f}, piece areas " + " ".join(f"{a:.2f}" for a in sorted(areas, reverse=True)))
    log("translations (fractions of grid): " + json.dumps([[round(a, 6), round(b, 6)] for a, b in Tf]))

    # Relabel pieces largest-first, so colours and animation order follow area
    # (the order above is the greedy priority, needed to reproduce the result).
    rank = np.argsort(-areas, kind="stable")
    relabel = np.empty(k, np.int64)
    relabel[rank] = np.arange(k)
    which = relabel[which]
    T = [T[r] for r in rank]

    pad = args.pad if args.pad is not None else max(1, M // 25)
    lay = layout(M, sq, disk, sy, sx, which, T, pad)
    rgb = np.array([hex_rgb(c) for c in colors[:k]], np.uint8)
    bgc = np.array(hex_rgb(args.bg), np.uint8)
    if not args.no_png:
        os.makedirs(args.outdir, exist_ok=True)
        for p in render_pngs(lay, rgb, bgc, args.scale, args.outdir, args.prefix):
            print(p)
    if args.animate:
        d = os.path.dirname(args.animate)
        if d:
            os.makedirs(d, exist_ok=True)
        t1 = time.time()
        n, W, H = animate(lay, rgb, bgc, args.scale, args.animate, args.fps, args.move_time, log)
        log(f"wrote {n} frames at {W}x{H} in {time.time() - t1:.1f}s")
        print(args.animate)


if __name__ == "__main__":
    main()
