"""Pixelated "circle squaring" by translations, in the style of the Quanta animation.

Setup: a pixel grid (by default a window on the plane; with --torus, a torus
Z_M x Z_M, as in the real proofs) containing a square S and a disk D with exactly
the same number of pixels. We look for k translation vectors t_1..t_k and a
bijection f: S -> D such that f(p) - p is always one of the t_i (mod M). Piece i
is then {p in S : f(p) = p + t_i}; moving each piece by its own vector turns the
square into the disk, no rotations needed.

Finding f is a perfect bipartite matching problem (each square pixel has at most
k candidate disk pixels). Two ways to choose among the many solutions:

  --method flow (default): solve a smooth, fractional version first (an
    entropy-regularised transport problem with equal-ish piece areas and a pull
    towards per-piece anchor points, solved by Sinkhorn iterations, plus a
    neighbour-agreement term), then round it to an exact bijection. Gives
    coherent, blobby pieces with little dust; details in the "Flow method" comments in the code.
  --method greedy: seed greedily in translation order (big coherent pieces),
    then repair with Hopcroft-Karp, whose augmenting paths give the shredded,
    often stripy, texture. Closer to the look of the Quanta animation.

Either way the final result is checked to be an exact bijection. The translation
vectors themselves are found by hill-climbing: first on the matching deficiency,
then on dust and piece-area balance.

Usage:
  # Search for translations and write out/square.png, out/circle.png, out/both.png
  uv run python squaring.py --grid 1200 --seed 3

  # Re-use the translations printed by an earlier run (skips the search), at a
  # finer grid, upscaled 2x, plus the animation
  uv run python squaring.py --grid 3000 --translations '[[-0.056451,-0.023002], ...]' \\
      --scale 2 --animate out/anim.mp4

  # Or straight from a saved log, e.g. one written by batch.py
  uv run python squaring.py --grid 3000 --from-log out/batch/seed7.log --animate out/seed7.mp4

  # Run many seeds and browse contact sheets (see batch.py --help)
  uv run python batch.py 1-100

  # Light-background colour schemes for prints: --palette quanta (default,
  # black), quanta-light, matisse, bauhaus, morandi, ocean,
  # velvet, library, harvest. To preview other
  # palettes on images you already have, without re-solving, see recolor.py.
  uv run python squaring.py --grid 3000 --from-log out/batch/seed7.log --palette matisse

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
from numba import njit, prange
from PIL import Image

# Named palettes: (background, piece colours). "quanta" roughly matches the
# animation; the others are for prints on a light background. Pieces take
# colours in translation order, so k pieces use the first k colours.
PALETTES = {
    "quanta": ("#000000", ["#4fe04a", "#3aa8f0", "#f2604a", "#f8e6ae", "#7a2a08", "#3434e6",
                           "#e04ac8", "#f0c020", "#20c0b0", "#a070f0"]),
    # Original colours on paper, with the cream piece swapped for yellow.
    "quanta-light": ("#f4f0e6", ["#4fe04a", "#3aa8f0", "#f2604a", "#f0c020", "#7a2a08", "#3434e6",
                                 "#e04ac8", "#20c0b0"]),
    # Paper cut-outs: cobalt, vermilion, lemon, leaf, pink, black, sky.
    "matisse": ("#f4efe4", ["#1d4e9e", "#e2472f", "#f2c230", "#3f8f4e", "#f08fa8", "#1e1e1e",
                            "#79b8dc", "#d9702b"]),
    # Primaries plus a few supporting colours, on warm cream.
    "bauhaus": ("#efe8d8", ["#c8352b", "#e8b221", "#234e8c", "#222222", "#8c8c86", "#8fb8d8",
                            "#2f7f7a", "#9a4f7a"]),
    # Muted, dusty colours.
    "morandi": ("#ece6dc", ["#b8613f", "#cf9a8e", "#c9a043", "#7e8a55", "#86a2b6", "#6b4559",
                            "#2e5b5f", "#a3a08f"]),
    # Rich earth tones, chosen to sit beside green velvet: oxblood, rust,
    # mustard, forest, deep teal, chocolate, camel.
    "velvet": ("#efe6d4", ["#6e1f24", "#b5532a", "#d49a2a", "#2f5a3c", "#1f4a5a", "#4a2e1f",
                           "#c9a77a", "#7f9a9a"]),
    # Old library: burgundy, ochre, bottle green, navy, tobacco, espresso, verdigris.
    "library": ("#ece2cc", ["#7a2430", "#c08a2e", "#244636", "#23395b", "#8a5a2b", "#3a2a22",
                            "#7f9a9a", "#c9a77a"]),
    # Autumnal: brick, pumpkin, mustard, olive, deep teal, aubergine, slate blue.
    "harvest": ("#f0e7d6", ["#8c2f1b", "#c7742b", "#e0b048", "#5d6b2f", "#264e4a", "#5a2a3a",
                            "#4f6d7a", "#7f9a9a"]),
    # Blues and greens with coral and sand accents.
    "ocean": ("#f1ece0", ["#1b2a4a", "#3a6fb0", "#8fb5dc", "#2f7d7a", "#9fd0bc", "#e07a5f",
                          "#e8b860", "#6b5b95"]),
}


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
def _hopcroft_karp(adj, eo, matchL, matchR):
    # eo[u] is the order in which vertex u tries its k edges.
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
                v = adj[u, eo[u, j]]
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
                    v = adj[u, eo[u, ptr[u]]]
                    if v < 0:
                        ptr[u] += 1
                        continue
                    w = matchR[v]
                    if w == -1:
                        if dist[u] + 1 == found:
                            # Augment along the stack.
                            for d in range(sp, -1, -1):
                                uu = stack[d]
                                vv = adj[uu, eo[uu, ptr[uu]]]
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
    eo = np.ascontiguousarray(np.broadcast_to(np.arange(adj.shape[1]), adj.shape))
    deficiency = _hopcroft_karp(adj, eo, matchL, matchR)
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
# Flow method: solve a fractional (entropy-regularised) version, then round.
#
# Variables f[x, t] >= 0 say how much of square pixel x moves by T[t]. We ask:
#   sum_t f[x, t] = 1                 (every square pixel goes somewhere)
#   sum_t f[y - T[t], t] = 1          (every disk pixel is covered once)
#   sum_x f[x, t] ~= n / k            (pieces of similar area; soft)
# and minimise sum f * C - eps * entropy(f), where C[x, t] = |x - a_t|^2 pulls
# piece t towards an anchor point a_t. The optimum has the form
#   f[x, t] = exp((u[x] + v[x + T[t]] + w[t] - C[x, t]) / eps)
# and the potentials u, v, w are found by Sinkhorn iterations (alternately
# fixing each family of marginals). Small eps gives nearly 0/1 solutions with
# coherent pieces; a mean-field Potts term (re-solving with a bonus for agreeing
# with blurred neighbours, on both the square and the disk side) then removes
# most of the remaining speckle. Finally we round to an exact bijection: greedy
# in decreasing order of f, then Hopcroft-Karp with each pixel trying its
# translations in order of f.


@njit(parallel=True, cache=True)
def _sinkhorn(adj, radj, C, eps_list, iters, target, tau, u, v, w):
    n, k = adj.shape
    NEG = -1e300
    nb = 256
    bmax = np.empty((nb, k))
    bsum = np.empty((nb, k))
    for eps in eps_list:
        for _ in range(iters):
            for x in prange(n):
                m = NEG
                for t in range(k):
                    y = adj[x, t]
                    if y >= 0:
                        m = max(m, (v[y] + w[t] - C[x, t]) / eps)
                s = 0.0
                for t in range(k):
                    y = adj[x, t]
                    if y >= 0:
                        s += np.exp((v[y] + w[t] - C[x, t]) / eps - m)
                u[x] = -eps * (m + np.log(s))
            if target > 0:
                # Column log-sum-exps, in blocks so they parallelise.
                for b in prange(nb):
                    lo = b * n // nb
                    hi = (b + 1) * n // nb
                    for t in range(k):
                        m = NEG
                        for x in range(lo, hi):
                            y = adj[x, t]
                            if y >= 0:
                                m = max(m, (u[x] + v[y] - C[x, t]) / eps)
                        s = 0.0
                        if m > NEG:
                            for x in range(lo, hi):
                                y = adj[x, t]
                                if y >= 0:
                                    s += np.exp((u[x] + v[y] - C[x, t]) / eps - m)
                        bmax[b, t] = m
                        bsum[b, t] = s
                for t in range(k):
                    m = NEG
                    for b in range(nb):
                        m = max(m, bmax[b, t])
                    s = 0.0
                    for b in range(nb):
                        if bsum[b, t] > 0:
                            s += bsum[b, t] * np.exp(bmax[b, t] - m)
                    # KL-penalised ("unbalanced") update: tau -> inf is a hard constraint.
                    w[t] = (tau / (tau + eps)) * eps * (np.log(target) - m - np.log(s))
            for y in prange(n):
                m = NEG
                for t in range(k):
                    x = radj[y, t]
                    if x >= 0:
                        m = max(m, (u[x] + w[t] - C[x, t]) / eps)
                s = 0.0
                for t in range(k):
                    x = radj[y, t]
                    if x >= 0:
                        s += np.exp((u[x] + w[t] - C[x, t]) / eps - m)
                v[y] = -eps * (m + np.log(s))


@njit(cache=True)
def _greedy_sorted(adj, order, matchL, matchR):
    k = adj.shape[1]
    for e in order:
        x = e // k
        y = adj[x, e % k]
        if y >= 0 and matchL[x] == -1 and matchR[y] == -1:
            matchL[x] = y
            matchR[y] = x


class FlowOpts:
    def __init__(self, eps=0.003, smooth=0.02, rounds=6, sigma=0.0025, tau=0.05, anchors="inward",
                 anchor_dist=0.35, coarse_grid=600, seed=0):
        self.__dict__.update(locals())
        del self.__dict__["self"]


def _fill_nearest(img, mask):
    """Extend values defined on mask to the whole image (nearest neighbour)."""
    from scipy.ndimage import distance_transform_edt

    idx = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return img[idx[0], idx[1]]


def _flow_level(M, frac, Tf, o, wrap, log, init=None):
    from scipy.ndimage import gaussian_filter

    sq, disk = make_shapes(M, frac)
    T = to_pixels(Tf, M)
    adj, sy, sx = build_adjacency(sq, disk, T, None, wrap)
    n, k = adj.shape
    radj = -np.ones((n, k), np.int64)
    for t in range(k):
        ok = adj[:, t] >= 0
        radj[adj[ok, t], t] = np.nonzero(ok)[0]

    # Anchor cost, in units of the square's side.
    s = np.sqrt(n)
    c = np.array([sy.mean(), sx.mean()])
    Ta = np.array(T, float)
    if o.anchors == "inward":
        # Pixels that need translation t tend to sit on the side t points away from.
        norm = np.maximum(np.linalg.norm(Ta, axis=1), 1e-9)[:, None]
        A = c - o.anchor_dist * s * Ta / norm
    else:
        A = c + np.random.default_rng(o.seed).uniform(-o.anchor_dist, o.anchor_dist, (k, 2)) * s
    P = np.stack([sy, sx], 1).astype(float)
    C = ((P[:, None, :] - A[None]) ** 2).sum(-1) / s**2

    dy, dx = np.nonzero(disk)  # disk pixel coordinates, in disk-index order
    if init is None:
        u, v, w = np.zeros(n), np.zeros(n), np.zeros(k)
        sched, iters, rounds = np.geomspace(1.0, o.eps, 12), 150, o.rounds
    else:
        # Warm start from a coarser level.
        Mc, (cu, csy, csx), (cv, cdy, cdx), w = init
        r = Mc / M

        def interp(vals, ys, xs, py, px):
            img = np.zeros((Mc, Mc))
            mask = np.zeros((Mc, Mc), bool)
            img[ys, xs] = vals
            mask[ys, xs] = True
            img = _fill_nearest(img, mask)
            return img[np.clip(np.round(py * r).astype(int), 0, Mc - 1), np.clip(np.round(px * r).astype(int), 0, Mc - 1)]

        u = interp(cu, csy, csx, sy, sx)
        v = interp(cv, cdy, cdx, dy, dx)
        w = w.copy()
        sched, iters, rounds = np.array([o.eps]), 100, 2

    t0 = time.time()
    _sinkhorn(adj, radj, C, sched, iters, n / k, o.tau, u, v, w)
    sigma = o.sigma * M
    Cc = C

    def logf():
        vy = np.where(adj >= 0, v[np.maximum(adj, 0)], 0.0)
        return np.where(adj >= 0, (u[:, None] + vy + w[None] - Cc) / o.eps, -np.inf)

    for _ in range(rounds if o.smooth > 0 else 0):
        f = np.exp(logf())
        bonus = np.zeros_like(C)
        for t in range(k):
            img = np.zeros((M, M))
            img[sy, sx] = f[:, t]
            bonus[:, t] += gaussian_filter(img, sigma)[sy, sx]
            ok = adj[:, t] >= 0
            ty, tx = dy[adj[ok, t]], dx[adj[ok, t]]
            img = np.zeros((M, M))
            img[ty, tx] = f[ok, t]
            bonus[ok, t] += gaussian_filter(img, sigma)[ty, tx]
        Cc = C - o.smooth * bonus
        _sinkhorn(adj, radj, Cc, np.array([o.eps]), iters, n / k, o.tau, u, v, w)
    lf = logf()
    f = np.exp(lf)
    log(f"  [flow M={M}] {time.time() - t0:.1f}s; mean row-sum error {np.abs(f.sum(1) - 1).mean():.4f}, "
        f"{(f.max(1) > 0.9).mean():.0%} of pixels decided")
    state = (M, (u, sy, sx), (v, dy, dx), w)
    return sq, disk, adj, sy, sx, lf, state


def flow_match(M, frac, Tf, o, wrap, log):
    init = None
    if M > o.coarse_grid:
        *_, init = _flow_level(o.coarse_grid, frac, Tf, o, wrap, log)
    sq, disk, adj, sy, sx, lf, _ = _flow_level(M, frac, Tf, o, wrap, log, init)
    n, k = adj.shape
    flat = lf.ravel()
    order = np.argsort(-flat, kind="stable")
    order = order[np.isfinite(flat[order])]
    matchL = -np.ones(n, np.int64)
    matchR = -np.ones(n, np.int64)
    _greedy_sorted(adj, order, matchL, matchR)
    greedy = matchL.copy()
    eo = np.ascontiguousarray(np.argsort(-lf, axis=1))
    deficiency = _hopcroft_karp(adj, eo, matchL, matchR)
    return sq, disk, (deficiency, adj, matchL, sy, sx, greedy)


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


def animate(lay, rgb, bgc, scale, path, fps, move_time, log, order=None, gray="#8c8c8c", hole="#1c1c1c", ghost="#161616"):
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
    for step, i in enumerate(range(k) if order is None else order):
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
        log(f"  animated piece {step + 1}/{k}")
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
    ap.add_argument("--seed", type=int, default=0, help="random seed for the translation search")
    ap.add_argument("--search-grid", type=int, default=200,
                    help="grid used for the initial hill-climb (then refined by doubling up to --grid)")
    ap.add_argument("--translations", help="JSON list of [dy, dx] pairs as fractions of the grid; skips the search")
    ap.add_argument("--from-log", metavar="PATH",
                    help="take the translations from the log (stderr) of an earlier run, e.g. out/batch/seed7.log")
    ap.add_argument("--balance", type=float, default=1.0,
                    help="when optimising, weight of piece-area evenness vs. less dust (0 = only reduce dust)")
    ap.add_argument("--optimise", type=int, default=300, metavar="ITERS",
                    help="hill-climbing iterations spent improving an exact solution (0 = take the first one)")
    ap.add_argument("--method", choices=["flow", "greedy"], default="flow",
                    help="flow: solve a smooth fractional version and round it (coherent pieces, little dust); "
                         "greedy: greedy + Hopcroft-Karp repair (closer to the Quanta look, dustier)")
    ap.add_argument("--eps", type=float, default=0.003,
                    help="flow: entropy regularisation; smaller = sharper, more decided pieces (slower)")
    ap.add_argument("--smooth", type=float, default=0.02,
                    help="flow: strength of the neighbour-agreement term (0 = off: grainier; larger = blobbier)")
    ap.add_argument("--smooth-radius", type=float, default=0.0025,
                    help="flow: blur radius for neighbour agreement, as a fraction of the grid")
    ap.add_argument("--area-strength", type=float, default=0.05,
                    help="flow: how hard to push piece areas towards equal (soft constraint)")
    ap.add_argument("--anchors", choices=["inward", "random"], default="inward",
                    help="flow: where each piece is pulled towards")
    ap.add_argument("--max-dust", type=float, default=0.08,
                    help="flow: if the result's dust is above this (often stripy), search for new "
                         "translations and try again (only when not given --translations/--from-log)")
    ap.add_argument("--max-attempts", type=int, default=5, help="limit for --max-dust retries")
    ap.add_argument("--scan-order", action="store_true", help="greedy: process pixels in scan order (streaky texture)")
    ap.add_argument("--scale", type=int, default=1, help="nearest-neighbour upscale factor for the output")
    ap.add_argument("--pad", type=int, default=None, help="margin in grid pixels (default: 4%% of grid)")
    ap.add_argument("--palette", choices=list(PALETTES), default="quanta",
                    help="named colour scheme (background and piece colours); --bg/--colors override it")
    ap.add_argument("--bg", help="background colour (default: from --palette)")
    ap.add_argument("--colors", help="comma-separated hex colours, one per piece (default: from --palette)")
    ap.add_argument("--outdir", default="out", help="where to write the PNGs (default: out)")
    ap.add_argument("--prefix", default="", help="prefix for output file names, e.g. seed7_")
    ap.add_argument("--no-png", action="store_true", help="skip the still images")
    ap.add_argument("--animate", metavar="PATH", help="also write an animation (e.g. out/anim.mp4, via ffmpeg)")
    ap.add_argument("--fps", type=int, default=30, help="animation frame rate (default: 30)")
    ap.add_argument("--move-time", type=float, default=1.1, help="seconds each piece takes to slide over")
    args = ap.parse_args()

    log = lambda msg: print(msg, file=sys.stderr, flush=True)
    M, frac, k, wrap = args.grid, args.frac, args.pieces, args.torus
    colors = args.colors.split(",") if args.colors else PALETTES[args.palette][1]
    args.bg = args.bg or PALETTES[args.palette][0]

    t0 = time.time()
    if args.from_log:
        lines = [l for l in open(args.from_log) if l.startswith("translations (fractions of grid):")]
        if not lines:
            raise SystemExit(f"no translations line in {args.from_log}")
        args.translations = lines[-1].split(":", 1)[1]
    given = args.translations is not None
    if given:
        Tf = json.loads(args.translations)
        k = len(Tf)
    if len(colors) < k:
        raise SystemExit(f"need at least {k} colours")

    def solve(Tf):
        if args.method == "flow":
            opts = FlowOpts(eps=args.eps, smooth=args.smooth, sigma=args.smooth_radius, tau=args.area_strength,
                            anchors=args.anchors, seed=args.seed)
            return flow_match(M, frac, Tf, opts, wrap, log)
        sq, disk = make_shapes(M, frac)
        return sq, disk, match(sq, disk, to_pixels(Tf, M), None if args.scan_order else args.seed, wrap)

    # High-dust flow results tend to be stripy; when we chose the translations
    # ourselves, reject those and search again (deterministically re-seeded).
    retry = not given and args.method == "flow" and args.max_dust < 1
    best = None
    for attempt in range(args.max_attempts if retry else 1):
        if not given:
            search_seed = args.seed + 1_000_003 * attempt
            log(f"searching for {k} translations (grid {M}, frac {frac}, seed {args.seed}"
                + (f", attempt {attempt + 1}" if attempt else "") + f", {'torus' if wrap else 'plane'})...")
            Tf = find_translations(M, frac, k, search_seed, log, wrap, args.search_grid, args.balance, args.optimise)
        sq, disk, res = solve(Tf)
        d = piece_stats(res[1], res[2], res[5])[0]
        if best is None or d < best[0]:
            best = (d, Tf, sq, disk, res)
        if not retry or d <= args.max_dust:
            break
        log(f"  dust {d:.3f} > --max-dust {args.max_dust}; retrying with a new search")
    else:
        if retry:
            log(f"  no attempt reached --max-dust {args.max_dust}; keeping the best (dust {best[0]:.3f})")
    _, Tf, sq, disk, res = best
    T = to_pixels(Tf, M)
    deficiency, adj, matchL, sy, sx, greedy = res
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
    log(f"dust (pixels moved by the repair step) {dust:.3f}, piece areas " + " ".join(f"{a:.2f}" for a in sorted(areas, reverse=True)))
    log("translations (fractions of grid): " + json.dumps([[round(a, 6), round(b, 6)] for a, b in Tf]))

    # Colours follow the translation order (stable across resolutions); the
    # animation moves the largest pieces first.
    anim_order = np.argsort(-areas, kind="stable")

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
        n, W, H = animate(lay, rgb, bgc, args.scale, args.animate, args.fps, args.move_time, log, anim_order)
        log(f"wrote {n} frames at {W}x{H} in {time.time() - t1:.1f}s")
        print(args.animate)


if __name__ == "__main__":
    main()
