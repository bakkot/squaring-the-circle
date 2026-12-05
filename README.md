# Squaring the circle

![A square and a disk of equal area, each cut into the same seven coloured pieces](out.png)

**This readme and repo are entirely vibecoded.** I (bakkot) make no representations as to its quality. But I do like the pretty pictures!

A square cut into a handful of pieces that translate (no rotation, no flipping) to
form a disk of the same area, in the style of the
[Quanta Magazine animation](https://www.quantamagazine.org/an-ancient-geometry-problem-falls-to-new-mathematical-techniques-20220208/) about Tarski's
circle-squaring problem. That article was prompted by Máthé–Noel–Pikhurko,
"Circle Squaring with Pieces of Small Boundary and Low Borel Complexity"
([arXiv:2202.01412](https://arxiv.org/abs/2202.01412)); see also Marks–Unger,
"Borel Circle Squaring" ([arXiv:1612.05833](https://arxiv.org/abs/1612.05833)). In the real theorem the
pieces are infinitely intricate sets that can't be drawn; here everything is
pixels, so the pieces are ordinary (if ragged) sets.

The picture above is seed 1 with seven pieces in the `harvest` palette, at grid
800, with specks smaller than 6 pixels filled in (see [Dust cleanup](#dust-cleanup)).
To reproduce it exactly:

```sh
mkdir -p out
uv run python squaring.py --grid 800 --pieces 7 --seed 1 --max-dust 1 --palette harvest 2> out/seed1.log
uv run python cleanup.py out/seed1.log --palette harvest --min-size 6 --methods independent --outdir out/clean
cp out/clean/independent_both.png out.png
```

## How it works

On a pixel grid, take a square *S* and a pixel disk *D* with exactly the same
number of pixels. Choose *k* translation vectors and find a bijection
*f : S → D* such that *f(p) − p* is always one of them; piece *i* is the set of
pixels moved by vector *i*. Finding *f* is a bipartite perfect matching problem.

- **Translations** are found by hill-climbing: first until a perfect matching
  exists, then to reduce dust and balance piece areas.
- **The matching** (default `--method flow`) is solved as a smooth, fractional
  problem first (entropy-regularised transport with soft equal areas, a pull
  towards per-piece anchors, and a neighbour-agreement term, via Sinkhorn
  iterations), then rounded to an exact bijection with Hopcroft–Karp.
  `--method greedy` gives the shredded, stripier look of the original animation.
- Every result is checked to be an exact bijection by translations.

"Dust" is the fraction of pixels the final repair step had to move; it shows
up as specks and, when high, stripes.

## Setup

Uses [uv](https://docs.astral.sh/uv/); dependencies (numpy, numba, scipy,
pillow) install into `.venv` on first run. The animation needs `ffmpeg`.

## Usage

```sh
# One decomposition: out/square.png, out/circle.png, out/both.png
uv run python squaring.py --grid 1200 --pieces 7 --seed 3

# Many seeds in parallel, with contact sheets sorted least dusty first
uv run python batch.py 1-100 -- --pieces 7

# Re-render a favourite at higher resolution, in a palette, with the animation
uv run python squaring.py --grid 3000 --from-log out/batch/seed42.log --palette ocean --animate out/seed42.mp4
```

`uv run python squaring.py --help` (and likewise for the other scripts) gives
all the options. Seven pieces (`--pieces 7`) gives noticeably less dust than
six; six matches the Quanta animation.

### Palettes

`--palette` sets the background and piece colours: `quanta` (default, on
black), and for light backgrounds `quanta-light`, `matisse`, `bauhaus`,
`morandi`, `ocean`, `velvet`, `library` and `harvest`. `--bg` and `--colors`
override them. To try palettes on images you have already rendered, without
re-solving:

```sh
uv run python recolor.py out/batch --out out/palettes --seeds 3,7,42
```

### Dust cleanup

For wall art you may want to remove the remaining specks, at the cost of the
picture no longer being an exact decomposition. `cleanup.py` tries several
approaches (exact re-solving; recolouring the same pixels on both sides; a
plain image filter on each side). The image filter looks best; with a 6-pixel
threshold at grid 800 it changes about 2% of pixels.

```sh
# Compare methods at grid 800
uv run python cleanup.py out/batch/seed1.log --palette harvest --min-size 6 --outdir out/clean

# Filter a large render directly (scale the threshold with grid², e.g. 6 at 800 ≈ 600 at 8000)
uv run python cleanup.py --image out/print/seed1_both.png --palette harvest --min-size 150 --out out/print/seed1_clean
```

### Printing

A 2:1 image suits 12×24 or 15×30 prints. Grid 8000 gives a 10308 × 5154 image
(about 340 ppi at 30″ wide); it takes about 8 minutes and 13 GB of memory.

## Files

| File | Purpose |
| --- | --- |
| `squaring.py` | search, solve, verify, render stills and animation |
| `batch.py` | run many seeds in parallel; summary and contact sheets |
| `contact_sheet.py` | tile images into labelled sheets |
| `recolor.py` | swap palettes on existing renders |
| `cleanup.py` | dust cleanup experiments and print filtering |
