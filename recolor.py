"""Recolour existing output images into other palettes, without re-solving.

Each pixel of a squaring.py image is either the background or exactly one piece
colour, so a palette swap is an exact colour lookup. The source images must have
been rendered with a known palette (--from, default "quanta").

  # out/batch/seed*_both.png -> out/palettes/<palette>/seed*_both.png + sheet.png,
  # for every named palette
  uv run python recolor.py out/batch --out out/palettes

  # Only some palettes, only some seeds
  uv run python recolor.py out/batch --out out/palettes --palettes matisse,ocean --seeds 3,7,42
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from contact_sheet import make_sheet, natural_key
from squaring import PALETTES, hex_rgb


def recolor(img, src, dst):
    """Map src (bg, colours) to dst (bg, colours) exactly; unknown colours are an error."""
    a = np.asarray(img.convert("RGB"))
    src_idx = {tuple(hex_rgb(c)): i for i, c in enumerate([src[0], *src[1]])}
    dc = np.array([hex_rgb(c) for c in [dst[0], *dst[1]]], np.uint8)
    u, inv = np.unique(a.reshape(-1, 3), axis=0, return_inverse=True)
    try:
        lut = np.array([src_idx[tuple(int(v) for v in c)] for c in u])
    except KeyError:
        raise ValueError("image has colours not in the source palette") from None
    if lut.max() >= len(dc):
        raise ValueError(f"destination palette has only {len(dc) - 1} piece colours")
    return Image.fromarray(dc[lut[inv.ravel()]].reshape(a.shape))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("indir", help="folder of images rendered with the --from palette, e.g. out/batch")
    ap.add_argument("--out", default="out/palettes", help="writes <out>/<palette>/... (default: out/palettes)")
    ap.add_argument("--from", dest="src", default="quanta", choices=list(PALETTES), help="palette the input images use (default: quanta)")
    ap.add_argument("--palettes", help="comma-separated names (default: all except --from)")
    ap.add_argument("--seeds", help="comma-separated seed numbers (default: all)")
    ap.add_argument("--glob", default="*_both.png", help="which files to recolour (default: *_both.png)")
    args = ap.parse_args()

    names = args.palettes.split(",") if args.palettes else [p for p in PALETTES if p != args.src]
    files = sorted(Path(args.indir).glob(args.glob), key=natural_key)
    if args.seeds:
        want = {f"seed{s}" for s in args.seeds.split(",")}
        files = [f for f in files if f.name.split("_")[0] in want]
    if not files:
        raise SystemExit("no matching images")
    # Keep the batch's dust ordering if there is one.
    summary = Path(args.indir) / "summary.tsv"
    labels = {f.name.split("_")[0]: f.name.split("_")[0] for f in files}
    if summary.exists():
        rank = {}
        for i, line in enumerate(summary.read_text().splitlines()[1:]):
            seed, dust = line.split("\t")[:2]
            rank[f"seed{seed}"] = i
            labels[f"seed{seed}"] = f"seed {seed}  (dust {dust})"
        files.sort(key=lambda f: rank.get(f.name.split("_")[0], 1 << 30))

    for name in names:
        od = Path(args.out) / name
        od.mkdir(parents=True, exist_ok=True)
        outs = []
        for f in files:
            o = od / f.name
            recolor(Image.open(f), PALETTES[args.src], PALETTES[name]).save(o)
            outs.append(o)
        bg = PALETTES[name][0]
        print(make_sheet(outs, od / "sheet.png", labels=[labels.get(o.name.split("_")[0]) for o in outs], bg=bg))


if __name__ == "__main__":
    main()
