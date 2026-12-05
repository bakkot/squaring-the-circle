"""Tile *_both.png images into labelled contact sheets.

  uv run python contact_sheet.py out/seeds            # -> out/seeds/contact_sheet.png
  uv run python contact_sheet.py out/seeds 4 --bg '#f0e7d6'

batch.py and recolor.py make sheets automatically; this is for other folders.
"""

import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def natural_key(p):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", Path(p).name)]


def make_sheet(files, out, cols=3, width=800, labels=None, bg="black"):
    files = list(files)
    first = Image.open(files[0])
    h = width * first.height // first.width
    rows = (len(files) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * width, rows * h), bg)
    r, g, b = sheet.getpixel((0, 0))
    ink = "white" if 0.299 * r + 0.587 * g + 0.114 * b < 128 else "#333333"
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
    except OSError:
        font = ImageFont.load_default()
    for i, f in enumerate(files):
        x, y = (i % cols) * width, (i // cols) * h
        sheet.paste(Image.open(f).resize((width, h), Image.BOX), (x, y))
        label = labels[i] if labels else Path(f).name.removesuffix("both.png").rstrip("_")
        draw.text((x + 12, y + 6), label, fill=ink, font=font)
    sheet.save(out)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", help="folder containing *both.png images")
    ap.add_argument("cols", nargs="?", type=int, default=3, help="images per row (default: 3)")
    ap.add_argument("--bg", default="black", help="sheet background colour (default: black)")
    args = ap.parse_args()
    d = Path(args.dir)
    files = sorted(d.glob("*both.png"), key=natural_key)
    if not files:
        raise SystemExit(f"no *both.png files in {d}")
    print(make_sheet(files, d / "contact_sheet.png", args.cols, bg=args.bg))
