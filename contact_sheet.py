"""Tile the *_both.png images in a directory into one labelled contact sheet.

  uv run python contact_sheet.py out/seeds            # -> out/seeds/contact_sheet.png
"""

import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

d = Path(sys.argv[1])
cols = int(sys.argv[2]) if len(sys.argv) > 2 else 3
width = 800
files = sorted(d.glob("*both.png"), key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)])
if not files:
    raise SystemExit(f"no *both.png files in {d}")
first = Image.open(files[0])
h = width * first.height // first.width
rows = (len(files) + cols - 1) // cols
sheet = Image.new("RGB", (cols * width, rows * h), "black")
draw = ImageDraw.Draw(sheet)
try:
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
except OSError:
    font = ImageFont.load_default()
for i, f in enumerate(files):
    x, y = (i % cols) * width, (i // cols) * h
    sheet.paste(Image.open(f).resize((width, h), Image.BOX), (x, y))
    draw.text((x + 12, y + 6), f.name.removesuffix("both.png").rstrip("_"), fill="white", font=font)
out = d / "contact_sheet.png"
sheet.save(out)
print(out)
