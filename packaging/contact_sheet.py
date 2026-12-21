#!/usr/bin/env python3
"""contact_sheet.py OUT.png VIDEO1 [VIDEO2 ...] — one row of frames per video."""
import sys
import imageio.v2 as imageio
from PIL import Image, ImageDraw

out, vids = sys.argv[1], sys.argv[2:]
rows = []
for v in vids:
    frames = [Image.fromarray(f) for f in imageio.mimread(v, memtest=False)]
    th = 200
    frames = [f.resize((int(f.width * th / f.height), th)) for f in frames]
    w = sum(f.width for f in frames) + 4 * (len(frames) - 1)
    row = Image.new("RGB", (w, th + 26), (20, 20, 24))
    x = 0
    for f in frames:
        row.paste(f, (x, 26))
        x += f.width + 4
    ImageDraw.Draw(row).text((6, 6), v.rsplit("/", 1)[-1], fill=(230, 230, 230))
    rows.append(row)
W = max(r.width for r in rows)
sheet = Image.new("RGB", (W, sum(r.height + 8 for r in rows)), (20, 20, 24))
y = 0
for r in rows:
    sheet.paste(r, (0, y))
    y += r.height + 8
sheet.save(out)
print(out, sheet.size)
