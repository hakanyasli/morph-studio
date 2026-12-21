#!/usr/bin/env python3
"""Render the Morph Studio logo (red⇄violet yin-yang) into a macOS .icns."""
import os
import shutil
import subprocess
import sys
from PIL import Image, ImageDraw

RED, VIOLET = (224, 50, 44), (123, 47, 190)
OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def lerp(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def logo(px=1024):
    s = 4                                   # supersample for smooth edges
    W = px * s
    img = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = int(W * 0.09)
    d.rounded_rectangle([pad, pad, W - pad, W - pad], radius=int(W * 0.2),
                        fill=(28, 28, 32, 255))
    cx = cy = W // 2
    r = int(W * 0.30)
    box = [cx - r, cy - r, cx + r, cy + r]
    n = 64
    step = 180.0 / n
    # PIL angles run clockwise from 3 o'clock; mirror tkinter's layout
    for i in range(n):
        d.pieslice(box, -(90 + (i + 1) * step) - 0.5, -(90 + i * step) + 0.5,
                   fill=lerp(RED, VIOLET, i / (n - 1)))
        d.pieslice(box, -(-90 + (i + 1) * step) - 0.5, -(-90 + i * step) + 0.5,
                   fill=lerp(VIOLET, RED, i / (n - 1)))
    h = r // 2
    d.ellipse([cx - h, cy - r, cx + h, cy], fill=lerp(VIOLET, RED, 0.15))
    d.ellipse([cx - h, cy, cx + h, cy + r], fill=lerp(RED, VIOLET, 0.15))
    return img.resize((px, px), Image.LANCZOS)


def main():
    base = logo(1024)
    png = os.path.join(OUT_DIR, "icon_1024.png")
    base.save(png)
    iconset = os.path.join(OUT_DIR, "MorphStudio.iconset")
    shutil.rmtree(iconset, ignore_errors=True)
    os.makedirs(iconset)
    for size in (16, 32, 128, 256, 512):
        base.resize((size, size), Image.LANCZOS).save(
            os.path.join(iconset, f"icon_{size}x{size}.png"))
        base.resize((size * 2, size * 2), Image.LANCZOS).save(
            os.path.join(iconset, f"icon_{size}x{size}@2x.png"))
    icns = os.path.join(OUT_DIR, "MorphStudio.icns")
    subprocess.run(["iconutil", "-c", "icns", iconset, "-o", icns], check=True)
    shutil.rmtree(iconset, ignore_errors=True)
    print(icns)


if __name__ == "__main__":
    sys.exit(main())
