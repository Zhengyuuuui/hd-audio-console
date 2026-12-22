"""Generates the HD Audio console app/tray icons (speaker mark).

Design: blue-grey gradient rounded tile, white speaker glyph with light-blue
sound arcs. Run with Pillow available:

    python scripts/make_audio_icons.py

Outputs: src-tauri/icons/{icon.png,128x128.png,32x32.png,icon.ico},
assets/{icon.png,icon.ico,tray.png}.
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ICON_DIR = ROOT / "src-tauri" / "icons"
ASSET_DIR = ROOT / "assets"
TOP = (71, 85, 105)  # slate-600
BOTTOM = (30, 41, 59)  # slate-800
WHITE = (255, 255, 255, 255)
ARC = (125, 211, 252, 255)  # sky-300


def render(size: int = 1024) -> Image.Image:
    s = size
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    # gradient tile with rounded corners
    grad = Image.new("RGBA", (s, s))
    px = grad.load()
    for y in range(s):
        t = y / max(1, s - 1)
        c = tuple(round(TOP[i] + (BOTTOM[i] - TOP[i]) * t) for i in range(3))
        for x in range(s):
            px[x, y] = (*c, 255)
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, s - 1, s - 1], radius=s // 5, fill=255)
    img.paste(grad, (0, 0), mask)

    d = ImageDraw.Draw(img)
    # speaker body: rectangle + cone
    cx, cy = s * 0.40, s * 0.50
    d.rectangle([s * 0.22, cy - s * 0.11, s * 0.34, cy + s * 0.11], fill=WHITE)
    d.polygon(
        [(s * 0.34, cy - s * 0.11), (s * 0.56, cy - s * 0.30),
         (s * 0.56, cy + s * 0.30), (s * 0.34, cy + s * 0.11)],
        fill=WHITE,
    )
    # sound arcs
    for r, w in ((0.20, 0.045), (0.30, 0.045)):
        box = [cx + s * 0.10 - s * r, cy - s * r, cx + s * 0.10 + s * r, cy + s * r]
        d.arc(box, start=-55, end=55, fill=ARC, width=max(2, int(s * w)))
    return img


def main() -> None:
    ICON_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    base = render(1024)
    base.resize((256, 256), Image.LANCZOS).save(ICON_DIR / "icon.png")
    base.resize((128, 128), Image.LANCZOS).save(ICON_DIR / "128x128.png")
    base.resize((32, 32), Image.LANCZOS).save(ICON_DIR / "32x32.png")
    ico_sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    base.save(ICON_DIR / "icon.ico", sizes=ico_sizes)
    base.resize((256, 256), Image.LANCZOS).save(ASSET_DIR / "icon.png")
    base.save(ASSET_DIR / "icon.ico", sizes=ico_sizes)
    base.resize((64, 64), Image.LANCZOS).save(ASSET_DIR / "tray.png")
    print("icons written")


if __name__ == "__main__":
    main()
