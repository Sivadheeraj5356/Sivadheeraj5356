"""Portrait -> character grid (digits and symbols) for the profile card.

The avatar is a coarse halftone print, so this melts the print's own screen
back into tone, lifts the features that carry the likeness (brow line, eye
sockets, nose, mouth, chin) and maps the result onto a ramp of characters.

Everything that decides how it looks is measured, not guessed:

* the ramp comes from assets/glyph_paths.json, where scripts/build_glyph_paths.py
  sorted the characters by how much ink each one actually puts on its cell;
* each cell takes the character whose measured coverage is closest to the tone
  the image asks for there, so the rendered portrait keeps the source's tone;
* the glyphs are drawn as vector paths from that same file, not as <text>, so
  what is measured here is what gets drawn on GitHub, whatever font the viewer
  has.

The crop stops at the chin. Below it the source has a white band across the
neck, and anything past that band reads as a separate island rather than as
part of the face.

Usage:
    python scripts/make_charface.py --dump
"""
import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "me.jpg"
GLYPHS = ROOT / "assets" / "glyph_paths.json"

# Head, hair crown to chin.
CROP = (100, 30, 355, 318)   # head, hair crown to chin

DATA = json.loads(GLYPHS.read_text())
FONT_SIZE = DATA["size"]
ADVANCE = DATA["advance"]
LINE = DATA["line"]
CAP = DATA["cap"]
RAMP = [g["ch"] for g in DATA["ramp"]]
COV = {g["ch"]: g["cov"] for g in DATA["ramp"]}

SCALE = 10                      # work this many times finer than the grid


def fit(box_w: float, box_h: float) -> tuple[int, int]:
    """Largest grid that holds the head inside box_w x box_h at true aspect."""
    cw, ch = CROP[2] - CROP[0], CROP[3] - CROP[1]
    cols, rows = int(box_w // ADVANCE), int(box_h // LINE)
    if cols * (ch / cw) * (ADVANCE / LINE) < rows:      # width binds
        rows = max(1, round(cols * (ch / cw) * (ADVANCE / LINE)))
    else:                                                # height binds
        cols = max(1, int(rows * (cw / ch) * (LINE / ADVANCE)))
    return cols, rows


def _filled(mask: np.ndarray) -> np.ndarray:
    """Fill the head from its border: everything the dots enclose is inside."""
    h, w = mask.shape
    outside = np.zeros_like(mask)
    dq = deque()
    for x in range(w):
        for y in (0, h - 1):
            if not mask[y, x] and not outside[y, x]:
                outside[y, x] = True
                dq.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if not mask[y, x] and not outside[y, x]:
                outside[y, x] = True
                dq.append((y, x))
    while dq:
        y, x = dq.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not mask[ny, nx] and not outside[ny, nx]:
                outside[ny, nx] = True
                dq.append((ny, nx))
    return ~outside


def fields(cols: int, rows: int, feat: float = 0.0, lift: float = 1.0,
           t0: float = 0.004, t1: float = 0.50, sharpen: float = 0.0,
           hard: bool = False, cap: float = 1.0, src: Path = SRC):
    """(ink, mask) per cell: ink 0=paper 1=solid, mask 1=inside the head."""
    im = Image.open(src).convert("L").crop(CROP)
    a = np.asarray(im).astype(np.float32)
    ink_px = np.clip((232.0 - a) / (232.0 - 30.0), 0, 1)

    # Average the print's own screen down to the cell: a gaussian of about one
    # dot pitch, then a box filter at cell size. The face has very little ink,
    # but what it has is the only honest tone in the file.
    smooth = np.asarray(Image.fromarray((ink_px * 255).astype(np.uint8))
                        .filter(ImageFilter.GaussianBlur(2.0))).astype(np.float32) / 255.0

    # Feature pass: dark thin structures (brow line, lids, nostrils, lip line)
    # recovered as extra ink at a scale of one to two cells.
    k = 7
    closing = np.asarray(Image.fromarray((smooth * 255).astype(np.uint8))
                         .filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k))
                         ).astype(np.float32) / 255.0
    bh = np.clip(closing - smooth, 0, None)
    ref = np.percentile(bh[bh > 0], 95) if (bh > 0).any() else 1.0
    bh = np.clip(bh / (ref + 1e-6), 0, 1)
    merged = np.clip(smooth + feat * bh * 0.35, 0, 1)

    def cells(arr):
        return np.asarray(Image.fromarray((arr * 255).astype(np.uint8))
                          .resize((cols, rows), Image.BOX)).astype(np.float32) / 255.0

    ink = cells(merged)
    ink = np.clip(ink * cap, 0, 1)
    if sharpen:
        g = Image.fromarray((ink * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0))
        ink = np.clip(ink + sharpen * (ink - np.asarray(g).astype(np.float32) / 255.0), 0, 1)
    ink = np.clip((ink - t0) / (t1 - t0), 0, 1) ** lift

    # Head mask: the print's dots closed up and filled.
    solid = Image.fromarray(((smooth > 0.03) * 255).astype(np.uint8))
    solid = solid.filter(ImageFilter.MaxFilter(2 * SCALE + 1)).filter(ImageFilter.MinFilter(2 * SCALE + 1))
    mask = _filled(np.asarray(solid) > 127)
    mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8))
                      .filter(ImageFilter.GaussianBlur(SCALE * 0.8))
                      .resize((cols, rows), Image.BOX)).astype(np.float32) / 255.0
    mask = np.clip(mask * 1.8, 0, 1)

    if hard:
        # Median the cell mask before thresholding: the print's dot cloud has
        # ragged edges, and a ragged silhouette reads as a defect, not as hair.
        m = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(3))
        mask = (np.asarray(m).astype(np.float32) / 255.0 > 0.5).astype(np.float32)
    return np.clip(ink, 0, 1), mask


def ease_masses(ink: np.ndarray, amount: float = 0.28) -> np.ndarray:
    """Let the big dark masses (the hair) sit below the small dark features.

    The hair and the eyes carry the same ink in the print, so a straight tone
    map draws them at the same weight and the eyes disappear into the hair.
    Scaling the tone of large dark areas back, and leaving small dark ones
    alone, keeps the eyes as the darkest thing in the portrait.
    """
    if not amount:
        return ink
    big = np.asarray(Image.fromarray((ink * 255).astype(np.uint8))
                     .filter(ImageFilter.GaussianBlur(max(2.0, ink.shape[0] / 5)))
                     ).astype(np.float32) / 255.0
    hairness = np.clip((big - 0.55) / 0.35, 0, 1)
    return np.clip(ink * (1 - amount * hairness), 0, 1)


def grid(ink: np.ndarray, mask: np.ndarray, mode: str = "ink",
         gain: float = 1.0, floor: float = 0.0) -> list[str]:
    """Characters per cell. mode=ink draws tone as ink (light card), mode=lit
    draws tone as light inside the head (dark card).

    `floor` is the lightest tone the head is allowed to fall to: the source's
    skin carries almost no ink, and without it the face dissolves into single
    marks instead of reading as a face.
    """
    if mode == "lit":
        target = mask * (floor + (1 - floor) * (1.0 - ink) ** 1.1)
    else:
        target = mask * (floor + (1 - floor) * ink)
    top = max(COV.values())
    rows, cols = ink.shape
    out = []
    for r in range(rows):
        line = []
        for c in range(cols):
            t = float(target[r, c]) * gain * top
            line.append(min(RAMP, key=lambda ch: abs(COV[ch] - t)))
        out.append("".join(line))
    return out


# What the card uses. The light card draws tone as ink on paper; the dark card
# draws it as light inside the head, and keeps a floor so the hair still reads
# as a texture instead of a hole.
TUNE = dict(t1=0.55, lift=1.30, hard=True)
EASE = 0.25
FLOOR = {"light": 0.16, "dark": 0.12}


AIR_TOP, AIR_BOTTOM, AIR_SIDE = 3, 4, 1   # blank cells inside the panel


def for_card(box_w: float, box_h: float):
    """{"light": grid, "dark": grid} and the grid size, for the card panel."""
    cols, rows = fit(box_w, box_h)
    ink, mask = fields(cols, rows, **TUNE)
    ink = ease_masses(ink, EASE)
    out = {}
    for name, mode in (("light", "ink"), ("dark", "lit")):
        lines = grid(ink, mask, mode, floor=FLOOR[name])
        lines = [" " * (cols + 2 * AIR_SIDE)] * AIR_TOP + [" " * AIR_SIDE + l + " " * AIR_SIDE for l in lines] \
                + [" " * (cols + 2 * AIR_SIDE)] * AIR_BOTTOM
        out[name] = lines
    return out, (cols + 2 * AIR_SIDE, rows + AIR_TOP + AIR_BOTTOM)


def svg_defs() -> str:
    s = FONT_SIZE / DATA["upem"]
    out = ["<defs>"]
    for g in DATA["ramp"]:
        if g["ch"] == " ":
            continue
        out.append(f'<g id="g{ord(g["ch"])}" transform="scale({s:.6f},-{s:.6f})">'
                   f'<path d="{g["d"]}"/></g>')
    out.append("</defs>")
    return "".join(out)


def svg_group(lines: list[str], x0: float, y0: float) -> str:
    baseline = (LINE + CAP) / 2.0
    parts = []
    for r, row in enumerate(lines):
        y = y0 + r * LINE + baseline
        for c, ch in enumerate(row):
            if ch == " ":
                continue
            parts.append(f'<use xlink:href="#g{ord(ch)}" x="{x0 + c * ADVANCE:.1f}" y="{y:.1f}"/>')
    return "".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", action="store_true")
    a = ap.parse_args()
    print("ramp:", "".join(RAMP), [COV[c] for c in RAMP])
    print("fit(410, 323):", fit(410, 323))
    if a.dump:
        cols, rows = fit(410, 323)
        ink, mask = fields(cols, rows)
        print("\n".join(grid(ink, mask, "ink")))


if __name__ == "__main__":
    main()
