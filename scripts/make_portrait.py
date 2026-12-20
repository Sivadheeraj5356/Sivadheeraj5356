"""Portrait -> assets/portrait.txt.

Siva's only portrait is his avatar, and that file is a coarse halftone print:
big dots on a small canvas, with about 40 cells of real detail across the face.
Feeding it straight into an ASCII pass doubles the dither, so this melts the
dot grid back into tone (median + blur), stretches contrast, then sharpens the
features that carry the likeness (brows, eyes, nose, jaw) before the ramp pass.
The crop stops at the shoulders: below that the source has nothing to say.

Usage:
    python scripts/make_portrait.py [--cols 118] [--crop 6 4 388 302]
"""
import argparse
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "me.jpg"
OUT = ROOT / "assets" / "portrait.txt"

RAMP = " `.:~;=+?|)]oX#%&@"
BG_CUTOFF = 252      # paper-white background stays blank
CELL_ASPECT = 0.52   # a monospace cell is about half as wide as it is tall
DEFAULT_CROP = (6, 10, 388, 312)  # head, neck and collar; the torso below is mush


def convert(cols: int, crop: tuple, blur: float, median: int,
            unsharp: tuple, gamma: float, src: Path = SRC) -> list[str]:
    im = Image.open(src).convert("L").crop(crop)
    w, h = im.size
    rows = max(1, round(cols * (h / w) * CELL_ASPECT))
    scale = 4  # work above the character grid so the resize averages the dots
    big = im.resize((cols * scale, round(cols * scale * h / w)), Image.LANCZOS)
    if median:
        big = big.filter(ImageFilter.MedianFilter(median))
    if blur:
        big = big.filter(ImageFilter.GaussianBlur(blur))
    big = ImageOps.autocontrast(big, cutoff=1)
    if unsharp[0]:
        big = big.filter(ImageFilter.UnsharpMask(radius=unsharp[0],
                                                 percent=unsharp[1], threshold=2))
    small = big.resize((cols, rows), Image.LANCZOS)
    px = list(small.getdata())
    n = len(RAMP) - 1
    lines = []
    for r in range(rows):
        row = px[r * cols:(r + 1) * cols]
        lines.append("".join(
            " " if v > BG_CUTOFF else RAMP[min(n, int(((255 - v) / 255) ** gamma * n + 0.5))]
            for v in row).rstrip())
    while lines and not lines[-1]:
        lines.pop()
    while lines and not lines[0]:
        lines.pop(0)
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=SRC, help="a real photo, if he sends one")
    ap.add_argument("--cols", type=int, default=92)
    ap.add_argument("--crop", type=int, nargs=4, default=list(DEFAULT_CROP))
    ap.add_argument("--median", type=int, default=9)
    ap.add_argument("--blur", type=float, default=6.0)
    ap.add_argument("--unsharp", type=int, nargs=2, default=(20, 180))
    ap.add_argument("--gamma", type=float, default=0.9)
    a = ap.parse_args()
    lines = convert(a.cols, tuple(a.crop), a.blur, a.median, tuple(a.unsharp), a.gamma, a.source)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)} rows x {max(map(len, lines))} cols -> {OUT.name}")


if __name__ == "__main__":
    main()
