"""Portrait -> halftone dots for the profile card.

Siva's only portrait is his 460px avatar, and that file is itself a halftone
print: dark ink dots on white paper, ~5.45px apart. A character grid throws
that away twice (cell shape, then ramp steps), which is why the ASCII face
never resolved. A halftone screen keeps it: find the print's own dot grid,
measure the ink under each dot, and re-emit one vector circle per dot. Vector,
so it stays sharp at any size, and each theme gets the treatment that reads on
its own ground:

    ink  dark dots where the print has ink      (light card: the print itself)
    inv  light dots where the print has paper   (dark card: a positive image,
         clipped to the head silhouette, so hair stays dark and the face lit)

Usage:
    python scripts/make_halftone.py --mode ink --ink '#11111b' --bg '#eff1f5' --preview /tmp/p.svg
    python scripts/make_halftone.py --mode inv --preview /tmp/p_dark.svg
"""
import argparse
from collections import deque
from pathlib import Path

from PIL import Image, ImageFilter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "me.jpg"

CROP = (6, 10, 388, 312)        # head, neck and collar
INK_LO, INK_HI = 232, 30        # luminance -> ink amount
PITCH = 5.45                    # the avatar's own screen pitch, in source px
CURVE = {"ink": 0.70, "inv": 0.75}
RMAX = {"ink": 0.52, "inv": 0.50}


def _ink(src: Image.Image, crop: tuple = CROP) -> np.ndarray:
    a = np.asarray(src.convert("L").crop(crop)).astype(np.float32)
    return np.clip((INK_LO - a) / (INK_LO - INK_HI), 0, 1)


def _best_offset(profile: np.ndarray, pitch: float) -> float:
    best, best_off = -1.0, 0.0
    for off in np.arange(0, pitch, 0.05):
        idx = np.arange(off, len(profile) - 1, pitch).astype(int)
        s = float(profile[idx].mean())
        if s > best:
            best, best_off = s, float(off)
    return best_off


def _silhouette(cov: np.ndarray, pitch: float) -> np.ndarray:
    """Head region: close the gaps between dots, then fill from the border."""
    h, w = cov.shape
    solid = Image.fromarray(((cov > 0.05) * 255).astype(np.uint8))
    solid = solid.filter(ImageFilter.MaxFilter(11)).filter(ImageFilter.MinFilter(11))
    m = np.asarray(solid) > 127
    outside = np.zeros_like(m)
    dq = deque()
    for x in range(w):
        for y in (0, h - 1):
            if not m[y, x] and not outside[y, x]:
                outside[y, x] = True
                dq.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if not m[y, x] and not outside[y, x]:
                outside[y, x] = True
                dq.append((y, x))
    while dq:
        y, x = dq.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not m[ny, nx] and not outside[ny, nx]:
                outside[ny, nx] = True
                dq.append((ny, nx))
    return ~outside


def dots(box_w: float, box_h: float, mode: str = "ink",
         pitch: float = PITCH, curve: float | None = None,
         rmax: float | None = None, src: Path | None = None,
         crop: tuple = CROP) -> list[tuple[float, float, float]]:
    """One circle per dot of the source print, fitted into a box_w x box_h box."""
    ink = _ink(Image.open(src or SRC), crop)
    h, w = ink.shape
    curve = CURVE[mode] if curve is None else curve
    rmax = RMAX[mode] if rmax is None else rmax
    ox = _best_offset(ink.sum(0), pitch)
    oy = _best_offset(ink.sum(1), pitch)
    cov = np.asarray(
        Image.fromarray((ink * 255).astype(np.uint8))
        .filter(ImageFilter.BoxBlur(int(pitch // 2)))
    ).astype(np.float32) / 255
    mask = _silhouette(cov, pitch) if mode == "inv" else (cov > 0.04)

    raw = []
    for y in np.arange(oy, h, pitch):
        for x in np.arange(ox, w, pitch):
            iy, ix = int(y), int(x)
            if not mask[iy, ix]:
                continue
            c = float(cov[iy, ix])
            v = c if mode == "ink" else (1.0 - c)
            r = rmax * pitch * (v ** curve)
            if r < 0.22:
                continue
            raw.append((float(x), float(y), float(r)))
    if not raw:
        return []

    # Fit the drawn dots, radii included, so nothing is clipped at a box edge
    # and the portrait sits centred like the other theme.
    x_lo = min(x - r for x, _, r in raw)
    x_hi = max(x + r for x, _, r in raw)
    y_lo = min(y - r for _, y, r in raw)
    y_hi = max(y + r for _, y, r in raw)
    margin = 0.035 * min(box_w, box_h)
    sc = min((box_w - 2 * margin) / (x_hi - x_lo), (box_h - 2 * margin) / (y_hi - y_lo))
    dx = (box_w - (x_hi - x_lo) * sc) / 2 - x_lo * sc
    dy = (box_h - (y_hi - y_lo) * sc) / 2 - y_lo * sc
    return [(round(x * sc + dx, 1), round(y * sc + dy, 1), round(r * sc, 2))
            for x, y, r in raw]


def svg_group(d: list[tuple[float, float, float]], ink: str,
              x: float = 0.0, y: float = 0.0) -> str:
    body = "".join(f'<circle cx="{cx}" cy="{cy}" r="{r}"/>' for cx, cy, r in d)
    return f'<g fill="{ink}" transform="translate({x:.1f},{y:.1f})">{body}</g>'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("ink", "inv"), default="ink")
    ap.add_argument("--pitch", type=float, default=PITCH)
    ap.add_argument("--curve", type=float, default=None)
    ap.add_argument("--rmax", type=float, default=None)
    ap.add_argument("--source", type=Path, default=None, help="a real photo, if he sends one")
    ap.add_argument("--width", type=int, default=410)
    ap.add_argument("--height", type=int, default=324)
    ap.add_argument("--ink", default="#cdd6f4")
    ap.add_argument("--bg", default="#1e1e2e")
    ap.add_argument("--preview", default="/tmp/portrait_halftone.svg")
    args = ap.parse_args()

    d = dots(args.width, args.height, args.mode, args.pitch, args.curve,
             args.rmax, args.source)
    print(f"{len(d)} dots ({args.mode})")
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{args.width}" '
        f'height="{args.height}" viewBox="0 0 {args.width} {args.height}">'
        f'<rect width="{args.width}" height="{args.height}" fill="{args.bg}"/>'
        + svg_group(d, args.ink) + "</svg>\n"
    )
    Path(args.preview).write_text(svg, encoding="utf-8")
    print("wrote", args.preview, len(svg) // 1024, "KB")


if __name__ == "__main__":
    main()
