"""Bake the portrait's characters into assets/glyph_paths.json.

Two things get measured here, with the real font at the real size:

* the ramp order, by how much ink each character puts on its cell when it is
  rendered (a heavy glyph at 8px is not heavy at 14px, and coverage does not
  follow how dark a character looks in an editor);
* the glyph outlines, as vector paths, so the card draws the same shapes on
  every viewer's machine instead of whatever monospace their OS ships.

The render (scripts/profile_card.py) only reads the JSON, so the daily
workflow keeps working with pillow and numpy alone. Run this by hand after
changing the font, the size, or the character set:

    python scripts/build_glyph_paths.py [--font PATH] [--size 12]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "glyph_paths.json"

FONT = "/usr/share/fonts/truetype/noto/NotoSansMono-SemiCondensedBlack.ttf"
SIZE = 13.4
LINE = 9.6312                    # tight leading: the cells stack without gaps

# The six tones the card was signed off with. Pinned, so a rebuild at another
# size keeps the same characters instead of re-picking near-neighbours.
KEEP = " ;!720"

# Digits and symbols only, as asked. The ramp below is picked out of these by
# measured coverage; `prefer` breaks ties toward the ones that read cleanest.
CANDIDATES = " .-:;!_*+=?]}1234567890%$&@#"
PREFER = ".-:;+=4968#0@%&$!?*12345]}79"
STEPS = 6


def coverage(ch: str, font: ImageFont.FreeTypeFont, advance: float, line: float,
             size: float) -> float:
    """Ink the character actually puts inside one cell, 0..1."""
    if ch == " ":
        return 0.0
    w, h = max(1, int(round(advance))), max(1, int(round(line)))
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((0, (line + 0.729 * size) / 2), ch, font=font,
                            fill=255, anchor="ls")
    return float((np.asarray(im).astype(np.float32) / 255.0).mean())


def pick_ramp(cov: dict[str, float], steps: int = STEPS) -> list[str]:
    """Evenly spaced steps through measured coverage, digits and symbols."""
    order = sorted((c for c in cov if c != " "), key=cov.get)
    lo, hi = cov[order[0]], cov[order[-1]]
    ramp, used = [" "], set()
    for k in range(1, steps):
        target = lo + (hi - lo) * k / (steps - 1)
        best = min((c for c in order if c not in used),
                   key=lambda c: (abs(cov[c] - target),
                                  PREFER.index(c) if c in PREFER else len(PREFER)))
        ramp.append(best)
        used.add(best)
    return ramp


def tidy(d: str) -> str:
    """Drop the .0 that SVGPathPen prints on whole numbers."""
    return re.sub(r"(\d)\.0(?=[^0-9]|$)", r"\1", d)


def build(font_path: str, size: float, line: float) -> dict:
    font_file = TTFont(font_path)
    upem = font_file["head"].unitsPerEm
    cmap = font_file.getBestCmap()
    glyphs = font_file.getGlyphSet()
    pil = ImageFont.truetype(font_path, int(round(size)))
    # Advance from the font's own metrics at the exact size, not from a PIL
    # measurement at rounded integer size: the paths are drawn scaled by
    # size/upem, so this is the spacing the card actually gets.
    advance = font_file["hmtx"][cmap[ord("0")]][0] / upem * size

    cov = {c: coverage(c, pil, advance, line, size) for c in CANDIDATES}
    ramp = list(KEEP) if KEEP else pick_ramp(cov)

    out = []
    for ch in ramp:
        if ch == " ":
            out.append({"ch": ch, "cov": 0.0})
            continue
        pen = SVGPathPen(glyphs)
        glyphs[cmap[ord(ch)]].draw(pen)
        out.append({"ch": ch, "cov": round(cov[ch], 4), "d": tidy(pen.getCommands())})

    return {"upem": upem, "font": Path(font_path).name, "size": size,
            "advance": round(advance, 4), "line": line,
            "cap": round(0.729 * size, 4), "ramp": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", default=FONT)
    ap.add_argument("--size", type=float, default=SIZE)
    ap.add_argument("--line", type=float, default=LINE)
    a = ap.parse_args()
    data = build(a.font, a.size, a.line)
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print("ramp:", "".join(g["ch"] for g in data["ramp"]))
    print("coverage:", [g["cov"] for g in data["ramp"]])
    print(f"advance {data['advance']} line {data['line']} -> "
          f"{OUT.relative_to(ROOT)} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
