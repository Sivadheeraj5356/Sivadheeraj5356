"""Bake the ASCII portrait's character set into assets/ascii_glyphs.json.

Same idea as build_glyph_paths.py: measure how much ink each character puts
on one cell at the real size, and store the outlines as vector paths so the
card draws identical glyphs on every viewer's machine.

The cell here is the reference card's: 5.3 x 10.5 px. Run by hand after
changing the font or the character set:

    python scripts/build_ascii_glyphs.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "ascii_glyphs.json"

FONT = "/usr/share/fonts/truetype/noto/NotoSansMono-SemiCondensedBlack.ttf"
ADVANCE = 5.3
LINE = 10.5
CHARS = " .:~;+=?][|oxX#%&@"
SS = 8   # supersample for the coverage measurement


def main() -> None:
    tt = TTFont(FONT)
    upem = tt["head"].unitsPerEm
    adv = tt["hmtx"][tt.getBestCmap()[ord("x")]][0] / upem
    size = ADVANCE / adv
    cap = tt["OS/2"].sCapHeight / upem * size
    font = ImageFont.truetype(FONT, size=round(size * SS))
    ramp = []
    for ch in CHARS:
        cov = 0.0
        if ch != " ":
            im = Image.new("L", (int(ADVANCE * SS), int(LINE * SS)), 0)
            ImageDraw.Draw(im).text((0, (LINE * SS + cap * SS) / 2), ch, font=font,
                                    fill=255, anchor="ls")
            cov = float((np.asarray(im).astype(np.float32) / 255.0).mean())
        d = ""
        if ch != " ":
            pen = SVGPathPen(tt.getGlyphSet())
            tt.getGlyphSet()[tt.getBestCmap()[ord(ch)]].draw(pen)
            d = pen.getCommands()
        ramp.append({"ch": ch, "cov": round(cov, 4), "d": d})
    ramp.sort(key=lambda g: g["cov"])
    OUT.write_text(json.dumps({"upem": upem, "font": Path(FONT).name,
                               "size": round(size, 4), "advance": ADVANCE,
                               "line": LINE, "cap": round(cap, 4),
                               "ramp": ramp}, indent=1) + "\n")
    print("size %.4f cap %.4f" % (size, cap))
    print("ramp:", "".join(g["ch"] for g in ramp))
    print([(g["ch"], g["cov"]) for g in ramp])


if __name__ == "__main__":
    main()
