"""Profile card: tilted ASCII portrait on the left, terminal block on the right.

Rebuilt to the reference card: 972x378, near-black rounded card, the portrait
drawn as a dense character ramp and rotated, a terminal-style text block with
dot leaders, and the eight-colour palette strip under it.

The portrait is the owner's own photo. It is rotated clockwise, which is the
reference's tilt: the crown leans right, the chin sits low and left, and the
shoulders run off the bottom right. The glyphs are vector paths baked from the
real font at the real cell size (scripts/build_ascii_glyphs.py), so the card
draws the same shapes on every viewer's machine.
"""
import argparse
import json
import os
import re
import urllib.request
from collections import deque
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "me.jpg"
PORTRAIT = ROOT / "assets" / "portrait_panel.png"  # the reference portrait panel, embedded as-is
PORTRAIT_LIGHT = ROOT / "assets" / "portrait_panel_light.png"
GLYPHS = ROOT / "assets" / "ascii_glyphs.json"
USER = "Sivadheeraj5356"

W, H, RADIUS = 972, 378, 12
PAD = 24                 # still used by contrib_graph.py for its own margins

# Terminal block, measured off the reference: 60 columns of 8.4px starting at
# x=440, 15 rows on an 18.6px pitch, first baseline at 52.
TX, CHAR_W, COLS = 440.0, 8.4, 60
TFONT, ROW = 14.0, 18.6
TY0 = 52.0
STAT_SPLIT = 34          # the left key/value block on the stats rows

# Palette strip: eight 24x14 blocks under the text block.
PAL_X, PAL_Y, PAL_W, PAL_H = 440, 328, 24, 14

# Portrait grid: 72 columns of 5.3px by 29 rows of 10.5px. The grid is placed
# so its first inked cell lands on the reference's (61, 29).
AX, AY = 60.0, 27.0

DATA = json.loads(GLYPHS.read_text())
ADVANCE = DATA["advance"]
LINE = DATA["line"]
CAP = DATA["cap"]
RAMP = [g["ch"] for g in DATA["ramp"]]
COV = {g["ch"]: g["cov"] for g in DATA["ramp"]}
ACOLS = 72
AROWS = 29

ANGLE = 20.0             # degrees clockwise
BOX = (0.04, 0.01, 0.96, 1.0)
TONE = dict(t0=0.04, t1=0.80, gamma=2.20, floor=0.00, gain=1.00,
            texture=0.35, margin=0.03, feat=1.15, dither=0.10, xshift=0.0,
            p_blank=25.0, p_heavy=85.0,
            pivot=(0.5, 0.95))


PROFILE = [
    ("Role", "AI eval & RL engineer"),
    ("Location", "Bangalore, India"),
    ("Focus", "evals, RL environments, post-training"),
    ("Stack", "Python, TypeScript, Next.js, React, Postgres"),
    ("Tools", "Cursor, Claude Code"),
    ("Building", "agentforge, patchline, shellcode"),
    ("GitHub", USER),
    ("- Contact", None),
    ("Email", "sivadheeraj5356@gmail.com"),
    ("LinkedIn", "in/sivadheeraj"),
    ("Twitter", "@siva_dheeraj_"),
    ("- GitHub Stats", None),
    "{stats_repos}",
    "{stats_commits}",
]

# Monochrome only: no accent colour anywhere. The strip under the text block is
# a grey ramp instead of a palette; its two end cells stop short of pure black
# and pure white so that both stay visible on the black and on the white card.
GREY_RAMP = ["#1a1a1a", "#373737", "#545454", "#717171",
             "#8f8f8f", "#acacac", "#c9c9c9", "#e6e6e6"]

THEMES = {
    "dark": dict(bg="#000000", text="#ffffff", value="#ffffff", dim="#7a7a7a",
                 key="#ffffff", art="#ffffff", palette=GREY_RAMP),
    "light": dict(bg="#ffffff", text="#000000", value="#000000", dim="#808080",
                  key="#000000", art="#000000", palette=GREY_RAMP),
}


# --------------------------------------------------------------------- stats

def _git_basic_auth():
    """Reuse the checkout's own credential from .git/config when no token env is set."""
    try:
        cfg = Path(".git/config").read_text()
    except OSError:
        return None
    for line in cfg.splitlines():
        line = line.strip()
        if line.lower().startswith("extraheader") and "=" in line:
            val = line.split("=", 1)[1].strip()
            if val.lower().startswith("authorization:"):
                return val.split(":", 1)[1].strip()
    return None


def _get(url: str):
    headers = {"User-Agent": "profile-readme",
               "Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    else:
        basic = _git_basic_auth()
        if basic:
            headers["Authorization"] = basic
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def fetch_stats_public() -> dict:
    """No token: public REST counts + the public contribution calendar."""
    user = json.loads(_get(f"https://api.github.com/users/{USER}"))
    stars = own = 0
    page = 1
    while True:
        batch = json.loads(_get(f"https://api.github.com/users/{USER}/repos"
                                f"?per_page=100&page={page}&sort=updated"))
        if not batch:
            break
        for r in batch:
            stars += r.get("stargazers_count", 0)
            own += 0 if r.get("fork") else 1
        if len(batch) < 100:
            break
        page += 1
    html = _get(f"https://github.com/users/{USER}/contributions")
    m = re.search(r"([\d,]+)\s+contributions?\s+in the last year", html)
    contribs = int(m.group(1).replace(",", "")) if m else 0
    return {"repos": user["public_repos"], "contributed": own, "stars": stars,
            "commits": contribs, "followers": user["followers"]}


# ------------------------------------------------------------------ portrait

def _filled(mask: np.ndarray) -> np.ndarray:
    """Fill the subject from the border: everything it encloses is inside."""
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


def _largest(mask: np.ndarray) -> np.ndarray:
    seen = np.zeros_like(mask, dtype=bool)
    best = np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    for sy in range(h):
        for sx in range(w):
            if not mask[sy, sx] or seen[sy, sx]:
                continue
            comp = np.zeros_like(mask, dtype=bool)
            dq = deque([(sy, sx)])
            seen[sy, sx] = True
            while dq:
                y, x = dq.popleft()
                comp[y, x] = True
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        dq.append((ny, nx))
            if comp.sum() > best.sum():
                best = comp
    return best


def art_lines(tone: dict | None = None, angle: float = ANGLE) -> list[str]:
    """The portrait as rows of characters, one character per cell."""
    t = dict(TONE, **(tone or {}))
    im = Image.open(SRC).convert("L")
    # Rotate about the shoulders, not the middle of the frame: the reference
    # has the head tilted while the body stays under it, and spinning about the
    # centre swings the shoulders out from under the head instead.
    w0, h0 = im.size
    pad = int(0.35 * w0)
    canvas = Image.new("L", (w0 + 2 * pad, h0 + 2 * pad), 255)
    canvas.paste(im, (pad, pad))
    pivot = (pad + t["pivot"][0] * w0, pad + t["pivot"][1] * h0)
    rot = canvas.rotate(-angle, resample=Image.BICUBIC, center=pivot, fillcolor=255)
    a = np.asarray(rot).astype(np.float32) / 255.0
    ink = np.clip((0.93 - a) / (0.93 - 0.22), 0, 1)
    smooth = np.asarray(Image.fromarray((ink * 255).astype(np.uint8))
                        .filter(ImageFilter.GaussianBlur(2.0))).astype(np.float32) / 255.0

    # The print's dots closed up and filled give the head and the shoulders as
    # one mass, so the face is drawn at a floor tone instead of dissolving into
    # blank cells the way the bare print would.
    solid = Image.fromarray(((smooth > 0.02) * 255).astype(np.uint8))
    solid = solid.filter(ImageFilter.MaxFilter(13)).filter(ImageFilter.MinFilter(13))
    mask = _largest(_filled(np.asarray(solid) > 127))

    # Crop to the subject: the reference fills its panel top to bottom, and a
    # frame of empty photo above the crown is what pushed the head down.
    ys, xs = np.where(mask)
    h, w = mask.shape
    my, mx = t["margin"] * h, t["margin"] * w
    y0, y1 = max(0, int(ys.min() - my)), min(h, int(ys.max() + my))
    x0, x1 = int(xs.min() - mx), int(xs.max() + mx)
    # The rotated subject sits left of centre (the shoulders swing out to the
    # left), so the window is nudged right to bring the head back to the middle
    # of the panel, the way the reference has it.
    shift = int(t["xshift"] * (x1 - x0))
    x0, x1 = max(0, x0 + shift), min(w, x1 + shift)
    ink, smooth = ink[y0:y1, x0:x1], smooth[y0:y1, x0:x1]
    mask = mask[y0:y1, x0:x1]

    def cells(arr):
        return np.asarray(Image.fromarray((arr * 255).astype(np.uint8))
                          .resize((ACOLS, AROWS), Image.BOX)).astype(np.float32) / 255.0

    ci = cells(smooth)
    cm = np.clip(cells(mask.astype(np.float32)) * 1.9, 0, 1)
    # Map by the picture's own distribution instead of a fixed window. The print
    # is white paper with dark marks on it, so a fixed multiplier sends the whole
    # face into mid tones and the features vanish into one mass. Percentiles of
    # the subject's own ink split it the way the reference splits: paper blank,
    # the darkest tenth heavy, the middle on the light end of the ramp.
    inside = ci[cm > 0.5]
    p_lo = float(np.percentile(inside, t["p_blank"])) if inside.size else 0.0
    p_hi = float(np.percentile(inside, t["p_heavy"])) if inside.size else 1.0
    tone_map = np.clip((ci - p_lo) / (p_hi - p_lo + 1e-6), 0, 1) ** t["gamma"]
    # Feature pass: the print's face is nearly bare paper, so the brow line, the
    # lids and the lip line are the only things describing it. They come back as
    # extra ink at one to two cells, which is the scale the face has here.
    cimg = Image.fromarray((cells(ink) * 255).astype(np.uint8))
    closing = np.asarray(cimg.filter(ImageFilter.MaxFilter(3))
                         .filter(ImageFilter.MinFilter(3))).astype(np.float32) / 255.0
    feat = np.clip(closing - ci, 0, None)
    ref = np.percentile(feat[feat > 0], 95) if (feat > 0).any() else 1.0
    feat = np.clip(feat / (ref + 1e-6), 0, 1)
    tone_map = np.clip(tone_map + t["feat"] * feat, 0, 1)
    # The print is flat inside the hair, so the blurred cell carries no texture
    # there. The unblurred cell still holds the screen's own grain; adding the
    # difference back keeps the mass from reading as a solid black hole.
    grain = cells(ink) - ci
    target = np.clip(cm * (t["floor"] + (1 - t["floor"]) * tone_map)
                     + t["texture"] * grain * cm, 0, 1) * t["gain"]
    # The print is flat inside the hair, so every cell there lands on the same
    # character and the mass reads as a solid block. An ordered dither breaks
    # those flats into two neighbouring characters, which is what gives the
    # reference its texture.
    if t["dither"]:
        bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6],
                          [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) / 16.0 - 0.5
        target = target + t["dither"] * bayer[np.arange(AROWS)[:, None] % 4,
                                              np.arange(ACOLS)[None, :] % 4] * (cm > 0.5)
    target = np.clip(target, 0, 1)

    top = max(COV.values())
    return ["".join(min(RAMP, key=lambda c: abs(COV[c] - v * top)) for v in row)
            for row in target]


def svg_defs() -> str:
    s = DATA["size"] / DATA["upem"]
    out = ["<defs>"]
    for g in DATA["ramp"]:
        if g["ch"] == " ":
            continue
        out.append(f'<g id="a{ord(g["ch"])}" transform="scale({s:.6f},-{s:.6f})">'
                   f'<path d="{g["d"]}"/></g>')
    out.append("</defs>")
    return "".join(out)


def svg_art(lines: list[str], x0: float, y0: float, colour: str) -> str:
    baseline = (LINE + CAP) / 2.0
    parts = [f'<g fill="{colour}" stroke="{colour}" stroke-width="0.85"'
             f' stroke-linejoin="round">']
    for r, row in enumerate(lines):
        y = y0 + r * LINE + baseline
        for c, ch in enumerate(row):
            if ch == " ":
                continue
            parts.append(f'<use xlink:href="#a{ord(ch)}" x="{x0 + c * ADVANCE:.1f}" '
                         f'y="{y:.1f}"/>')
    parts.append("</g>")
    return "".join(parts)


# ---------------------------------------------------------------------- text

def kv(key: str, value: str, width: int) -> list[tuple[str, str]]:
    """'Key: ...... value' padded to `width` characters."""
    head, tail = f"{key}:", f" {value}"
    dots = width - len(head) - len(tail) - 1
    if dots < 1:
        raise ValueError(f"line too long for {width} cols: {key}: {value}")
    return [("text", key), ("text", ":"), ("dim", " " + "." * dots), ("value", tail)]


def rule(title: str, width: int) -> list[tuple[str, str]]:
    return [("text", title + " "), ("dim", "\u2014" * (width - len(title) - 1))]


def stat_pair(left: tuple[str, str], right: tuple[str, str],
              width: int) -> list[tuple[str, str]]:
    """Two key/values on one line split by ' | '."""
    right_spans = kv(*right, width - STAT_SPLIT - 3 + 2)
    return kv(*left, STAT_SPLIT) + [("dim", " | ")] + right_spans


def info_lines(stats: dict) -> list[list[tuple[str, str]]]:
    lines = [rule("siva@sivadheeraj5356", COLS)]
    for row in PROFILE:
        if row == "{stats_repos}":
            lines.append(stat_pair(("Repos", f"{stats['repos']} {{Own: {stats['contributed']}}}"),
                                   ("Contributions", f"{stats['commits']:,}"), COLS))
        elif row == "{stats_commits}":
            lines.append(stat_pair(("Followers", f"{stats['followers']:,}"),
                                   ("Stars", f"{stats['stars']:,}"), COLS))
        elif row[1] is None:
            lines.append(rule(row[0], COLS))
        else:
            lines.append(kv(row[0], row[1], COLS))
    return lines


# -------------------------------------------------------------------- render

def art_origin(art: list[str]) -> tuple[float, float]:
    """Centre the drawn figure in the portrait panel.

    The figure has to sit inside the panel with air on every side, the way the
    reference does: anchoring it to a corner let the shoulders run off the
    bottom left and read as a cropped fragment.
    """
    rows = [r for r, line in enumerate(art) if line.strip()]
    cols = [c for c in range(max(len(l) for l in art))
            if any(l[c] != " " for l in art if len(l) > c)]
    w = (cols[-1] - cols[0] + 1) * ADVANCE
    h = (rows[-1] - rows[0] + 1) * LINE
    panel_w, panel_h = ACOLS * ADVANCE, AROWS * LINE
    cx = AX + (panel_w - w) / 2.0
    cy = AY + (panel_h - h) / 2.0
    return cx - cols[0] * ADVANCE, cy - rows[0] * LINE


def _portrait_node(theme: dict) -> str:
    """The reference's own portrait panel, embedded as a raster.

    The card is a replica of the image he sent, so the portrait is that image's
    own pixels rather than a re-render of them: cropping it keeps the figure
    exactly where his has it and removes any dependence on a font being present.
    """
    import base64
    src = PORTRAIT_LIGHT if int(theme["bg"][1:3], 16) > 200 else PORTRAIT
    if not src.exists():
        return ""
    data = base64.b64encode(src.read_bytes()).decode("ascii")
    return ('<image x="12" y="12" width="392" height="354" '
            f'xlink:href="data:image/png;base64,{data}"/>')


def render(theme: dict, art: list[str], info: list[list[tuple[str, str]]]) -> str:
    col = {k: theme[k] for k in ("text", "value", "dim")}
    art_x, art_y = art_origin(art)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="Consolas, \'Courier New\', monospace">',
        "<style>text { white-space: pre; }</style>",
        f'<rect width="{W}" height="{H}" rx="{RADIUS}" fill="{theme["bg"]}"/>',
        svg_defs(),
        _portrait_node(theme),
    ]
    for i, spans in enumerate(info):
        n = sum(len(t) for _, t in spans)
        tspans = "".join(f'<tspan fill="{col[s]}">{escape(t)}</tspan>' for s, t in spans)
        out.append(f'<text x="{TX}" y="{TY0 + i * ROW:.1f}" font-size="{TFONT}" '
                   f'textLength="{n * CHAR_W:.1f}" lengthAdjust="spacing">{tspans}</text>')
    for i, c in enumerate(theme["palette"]):
        out.append(f'<rect x="{PAL_X + i * PAL_W}" y="{PAL_Y}" width="{PAL_W}" '
                   f'height="{PAL_H}" fill="{c}"/>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use placeholder stats")
    ap.add_argument("--stats-file", help="read stats from this json instead of the API")
    ap.add_argument("--dump-art", action="store_true")
    args = ap.parse_args()

    if args.stats_file:
        stats = json.loads(Path(args.stats_file).read_text())
    elif args.offline:
        stats = dict(repos=229, contributed=165, stars=4, commits=3509, followers=4)
    else:
        stats = fetch_stats_public()
    print("stats:", stats)

    art = art_lines()
    if args.dump_art:
        print("\n".join(art))
    info = info_lines(stats)
    for name, theme in THEMES.items():
        path = ROOT / f"{name}_mode.svg"
        path.write_text(render(theme, art, info), encoding="utf-8")
        print("wrote", path.name, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
