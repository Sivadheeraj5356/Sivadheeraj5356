
import argparse
import json
import re
import os
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

from make_portrait import RAMP

ROOT = Path(__file__).resolve().parent.parent
USER = "Sivadheeraj5356"
JOINED = date(2023, 8, 4)

WIDTH = 62
PANEL_W = 432      # portrait panel width; 57 character cells at 7.55 plus air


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


THEMES = {
    # Catppuccin Mocha / Latte. key=mauve, value=blue, dim=overlay.
    "dark": dict(bg="#1e1e2e", text="#cdd6f4", key="#cba6f7", value="#89b4fa",
                 dim="#6c7086", ascii="#cdd6f4", invert=False,
                 palette=["#45475a", "#f38ba8", "#a6e3a1", "#f9e2af",
                          "#89b4fa", "#cba6f7", "#94e2d5", "#bac2de",
                          "#585b70", "#f5c2e7", "#94e2d5", "#fab387",
                          "#89dceb", "#f5e0dc", "#b4befe", "#cdd6f4"]),
    "light": dict(bg="#eff1f5", text="#4c4f69", key="#8839ef", value="#1e66f5",
                  dim="#9ca0b0", ascii="#11111b", invert=False, density=3,
                  palette=["#4c4f69", "#d20f39", "#40a02b", "#df8e1d",
                           "#1e66f5", "#8839ef", "#179299", "#dce0e8",
                           "#6c6f85", "#ea76cb", "#179299", "#fe640b",
                           "#04a5e5", "#dc8a78", "#7287fd", "#ffffff"]),
}

PAD = 24
HALFTONE_BLEED = 38   # extra portrait height that hangs past the card bottom
ASCII_FONT, ASCII_CHAR_W, ASCII_LINE = 6.8, 4.15, 8.15
INFO_FONT, INFO_CHAR_W, INFO_LINE = 12.0, 6.95, 19.5
GAP = 24
PAL_W, PAL_H, PAL_GAP, PAL_TOP = 24, 14, 0, 12  # neofetch colour blocks


def _get(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "profile-readme",
                                               "Accept": "application/vnd.github+json"})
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
    return {
        "repos": user["public_repos"],
        "contributed": own,
        "stars": stars,
        "commits": contribs,
        "followers": user["followers"],
    }


def uptime(today: date) -> str:
    months = (today.year - JOINED.year) * 12 + today.month - JOINED.month
    if today.day < JOINED.day:
        months -= 1
    anchor_month = JOINED.month - 1 + months
    anchor = date(JOINED.year + anchor_month // 12, anchor_month % 12 + 1, JOINED.day)
    days = (today - anchor).days
    years, months = divmod(months, 12)

    def unit(n, word):
        return f"{n} {word}{'' if n == 1 else 's'}"

    return f"{unit(years, 'year')}, {unit(months, 'month')}, {unit(days, 'day')}"

def kv(key: str, value: str, width: int) -> list[tuple[str, str]]:
    """'. Key: ...... value' padded to `width` characters."""
    head, tail = f"{key}:", f" {value}"
    dots = width - 2 - len(head) - len(tail) - 1
    if dots < 2:
        raise ValueError(f"line too long for {width} cols: {key}: {value}")
    return [("dim", ". "), ("key", key), ("text", ":"), ("dim", " " + "." * dots), ("value", tail)]


def rule(title: str, width: int) -> list[tuple[str, str]]:
    return [("text", title + " "), ("dim", "—" * (width - len(title) - 1))]


STAT_SPLIT = 36  


def stat_pair(left: tuple[str, str], right: tuple[str, str], width: int) -> list[tuple[str, str]]:
    """Two key/values on one line split by ' | ', like the sample's stats rows."""
    right_spans = kv(*right, width - STAT_SPLIT - 3 + 2)[1:] 
    return kv(*left, STAT_SPLIT) + [("text", " | ")] + right_spans


def info_lines(stats: dict, today: date) -> list[list[tuple[str, str]]]:
    lines = [rule("siva@sivadheeraj5356", WIDTH)]
    for row in PROFILE:
        if row is None:
            lines.append([("dim", ".")])
        elif row == "{stats_repos}":
            lines.append(stat_pair(("Repos", f"{stats['repos']} {{Own: {stats['contributed']}}}"),
                                   ("Contributions", f"{stats['commits']:,}"), WIDTH))
        elif row == "{stats_commits}":
            lines.append(stat_pair(("Followers", f"{stats['followers']:,}"),
                                   ("Stars", f"{stats['stars']:,}"), WIDTH))
        elif row[1] is None:
            lines.append(rule(row[0], WIDTH))
        else:
            key, value = row
            lines.append(kv(key, value.format(uptime=uptime(today)), WIDTH))
    return lines


def densify_ascii(line: str, steps: int) -> str:
    """Push every glyph `steps` further up the ramp (denser ink on a light ground)."""
    last = len(RAMP) - 1
    return "".join(RAMP[min(last, RAMP.index(ch) + steps)] if ch in RAMP[1:] else ch for ch in line)


def invert_ascii(line: str) -> str:
    last = len(RAMP) - 1
    return "".join(RAMP[last + 1 - RAMP.index(ch)] if ch in RAMP[1:] else ch for ch in line)


def render(theme: dict, portrait: list[str], info: list[list[tuple[str, str]]],
           half: list[tuple[float, float, float]] | None = None,
           chars: list[str] | None = None, stacked: bool = False) -> str:
    ascii_cols = max(len(l) for l in portrait)
    ascii_w = max(ascii_cols * ASCII_CHAR_W, PANEL_W)
    ascii_h = len(portrait) * ASCII_LINE
    info_w = WIDTH * INFO_CHAR_W
    info_h = len(info) * INFO_LINE
    palette_h = 0
    gh = 0.0
    art_w, art_h = ascii_w, ascii_h
    if chars is not None:
        import make_charface as _cf
        gw = len(chars[0]) * _cf.ADVANCE
        gh = len(chars) * _cf.LINE
        art_w, art_h = max(gw, PANEL_W), gh
    if stacked:
        content_w = max(art_w, info_w)
        content_h = gh + GAP + info_h
    else:
        content_w = art_w + GAP + info_w
        content_h = max(art_h, info_h + palette_h)
    width = round(PAD * 2 + content_w)
    height = round(PAD * 2 + content_h)

    colours = {k: theme[k] for k in ("text", "key", "value", "dim")}
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Consolas, \'Courier New\', monospace">',
        "<style>text { white-space: pre; }</style>",
        f'<rect width="{width}" height="{height}" rx="15" fill="{theme["bg"]}"/>',
    ]

    y0 = PAD + (content_h - ascii_h) / 2 + ASCII_LINE * 0.8
    if half is not None:
        from make_halftone import svg_group
        out.append(svg_group(half, theme["ascii"], PAD, PAD + (content_h - ascii_h) / 2))
    if chars is not None:
        import make_charface as cf
        gw = len(chars[0]) * cf.ADVANCE
        gh = len(chars) * cf.LINE
        out.append(cf.svg_defs())
        out.append(f'<g fill="{theme["ascii"]}">')
        # Centred in the portrait column, not in the whole content: side by side
        # the text block sits to its right, and centring on the card pushes the
        # grid into it.
        cx = PAD + ((content_w - gw) / 2 if stacked else (art_w - gw) / 2)
        cy = PAD if stacked else PAD + (content_h - gh) / 2
        out.append(cf.svg_group(chars, cx, cy))
        out.append("</g>")
    out.append(f'<g fill="{theme["ascii"]}" font-size="{ASCII_FONT}">')
    for i, line in enumerate(portrait if (half is None and chars is None) else []):
        line = line.ljust(ascii_cols)
        if theme.get("density"):
            line = densify_ascii(line, theme["density"])
        if theme["invert"]:
            line = invert_ascii(line)
        out.append(
            f'<text x="{PAD}" y="{y0 + i * ASCII_LINE:.1f}" textLength="{ascii_w:.1f}" '
            f'lengthAdjust="spacing">{escape(line)}</text>'
        )
    out.append("</g>")

    x = PAD + (content_w - info_w) / 2 if stacked else PAD + ascii_w + GAP
    if stacked:
        y1 = PAD + gh + GAP + INFO_LINE * 0.8
    else:
        y1 = PAD + (content_h - (info_h + palette_h)) / 2 + INFO_LINE * 0.8
    out.append(f'<g font-size="{INFO_FONT}">')
    for i, spans in enumerate(info):
        n = sum(len(t) for _, t in spans)
        tspans = "".join(f'<tspan fill="{colours[s]}">{escape(t)}</tspan>' for s, t in spans)
        out.append(
            f'<text x="{x:.1f}" y="{y1 + i * INFO_LINE:.1f}" textLength="{n * INFO_CHAR_W:.1f}" '
            f'lengthAdjust="spacing">{tspans}</text>'
        )
    out.append("</g>")
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use placeholder stats")
    ap.add_argument("--portrait", choices=("ascii", "halftone", "chars"), default="ascii")
    ap.add_argument("--suffix", default="", help="appended to the output file name")
    ap.add_argument("--stacked", action="store_true", help="portrait on top, text under it")
    args = ap.parse_args()

    if args.offline:
        stats = dict(repos=229, contributed=165, stars=4, commits=3509, followers=4)
    else:
        stats = fetch_stats_public()
    print("stats:", stats)

    portrait = (ROOT / "assets" / "portrait.txt").read_text(encoding="utf-8").splitlines()
    info = info_lines(stats, date.today())
    halves: dict[str, list] = {}
    if args.portrait == "halftone":
        from make_halftone import dots
        box_w = max(len(l) for l in portrait) * ASCII_CHAR_W
        # The chin and collar run off the bottom edge of the card on purpose:
        # bleeding them past the frame reads as a portrait cropped at the chest,
        # where an isolated cluster inside the frame reads as a smudge.
        box_h = len(portrait) * ASCII_LINE + HALFTONE_BLEED
        halves = {"dark": dots(box_w, box_h, "ink", curve=1.1, rmax=0.50),
                  "light": dots(box_w, box_h, "ink", curve=0.70)}
        print("halftone dots:", {k: len(v) for k, v in halves.items()})
    grids: dict[str, list[str]] = {}
    if args.portrait == "chars":
        import make_charface as cf
        box_w = max(len(l) for l in portrait) * ASCII_CHAR_W
        grids, (cols, rows) = cf.for_card(PANEL_W, 900)
        print(f"chars: {cols}x{rows}")
    for name, theme in THEMES.items():
        path = ROOT / f"{name}_mode{args.suffix}.svg"
        path.write_text(render(theme, portrait, info, halves.get(name), grids.get(name), args.stacked),
                        encoding="utf-8")
        print("wrote", path.name)


if __name__ == "__main__":
    main()
