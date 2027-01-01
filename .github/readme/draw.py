#!/usr/bin/env python3
"""Draw the two figures of README.md, light and dark, for a wide and for a narrow column.

Run:    uv run --with brotli python .github/readme/draw.py Archivo-Variable.woff2
Needs:  uv sync --all-extras, and the font (SIL Open Font License, https://github.com/Omnibus-Type/Archivo)

The memory is what the allocator reports for each case, and the times are the ones recorded in
benchmarks/results/h100.json. A README cannot load a font, so the text is set as outlines.
"""

import json
import sys
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

from flash_reasoning import PhysicalKVAllocator

HERE = Path(__file__).resolve().parent
RUN = json.loads((HERE.parents[1] / "benchmarks/results/h100.json").read_text())
PROMPT, OWN, BRANCHES, BLOCK = 2048, 64, 256, 16
THEMES = {
    "light": dict(ink="#000000", mute="#59636e", out="#00854a", on="#ffffff"),
    "dark": dict(ink="#f0f6fc", mute="#9198a1", out="#2ea56a", on="#0d1117"),
}


def megabytes(shared):
    """what the allocator holds for all the branches, for one layer"""
    blocks = (PROMPT + BRANCHES * OWN if shared else BRANCHES * (PROMPT + OWN)) // BLOCK
    cache = PhysicalKVAllocator(blocks, BLOCK, num_kv_heads=8, head_dim=128, device="cpu")
    prompt = cache.alloc_branch(PROMPT).branch_id if shared else None
    for _ in range(BRANCHES):
        cache.alloc_branch(PROMPT + OWN, prompt, PROMPT)
    return cache.memory_stats()["used_bytes"] / 2**20


class Face:
    """One weight of the font. Each glyph is defined once in a file, then used."""

    def __init__(self, weight):
        font = instantiateVariableFont(TTFont(sys.argv[1]), dict(wght=weight, wdth=88))
        self.id, self.cmap, self.glyphs = f"g{weight}-", font.getBestCmap(), font.getGlyphSet()
        self.upm = font["head"].unitsPerEm

    def __call__(self, s, x, y, size, fill, anchor=0.0):
        """`s` at x, y: anchor 0 starts there, 1 ends there"""
        k, at, out = size / self.upm, 0, ""
        for ch in s:
            glyph, name = self.glyphs[self.cmap[ord(ch)]], f"{self.id}{ord(ch)}"
            if ch != " ":
                pen = SVGPathPen(self.glyphs, ntos=lambda v: str(round(v)))
                glyph.draw(pen)
                Face.defs[name] = f'<path id="{name}" d="{pen.getCommands()}"/>'
                out += f'<use href="#{name}" x="{at:.0f}"/>'
            at += glyph.width
        self.width = k * at
        x -= anchor * self.width
        return f'<g fill="{fill}" transform="matrix({k:.5f} 0 0 {-k:.5f} {x:.1f} {y:.1f})">{out}</g>'


def box(x, y, w, h, fill):
    return f'<path fill="{fill}" d="M{x:.1f} {y:.1f}h{w:.1f}v{h:.1f}h-{w:.1f}z"/>'


def memory(c, narrow):
    """the cache of 256 branches to scale: one row is one branch"""
    w, h, size = (400, 288, 18) if narrow else (846, 320, 18)
    top, row, prompt = size + 10, h / BRANCHES, w * PROMPT / (PROMPT + OWN)
    body = SANS(f"{BRANCHES} branches, one row each", 0, size - 3, size, c["mute"])
    body += box(0, top, prompt, h, c["out"]) + box(0, top, prompt, row, c["ink"])
    body += box(prompt, top, w - prompt, h, c["ink"])
    body += BOLD(f"{BRANCHES - 1} copies of the prompt, saved", 14, top + row + size + 12, size + 1, c["on"])
    y = top + h + size + 5
    body += SANS(f"{PROMPT:,} tokens of prompt", 0, y, size, c["mute"])
    body += SANS(f"{OWN} of its own", w, y, size, c["mute"], 1)
    left, room, high = (140, 172, 18) if narrow else (150, 606, 20)
    each, y = MB[False], y + 22
    for name, mb in (("A copy each", each), ("One shared copy", MB[True])):
        body += SANS(name, 0, y + high / 2 + 6, size, c["ink"]) + box(left, y, room * mb / each, high, c["ink"])
        body += BOLD(f"{mb:,.0f} MB", left + room * mb / each + 8, y + high / 2 + 6, size, c["ink"])
        y += high + 9
    return w, y - 8, body


TREES = {
    "1 x 2048 + 256 x 64": "256 branches: 2,048 shared tokens, 64 of their own",
    "1 x 8192 + 64 x 256": "64 branches: 8,192 shared tokens, 256 of their own",
}
NAMES = {
    "ours": "flash-reasoning", "fasttree": "FastTree",
    "cascade": "FlashInfer, cascade", "flashinfer_tc": "FlashInfer, paged",
}  # fmt: skip


def time(c, narrow):
    """microseconds of one attention step, for two trees"""
    size, w, left, room, high = (17, 400, 158, 186, 20) if narrow else (17, 846, 176, 610, 22)
    rows = {row["tree"]: row["ms"] for row in RUN["rows"]}
    most = max(rows[tree][name] for tree in TREES for name in NAMES)
    body, y = "", 0
    for tree, title in TREES.items():
        body += BOLD(title, 0, y + size - 3, 15 if narrow else size, c["ink"])
        y += size + 10
        for name, label in NAMES.items():
            ms, ours = rows[tree][name], name == "ours"
            body += (BOLD if ours else SANS)(label, 0, y + high / 2 + 6, size, c["ink"])
            body += box(left, y, room * ms / most, high, c["out" if ours else "ink"])
            body += SANS(f"{ms * 1000:.0f}", left + room * ms / most + 7, y + high / 2 + 6, size, c["ink"])
            y += high + 5
        y += 16
    return w, y - 18, body


if __name__ == "__main__":
    SANS, BOLD = Face(500), Face(600)
    MB = {shared: megabytes(shared) for shared in (False, True)}
    for figure in (memory, time):
        for theme, colours in THEMES.items():
            for size in ("wide", "narrow"):
                Face.defs = {}
                w, h, body = figure(colours, size == "narrow")
                # an app that ignores <picture> shows the light file, also on a dark page
                paper = box(0, 0, w, h, "#ffffff") if theme == "light" else ""
                head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h:.0f}" width="{w}" height="{h:.0f}">'
                svg = f"{head}<defs>{''.join(Face.defs.values())}</defs>{paper}{body}</svg>\n"
                (HERE / f"{figure.__name__}-{size}-{theme}.svg").write_text(svg)
