"""Vector lettering and drawing primitives shared by the paper figures.

Outline Comic Neue, Source Sans and STIX math symbols once per glyph. The figures render
without a system font, a web font request or a browser-specific text layout.
"""

import re
from html import escape
from math import atan2, degrees
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

ASSETS = Path(__file__).resolve().parents[1] / "assets"
FONT = TTFont(ASSETS / "fonts/ComicNeue-Bold.ttf")
MATH = TTFont(ASSETS / "fonts/FigureMath.ttf")
SANS = TTFont(ASSETS / "fonts/FigureSans.ttf")
PREFIX = {FONT: "g", MATH: "m", SANS: "s"}
ANCHOR = {"left": 0, "middle": 0.5, "right": 1}

INK, GRAY, RULE = "#243346", "#495d73", "#bac9d6"
BLUE, ICE = "#255a9b", "#e4f0fe"
TEAL, MINT = "#086c60", "#daf3e9"
AMBER, PEACH = "#a24c16", "#fff0d9"
PURPLE, LILAC = "#664794", "#f0e9fc"
WHITE = "#ffffff"


def advance(ch, font=FONT):
    return font["hmtx"][font.getBestCmap()[ord(ch)]][0]


def width(s, size, font=FONT):
    return sum(advance(c, font) for c in s) * size / font["head"].unitsPerEm


class Figure:
    def __init__(self, title, desc, height, w=1000):
        self.w, self.h = w, height
        self.title, self.desc = title, desc
        self.items, self.defs = [], {}
        self.rect(0, 0, w, height, WHITE)

    def save(self, name):
        markup = [
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" role="img">',
            f"<title>{escape(self.title)}</title>",
            f"<desc>{escape(self.desc)}</desc>",
            "<defs>",
            *self.defs.values(),
            "</defs>",
            *self.items,
            "</svg>",
            "",
        ]
        (ASSETS / f"{name}.svg").write_text("\n".join(markup), encoding="utf-8")

    def label(self, x, y, s, size=22, color=INK, align="middle", *, font=FONT):
        """Horizontally anchor the string at x, with baseline y in the figure."""
        s = str(s)
        x -= width(s, size, font) * ANCHOR[align]
        scale = size / font["head"].unitsPerEm
        self.items.append(
            f'<g aria-label="{escape(s)}" fill="{color}" '
            f'transform="translate({x:.2f} {y:.2f}) scale({scale:g} -{scale:g})">'
        )
        cursor = 0
        for ch in s:
            key = PREFIX[font] + str(ord(ch))
            if ch != " ":
                if key not in self.defs:
                    glyphs = font.getGlyphSet()
                    pen = SVGPathPen(glyphs)
                    glyphs[font.getBestCmap()[ord(ch)]].draw(pen)
                    self.defs[key] = f'<path id="{key}" d="{pen.getCommands()}"/>'
                self.items.append(f'<use x="{cursor}" xlink:href="#{key}"/>')
            cursor += advance(ch, font)
        self.items.append("</g>")

    def sans(self, x, y, text, size=22, color=INK, align="middle"):
        self.label(x, y, text, size, color, align, font=SANS)

    def math(self, x, y, expr, size=26, color=INK, align="middle"):
        """Set inline math with one level of subscripts and superscripts."""
        runs = []
        for part in re.findall(r"[_^](?:\{[^}]+\}|.)|[^_^]+", expr):
            script = part[0] in "_^"
            text = part[1:].strip("{}") if script else part
            dy = {"^": -0.4, "_": 0.21}.get(part[0], 0) * size
            pt = size * 0.7 if script else size
            runs.append((text, dy, pt, width(text, pt, MATH)))
        x -= sum(run[-1] for run in runs) * ANCHOR[align]
        for text, dy, pt, span in runs:
            self.label(x, y + dy, text, pt, color, "left", font=MATH)
            x += span

    def path(self, d, stroke=INK, sw=2, fill="none", dash="none"):
        self.items.append(
            f'<path d="{d}" stroke="{stroke}" stroke-width="{sw}" stroke-dasharray="{dash}" '
            f'fill="{fill}" stroke-linejoin="round" stroke-linecap="round"/>'
        )

    def rect(self, x, y, w, h, fill, r=0, stroke="none", sw=1.6):
        self.items.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )

    def dot(self, x, y, r, fill, stroke="none", sw=2):
        self.items.append(
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )

    def line(self, x, y, u, v, color=INK, sw=2, dash="none"):
        self.path(f"M{x} {y}L{u} {v}", color, sw, dash=dash)

    def begin(self, x, y, scale=1, angle=0):
        self.items.append(f'<g transform="translate({x} {y}) rotate({angle}) scale({scale})">')

    def end(self):
        self.items.append("</g>")

    def head(self, x, y, angle=0, color=INK):
        self.begin(x, y, 1, angle)
        self.path("M-10 -4 L0 0 L-10 4 L-8 0Z", color, 1.3, color)
        self.end()

    def arrow(self, x, y, u, v, color=INK, dash="none"):
        self.line(x, y, u, v, color, 2.2, dash)
        self.head(u, v, degrees(atan2(v - y, u - x)), color)
