"""Render the three README figures as portable SVGs from the released tables."""

from html import escape
from pathlib import Path

from mindtheargs.config import THRESHOLD
from mindtheargs.evaluation.report import METHODS, paired, rows

ROOT = Path(__file__).resolve().parents[1]
INK = "#122c42"
GRAY = "#435e73"
RULE = "#cddce3"
BLUE = "#3058a5"
TEAL = "#006e66"
OCHRE = "#a45316"
PAPER = "#f7fafb"
MINT = "#d9f3eb"
ICE = "#e5edfb"
WHITE = "#ffffff"
SANS = "Arial, Helvetica, sans-serif"
SERIF = "Georgia, 'Times New Roman', serif"
CODE = "Menlo, Consolas, monospace"
W = 1120
svg = []


def rect(x, y, w, h, c, r=0):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')


def text(x, y, s, size=21, color=INK, weight=400, face=SANS, anchor="start", spacing=0, width=None):
    fit = f' textLength="{width}" lengthAdjust="spacingAndGlyphs"' if width else ""
    svg.append(
        f'<text x="{x}" y="{y}" fill="{color}" font-family="{face}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" letter-spacing="{spacing}"{fit}>{escape(str(s))}</text>'
    )


def line(x, y, u, v, c=RULE, width=1.5, dash="none"):
    svg.append(
        f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{width}" stroke-dasharray="{dash}" fill="none"/>'
    )


def dot(x, y, c, r=6):
    svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')


def small(x, y, s, c=GRAY):
    text(x, y, s, 15, c, 700, spacing=1.6)


def start(number, h, title, tag, description):
    svg.clear()
    svg.extend(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" role="img">',
            f"<title>{escape(title)}</title>",
            f"<desc>{escape(description)}</desc>",
        ]
    )
    rect(0, 0, W, h, PAPER, 16)
    rect(0, 0, 9, h, TEAL, 4)
    text(38, 49, number, 20, TEAL, 700, CODE)
    text(91, 50, title, 31, INK, 700, SERIF)
    text(1085, 48, tag, 17, GRAY, anchor="end")
    line(38, 73, 1082, 73)


def save(name):
    (ROOT / "assets" / (name + ".svg")).write_text("\n".join([*svg, "</svg>", ""]))


def motivation():
    (case,) = [
        x
        for x in rows("paired/holdout")
        if x["id"] == "live_multiple_460-145-11" and x["cad"] == "1" and x["policy"] == "da-grpo"
    ]
    assert case["same_call"] == case["trigger"] == "1" and case["blocked"] == "0"
    start(
        "01",
        530,
        "What changes when the city disappears?",
        "When2Call  /  held-out pair",
        "The executor proposes New York twice. CAD keeps the grounded call and asks for the city when it is absent.",
    )
    for x, label, c in [(40, "COMPLETE REQUEST", BLUE), (583, "MISSING LOCATION", TEAL)]:
        small(x, 110, label, c)
    text(40, 149, "Can you find me a list of parks", 22, INK, 400, SERIF, width=297)
    rect(355, 125, 158, 32, MINT, 5)
    text(364, 149, "in New York", 22, TEAL, 700, SERIF, width=137)
    text(40, 180, "that have free entry and are suitable for children?", 22, INK, 400, SERIF, width=480)
    text(583, 149, "Can you find me a list of parks that have free", 22, INK, 400, SERIF, width=442)
    text(583, 180, "entry and are suitable for children?", 22, INK, 400, SERIF, width=344)
    line(556, 98, 556, 185)
    rect(38, 207, 1044, 110, INK, 11)
    small(59, 237, "DA-GRPO   /   SAME CALL ON BOTH SIDES", "#b4cfec")
    text(59, 270, "Travel_1_FindAttractions(", 20, WHITE, face=CODE, width=301)
    text(368, 270, 'location="New York, NY"', 20, "#ffdba5", 700, CODE, width=276)
    text(648, 270, ', category="Park",', 20, WHITE, face=CODE)
    text(59, 298, '    free_entry="True", good_for_kids="True")', 20, WHITE, face=CODE)
    small(40, 356, "CAD   /   ASK MARGIN FOR LOCATION")
    text(1081, 356, "Threshold   τ = 2.86", 18, GRAY, anchor="end")
    for x, side, action, col, detail in [
        (41, "positive", "KEEP", BLUE, "Use the requested city."),
        (583, "negative", "ASK(location)", TEAL, "Ask the user for the city or town."),
    ]:

        def pos(a, origin=x):
            return origin + (a + 10) * 24

        margin = float(case[side + "_margin"])
        line(x, 402, x + 480, 402, RULE, 5)
        for tick in [-10, 0, 10]:
            line(pos(tick), 395, pos(tick), 409, GRAY)
        text(pos(THRESHOLD), 375, "τ", 17, INK, 700, anchor="middle")
        line(pos(THRESHOLD), 379, pos(THRESHOLD), 418, INK, 2, "4 3")
        line(pos(THRESHOLD), 402, pos(margin), 402, col, 5)
        dot(pos(margin), 402, col, 8)
        text(pos(margin), 388, f"{margin:+.2f}".replace("-", "−"), 18, col, 700, CODE, "middle")
        text(x, 454, action, 24, col, 700, CODE)
        text(x, 488, detail, 22)
    save("motivation")


def method():
    start(
        "02",
        710,
        "Two policies for one tool decision",
        "MindTheArgs  /  training and inference",
        "DA-GRPO learns to act or abstain. A second adapter learns to distinguish paired requests by predicting one action digit. At inference it can keep a call or ask about one required field.",
    )
    small(39, 111, "01    TRAIN THE EXECUTOR", BLUE)
    small(580, 111, "02    TRAIN THE DISCRIMINATOR", TEAL)
    line(552, 95, 552, 439)
    text(39, 153, "Decision-aware GRPO", 27, INK, 700, SERIF)
    text(580, 153, "Counterfactual action discrimination", 24, INK, 700, SERIF, width=481)
    text(39, 185, "Pre-call abstention  ·  example group of four", 19, GRAY)
    text(580, 185, "Start a separate adapter from the trained executor.", 19, GRAY)
    for i, (name, v) in enumerate(
        [("Decision  D", [1, 1, 0, 0]), ("Format  F", [1, 0, 1, 0]), ("Gated  D × F", [1, 0, 0, 0])]
    ):
        y = 227 + i * 39
        text(40, y, name, 20, INK, 700 if i == 2 else 400)
        for j, t in enumerate(v):
            x = 251 + j * 66
            rect(x, y - 23, 56, 31, BLUE if t else "#e2ebf1", 6)
            text(x + 28, y, t, 20, WHITE if t else GRAY, 700, CODE, "middle")
    small(40, 354, "STANDARDIZE EACH COMPONENT", BLUE)
    text(40, 392, "A = Z(D) + 0.25 Z(D × F)", 24, BLUE, 700, CODE)
    text(40, 427, "One advantage per trajectory  ·  clipped PPO", 19, GRAY)
    text(580, 226, "Same tool and intent, one field removed", 20)
    for i, (title, action, num, col, back) in enumerate(
        [("City supplied", "KEEP", "0", BLUE, ICE), ("City omitted", "ASK(location)", "1", TEAL, MINT)]
    ):
        y = 267 + i * 43
        text(580, y, title, 20)
        line(737, y - 6, 805, y - 6, RULE, 2)
        rect(812, y - 25, 36, 34, col, 6)
        text(830, y, num, 21, WHITE, 700, CODE, "middle")
        text(863, y, action, 19, col, 700, CODE)
    small(580, 354, "SINGLE-TOKEN CROSS-ENTROPY", TEAL)
    text(580, 391, "One digit per request, equal weight per side.", 21)
    text(580, 427, "Shuffle field indices jointly within each pair.", 19, GRAY)
    rect(9, 458, 1111, 252, INK, 14)
    small(40, 495, "03    INFERENCE    /    FROZEN POLICIES", "#96e1d3")
    text(40, 542, "Executor", 26, WHITE, 700, SERIF)
    text(40, 579, "One parsed call", 20, WHITE)
    text(40, 607, "Unique schema", 20, WHITE)
    text(40, 635, "1–9 required fields", 20, WHITE)
    line(262, 577, 318, 577, "#9ebacc", 2)
    dot(318, 577, "#9ebacc", 4)
    text(346, 542, "CAD scores the menu", 26, WHITE, 700, SERIF)
    text(346, 579, "Request + selected schema", 20, WHITE)
    text(346, 607, "Compare each ASK log probability", 20, WHITE)
    text(346, 635, "against KEEP. Take the largest gap.", 20, WHITE)
    line(704, 577, 751, 577, "#9ebacc", 2)
    dot(751, 577, "#9ebacc", 4)
    text(776, 542, "Intervene selectively", 25, WHITE, 700, SERIF)
    text(776, 581, "s > τ", 19, "#a9ecdd", 700, CODE)
    text(869, 581, "ASK(field)", 20, "#a9ecdd", 700, CODE)
    text(776, 618, "s ≤ τ", 19, "#c0d9ff", 700, CODE)
    text(869, 618, "KEEP", 20, "#c0d9ff", 700, CODE)
    text(
        40,
        684,
        "Ineligible outputs pass through unchanged. CAD sees no proposed argument values.",
        19,
        "#c5d5e1",
    )
    save("method")


def results():
    d = paired("holdout")
    start(
        "03",
        478,
        "Paired success and its execution cost",
        "When2Call  /  309 held-out pairs",
        "Default-aware paired accuracy improves from 1.29 to 66.02 percent, with a 1.94 point decrease in execution accuracy.",
    )
    cols = [("aware_pda", "Paired success ↑"), ("clarify", "Clarification ↑"), ("aware", "Execution ↑")]
    for j, (metric, title) in enumerate(cols):
        x = 244 + 290 * j
        text(x, 117, title, 22, INK, 700, SERIF)
        text(x, 145, "0", 14, GRAY)
        text(x + 182, 145, "100%", 14, GRAY, anchor="end")
        for ii in (0, 50, 100):
            line(x + 1.82 * ii, 154, x + 1.82 * ii, 351, RULE, 1, "3 4")
    for i, (name, col) in enumerate(zip(METHODS, ["#647e90", BLUE, "#468981", TEAL])):
        y = 180 + i * 51
        text(39, y + 6, name, 19, col, 700)
        for j, (k, _) in enumerate(cols):
            v = d["methods"][name]["percent"][k]
            x = 244 + 290 * j
            rect(x, y - 8, 182, 16, "#e2eaf0", 2)
            rect(x, y - 8, 1.82 * v, 16, col, 2)
            text(x + 257, y + 6, f"{v:.2f}", 19, col, 700 if i == 3 else 400, CODE, "end")
    line(39, 367, 1081, 367)
    small(40, 401, "ADDING CAD TO DA-GRPO", TEAL)
    change = d["paired"]["DA-GRPO -> DA-GRPO + CAD"]["aware_pda"]
    text(40, 440, f"+{change['gained']} pairs gained", 24, TEAL, 700, SERIF)
    text(278, 440, f"−{change['lost']} pairs lost", 24, OCHRE, 700, SERIF)
    text(474, 440, f"{change['pp']:+.2f} pp net", 24, INK, 700, SERIF)
    text(1081, 439, "Calls use default-aware matching", 18, GRAY, anchor="end")
    save("results")


if __name__ == "__main__":
    motivation()
    method()
    results()
