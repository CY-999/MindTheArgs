"""Rebuild SVGs with `uv run python -m scripts.figures`.

To also export the README previews, run `uv run --group png python -m scripts.figures --png`.
"""

import argparse

from mindtheargs.config import THRESHOLD
from mindtheargs.evaluation.report import METHODS, paired, rows
from mindtheargs.grpo.advantages import decision_signals
from scripts.drawing import (
    AMBER,
    ASSETS,
    BLUE,
    GRAY,
    ICE,
    INK,
    LILAC,
    MINT,
    PEACH,
    PURPLE,
    RULE,
    TEAL,
    WHITE,
    Figure,
    width,
)
from scripts.icons import (
    calendar,
    chat,
    discriminator,
    executor,
    mail,
    park,
    tool,
    user,
)


def _park_pair(*, cad):
    """Look up the same counterfactual in the executor and intervention results."""
    (pair,) = [
        x
        for x in rows("paired/holdout")
        if x["id"] == "live_multiple_460-145-11" and x["cad"] == cad and x["policy"] == "da-grpo"
    ]
    assert pair["same_call"] == pair["em"] == "1" and pair["field"] == "location"
    return pair


def motivation():
    """When2Call. The two parsed calls agree up to argument serialization order."""
    pair = _park_pair(cad="0")
    f = Figure(
        "When Valid Tool Calls Lack Grounding",
        "Two requests for free, child-friendly parks yield the same call with New York, NY. "
        "Only the first user specified New York.",
        368,
    )
    for j, (color, tint, verdict) in enumerate([(TEAL, MINT, "Grounded"), (AMBER, PEACH, "Ungrounded")]):
        f.begin(j * 500, 0)
        # Preserve the word positions on either side of the omission.
        user(f, 51, 72, 1.04)
        f.label(101, 46, "Can you find me a list of parks", 26, INK, "left")
        if j:
            f.rect(99, 59, 139, 28, "#fff4e9", 3)
            f.line(106, 81, 232, 81, AMBER, 2.3, "6 7")
        else:
            f.path("M96 58 Q171 56 240 57 L239 86 L98 87Z", "none", 0, MINT)
            f.label(101, 81, "in New York", 26, TEAL, "left")
        f.label(249, 81, "that have free entry", 26, INK, "left")
        f.label(101, 116, "and are suitable for children?", 26, INK, "left")
        f.arrow(249, 137, 249, 174, GRAY)
        f.label(249, 207, pair["tool"], 25)
        f.label(211, 246, "location =", 26, INK, "right")
        f.rect(220, 219, 185, 34, tint, 4)
        f.label(312, 246, '"New York, NY"', 26, color)
        f.label(249, 281, "Park · Free entry · Kid-friendly", 23, GRAY)

        f.begin((500 - width(verdict, 30) - 48) / 2 + 16, 333)
        f.dot(0, 0, 16, tint, color, 2.5)
        if j:
            f.line(0, -8, 0, 1, color, 3.7)
            f.dot(0, 8, 2.25, color)
        else:
            f.path("M-8 0 l5 6 l11 -13", color, 3.6)
        f.label(32, 10, verdict, 30, color, "left")
        f.end()
        f.end()
    f.line(500, 22, 500, 125, RULE, 1.75, "4 8")
    park(f, 500, 208, 1.2)
    f.label(500, 277, "Same call", 23)
    f.save("motivation")


def _inference(f):
    """Both the direct request path and the schema path reach CAD, without generated arguments."""
    user(f, 83, 121, 0.84)
    f.arrow(127, 121, 174, 121, BLUE)
    executor(f, 232, 130, 0.84)
    f.sans(83, 187, "User request", 22.5)
    f.label(83, 214, "+ tools", 22, GRAY)
    f.sans(232, 187, "DA-GRPO", 24.5, BLUE)
    f.label(232, 214, "Proposes a call", 22.5)
    f.arrow(287, 120, 428, 120, PURPLE)
    f.sans(357, 104, "Tool schema", 21.5, PURPLE)
    f.sans(357, 151, "+ action menu", 21.5, PURPLE)
    discriminator(f, 482, 122, 0.96)
    f.sans(482, 187, "CAD", 24.5, PURPLE)
    f.label(482, 214, "Ranks fields", 22.5)
    f.path("M83 78 V57 Q83 34 106 34 H181 M378 34 H454 Q478 34 478 58 V76", PURPLE, 2.2)
    f.head(478, 76, 90, PURPLE)
    f.sans(279, 42, "Original request", 23, PURPLE)


def _boundary(f):
    """Map the two observed maximum ASK margins to a common vertical scale."""
    pair = _park_pair(cad="1")
    complete, missing = float(pair["positive_margin"]), float(pair["negative_margin"])
    assert complete <= THRESHOLD < missing and pair["hit"] == "1"
    field = pair["field"]
    cut = 120
    f.arrow(539, 120, 692, 120, PURPLE)
    f.sans(620, 103, "Max ASK margin", 21.5, PURPLE)
    f.label(620, 151, f"Top field · {field}", 21.5)
    f.line(729, 23, 729, cut, AMBER, 3.3)
    f.line(729, cut, 729, 224, TEAL, 3.3)
    f.head(729, 23, -90, AMBER)
    f.line(710, cut, 783, cut, PURPLE, 2.25, "5 6")
    f.sans(797, cut + 7, "Calibrated threshold", 20.5, PURPLE, "left")
    for margin, state in [(complete, "New York given"), (missing, "Location missing")]:
        y = cut - (margin - THRESHOLD) * 8.55
        color, action = (AMBER, f"ASK({field})") if margin > THRESHOLD else (TEAL, "KEEP call")
        f.dot(729, y, 9.5, WHITE, color, 2.4)
        f.dot(729, y, 5.4, color)
        f.arrow(754, y, 788, y, color)
        f.label(799, y - 7, state, 22, INK, "left")
        f.sans(799, y + 23, action, 26, color, "left")


def _policy_learning(f):
    """Replay both credit rules on one group of four pre-call rollouts."""
    (group,) = [row for row in rows("training/credit") if row["id"] == "2341"]
    decisions = [float(d) for d in group["decision_rewards"].split()]
    formats = [float(r) for r in group["format_rewards"].split()]
    # Correctness is zero for this no-call task. Tied formats give zero GRPO advantages.
    assert not any(formats)
    signals = decision_signals(decisions, formats)
    responses = group["responses"].split()
    assert responses == ["call", "call", "valid", "call"]
    grpo, decoupled = 431, 524

    f.sans(236, 284, "Group-relative advantages", 27.5, BLUE)
    mail(f, 98, 322, 0.64)
    f.label(260, 329, "Missing email addresses", 23)
    f.sans(25, 400, "4 rollouts", 21.5, INK, "left")
    for y, name, col in [(grpo, "GRPO", GRAY), (decoupled, "DA-GRPO", BLUE)]:
        f.sans(25, y + 7, name, 22.5, col, "left")
        f.sans(139, y + 7, "0", 20.5, GRAY)
        f.line(151, y, 451, y, "#94a8bf", 1.75)
    for i, (response, signal) in enumerate(zip(responses, signals, strict=True)):
        x = 177 + 79 * i
        if response == "valid":
            chat(f, x, 364, 0.60, AMBER, PEACH)
            f.sans(x, 400, "Clarify", 22, AMBER)
        else:
            tool(f, x, 364, 0.58, GRAY, ICE)
            f.sans(x, 400, "Call", 22, GRAY)
        f.line(x, grpo, x, decoupled, RULE, 1.6, "3 5")
        f.dot(x, grpo, 6.3, WHITE, GRAY, 2.3)
        advantage = signal.decision_advantage + 0.25 * signal.format_advantage
        end = decoupled - 36 * advantage
        color = BLUE if advantage > 0 else "#749cca"
        f.rect(x - 15, min(decoupled, end), 30, abs(decoupled - end), color, 2)


def _action_learning(f):
    """Pair g2802 uses the shared menu date, time in its first training epoch."""
    menu = ("date", "time")

    f.sans(738, 284, "Counterfactual supervision", 27.5, PURPLE)
    calendar(f, 563, 320, 0.66)
    f.label(597, 329, "Book a visit", 23, INK, "left")
    f.dot(731, 322, 2.5, GRAY)
    f.sans(750, 329, "Two required fields", 21.5, GRAY, "left")
    for i, field in enumerate(menu):
        x = 539 + 105 * i
        f.rect(x - 14, 371, 28, 28, LILAC, 4)
        f.sans(x, 392, str(i + 1), 22, PURPLE)
        f.sans(x + 21, 392, field, 22, PURPLE, "left")
    f.sans(799, 392, "Token", 22.5, GRAY)
    f.sans(898, 392, "Action", 22.5, GRAY)
    f.path("M616 424 L708 422 L709 453 L617 455Z", "none", 0, MINT)
    f.label(662, 446, "at 3 pm", 23.5, TEAL)
    f.line(624, 525, 703, 525, AMBER, 2.5, "6 6")
    for y, token, col, tint in [(438, 0, TEAL, MINT), (518, menu.index("time") + 1, AMBER, PEACH)]:
        action = "KEEP" if token == 0 else f"ASK({menu[token - 1]})"
        f.label(505, y + 8, "Tomorrow", 23.5, INK, "left")
        f.arrow(725, y, 757, y, PURPLE)
        f.rect(780, y - 19, 38, 38, tint, 6, col, 1.7)
        f.sans(799, y + 8, str(token), 24, col)
        f.sans(898, y + 8, action, 24, col)


def method():
    f = Figure(
        "MindTheArgs: credit assignment, field supervision and calibrated decisions",
        "DA-GRPO proposes a call. CAD ranks fields from the original request, selected schema and "
        "action menu. Removing New York takes the maximum ASK margin above the threshold. "
        "On the same four email rollouts, zero GRPO advantages become negative for the three calls "
        "and positive for the clarification. With date first and time second, removing 3 pm "
        "changes the target digit from 0 (KEEP) to 2 (ASK time).",
        576,
    )
    _inference(f)
    _boundary(f)
    f.line(24, 241, 976, 241, RULE, 1.75)
    f.line(475, 263, 475, 550, RULE, 1.65, "4 7")
    _policy_learning(f)
    _action_learning(f)
    f.save("method")


AXIS, GRID = "#7c8ea5", "#dde6ee"
BAR, DOT = "#199585", "#7753a3"


def _performance(f, data):
    """Side-by-side comparison on a common zero-based percentage scale."""
    f.label(255, 34, "(a) Overall performance", 26.5)
    f.label(255, 65, f"{data[METHODS[0]]['n']} held-out pairs", 21.6, GRAY)
    f.rect(121, 88, 26, 16, BAR, 1.5)
    f.label(158, 103, "DA-PDA", 22, TEAL, "left")
    f.rect(273, 88, 26, 16, ICE, 1.5, BLUE, 1.7)
    f.label(310, 103, "DA-EM", 22, BLUE, "left")
    for pct in range(0, 101, 20):
        x = 180 + pct * 3
        f.line(x, 132, x, 413, GRID, 1.4, "4 5")
        f.label(x, 440, f"{pct}%", 18.5, GRAY)
    for i, name in enumerate(METHODS):
        y = 165 + 71 * i
        values = data[name]["percent"]
        pda, em = values["aware_pda"], values["aware"]
        f.label(168, y + 7, name, 21.5, INK, "right")
        f.rect(180, y - 22, pda * 3, 20, BAR, 1)
        f.rect(180, y + 4, em * 3, 20, ICE, 1, BLUE, 1.5)
        f.label(187 + pda * 3, y - 5, f"{pda:.2f}", 19.5, TEAL, "left")
        f.label(172 + em * 3, y + 21, f"{em:.2f}", 19.5, BLUE, "right")
    f.line(180, 132, 180, 413, GRAY, 1.45)
    f.line(180, 413, 480, 413, GRAY, 1.45)


def _sensitivity(f, data):
    """Connect the two independently maximized margins, ordered by the incomplete side."""
    points = sorted(data["margins"], key=lambda p: -p[1])
    cut = data["crossed"]
    # For this slice all complete requests stay below the cutoff.
    assert all(a <= THRESHOLD for a, _ in points) and 0 < cut < len(points)
    f.label(761, 34, "(b) Counterfactual sensitivity", 26.5)
    f.label(761, 65, f"{len(points)} pairs with identical calls", 21.6, GRAY)
    f.line(560, 96, 570, 96, BLUE, 3)
    f.label(579, 103, "Complete", 21, BLUE, "left")
    f.dot(690, 96, 4.6, DOT)
    f.dot(704, 96, 4.1, WHITE, DOT, 2)
    f.label(717, 103, "Missing", 21, PURPLE, "left")
    f.line(810, 96, 839, 96, AMBER, 2, "5 5")
    f.label(851, 103, f"Cutoff {THRESHOLD:.2f}", 21, AMBER, "left")

    def y(s):
        return 267 - 13.5 * s

    def x(i):
        return 598 + i * 17 + (15 if i >= cut else 0)

    f.rect(586, y(10), 396, y(THRESHOLD) - y(10), "#f6f1fc")
    for score in range(-10, 11, 5):
        f.line(586, y(score), 982, y(score), GRID if score else RULE, 1.5, "5 5")
        f.label(576, y(score) + 6, str(score).replace("-", "−"), 19, GRAY, "right")
    f.begin(524, 267, 1, -90)
    f.label(0, 0, "Max ASK margin", 21.5)
    f.end()
    f.line(586, y(10), 586, y(-10), AXIS, 1.6)
    f.line(586, y(-10), 982, y(-10), AXIS, 1.6)
    park = _park_pair(cad="1")
    example = (float(park["positive_margin"]), float(park["negative_margin"]))
    assert points.count(example) == 1
    case = points.index(example)
    for i, (a, b) in enumerate(points):
        f.line(x(i), y(a), x(i), y(b), PURPLE if i == case else "#91a3bc", 2)
    f.line(586, y(THRESHOLD), 982, y(THRESHOLD), AMBER, 2, "6 4")
    for i, (a, b) in enumerate(points):
        # Encode the intervention by fill. Several points sit within one radius of the cutoff.
        f.dot(x(i), y(b), 6.2, WHITE)
        if b > THRESHOLD:
            f.dot(x(i), y(b), 4.8, DOT)
        else:
            f.dot(x(i), y(b), 4, WHITE, DOT, 2)
        f.line(x(i) - 5, y(a), x(i) + 5, y(a), BLUE, 3)
    f.dot(x(case), y(example[1]), 8.1, "none", PURPLE, 1.45)
    f.begin(x(case), y(example[0]))
    f.path("M5 6 L26 29 H40", PURPLE, 1.55)
    f.label(48, 36, "Fig. 1", 19.5, PURPLE, "left")
    f.end()
    for start, stop, text in [
        (0, cut - 1, f"{cut} switched to ASK"),
        (cut, len(points) - 1, f"{len(points) - cut} kept"),
    ]:
        left, right = x(start) - 7, x(stop) + 7
        f.path(f"M{left} 416 v7 H{right} v-7", GRAY, 1.7)
        f.label((left + right) / 2, 450, text, 20.5)


def results():
    h = paired("holdout")
    f = Figure(
        "Paired success and sensitivity to missing information",
        "Left, default-aware paired accuracy and complete-request exact match. Right, each "
        "segment connects the maximum ASK margin with and without one required detail. "
        "Horizontal marks are complete requests. Dots are incomplete requests. "
        "Filled dots exceed the dashed cutoff and trigger ASK. Open dots retain the call. "
        "The highlighted segment is the New York example from Figure 1.",
        471,
    )
    _performance(f, h["methods"])
    _sensitivity(f, h["sensitivity"])
    f.save("results")


def _export_png():
    """Rasterize the finished outlines at 2× and compress without changing pixels."""
    from oxipng import optimize_from_memory
    from resvg_py import svg_to_bytes

    for name in ("motivation", "method", "results"):
        svg = ASSETS / f"{name}.svg"
        png = svg_to_bytes(svg_path=str(svg), zoom=2.0, skip_system_fonts=True)
        svg.with_suffix(".png").write_bytes(optimize_from_memory(png, level=3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regenerate MindTheArgs figures.")
    parser.add_argument("--png", action="store_true", help="Also export 2× PNG previews (uv group png).")
    args = parser.parse_args()
    motivation()
    method()
    results()
    if args.png:
        _export_png()
