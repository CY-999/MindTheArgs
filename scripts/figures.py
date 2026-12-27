"""Rebuild the three paper figures with `uv run python -m scripts.figures`."""

from mindtheargs.config import THRESHOLD
from mindtheargs.evaluation.report import METHODS, paired, rows
from scripts.drawing import (
    AMBER,
    BLUE,
    GRAY,
    ICE,
    INK,
    MINT,
    PEACH,
    PURPLE,
    RULE,
    TEAL,
    WHITE,
    Figure,
    width,
)
from scripts.icons import calendar, chat, discriminator, executor, mail, park, schema, tool, user


def motivation():
    """When2Call. The two parsed calls agree up to argument serialization order."""
    (pair,) = [
        x
        for x in rows("paired/holdout")
        if x["id"] == "live_multiple_460-145-11" and x["cad"] == "0" and x["policy"] == "da-grpo"
    ]
    assert pair["same_call"] == pair["em"] == "1" and pair["field"] == "location"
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


def _training(f):
    """Two different sources of supervision. Text is condensed for the illustration."""
    for x, name, caption, color in [
        (250, "(a) DA-GRPO", "Same request, different actions", BLUE),
        (750, "(b) CAD", "Same task, different evidence", PURPLE),
    ]:
        f.label(x, 39, name, 31, color)
        f.label(x, 76, caption, 26)
    f.line(500, 19, 500, 335, RULE, 1.65, "4 7")
    # Group 2341 has three call attempts and one clarification. Show the two distinct outcomes.
    mail(f, 63, 123, 0.94)
    f.label(283, 132, "Verify a few email addresses.", 26)
    calendar(f, 576, 122, 0.94)
    f.label(784, 132, "Book a visit (date, time)", 26)
    for x, color in [(42, BLUE), (546, PURPLE)]:
        f.begin(x, 229)
        f.path("M0 -44 Q-12 -44 -12 -25 V-13 Q-12 -2 -21 0 Q-12 2 -12 13 V25 Q-12 44 0 44", color, 2.4)
        f.end()
    for j, (icon, action, sign, color, tint) in enumerate(
        [
            (tool, "Call tool", "A < 0", AMBER, PEACH),
            (chat, "Clarify", "A > 0", TEAL, MINT),
        ]
    ):
        y = 195 + j * 68
        icon(f, 82, y, 0.77, BLUE, ICE)
        f.label(117, y + 8, action, 25, INK, "left")
        f.arrow(226, y, 257, y, BLUE)
        f.label(325, y + 8, f"Reward {j}", 24)
        f.rect(389, y - 20, 82, 39, tint, 6)
        f.label(430, y + 8, sign, 25, color)

    # Pair g2802, first-epoch menu. 0 keeps the call, 1 asks for date, 2 for time.
    for j, (digit, target, color, tint) in enumerate(
        [(0, "KEEP", TEAL, MINT), (2, "ASK(time)", AMBER, PEACH)]
    ):
        y = 195 + j * 68
        f.label(554, y + 8, "Tomorrow", 25, INK, "left")
        if j:
            f.line(674, y + 5, 765, y + 5, AMBER, 2.1, "6 7")
        else:
            f.path(f"M670 {y - 10} l97 -2 v24 l-96 1Z", "none", 0, MINT)
            f.label(718, y + 8, "at 3 pm", 25, TEAL)
        f.arrow(775, y, 805, y, PURPLE)
        f.rect(820, y - 20, 38, 40, tint, 6, color, 2.4)
        f.label(839, y + 9, digit, 29, color)
        f.label(871, y + 9, target, 26, color, "left")
    f.label(250, 332, "Group-relative policy update", 24, BLUE)
    f.label(750, 332, "One action token per request", 24, PURPLE)


def _inference(f):
    f.line(24, 362, 976, 362, RULE, 1.7)
    f.label(26, 406, "(c) Selective intervention", 29, INK, "left")
    f.label(974, 405, "Eligible single calls", 23, GRAY, "right")
    user(f, 79, 516, 1.07)
    f.label(79, 591, "User request", 23)
    f.arrow(123, 515, 191, 515, BLUE)
    f.label(157, 497, "+ tools", 21, BLUE)
    executor(f, 247, 521, 1.01)
    f.label(247, 591, "Executor", 25, BLUE)
    f.arrow(304, 515, 394, 515, BLUE)
    schema(f, 437, 514, 1.10)
    f.label(437, 591, "Selected schema", 23)
    f.arrow(482, 515, 567, 515, PURPLE)
    discriminator(f, 623, 514, 1.11)
    f.label(623, 591, "CAD margin", 24, PURPLE)
    # CAD reads the original request and the selected schema in parallel.
    f.path("M79 466 V458 Q79 441 98 441 H602 Q623 441 623 458 V466", PURPLE, 2.3)
    f.head(623, 466, 90, PURPLE)
    f.rect(243, 420, 216, 42, WHITE)
    f.label(351, 449, "Original request", 24, PURPLE)
    for icon, y, color, tint, action, outcome in [
        (tool, 467, TEAL, MINT, "KEEP", "Use original call"),
        (chat, 567, AMBER, PEACH, "ASK(field)", "Clarify"),
    ]:
        f.path(f"M674 515 C714 515 693 {y} 733 {y}", color, 2.5)
        f.head(733, y, 0, color)
        icon(f, 771, y, 0.82, color, tint)
        f.label(808, y - 3, action, 26, color, "left")
        f.label(808, y + 25, outcome, 23, INK, "left")


def method():
    f = Figure(
        "Two sources of supervision for grounded tool use",
        "DA-GRPO compares actions sampled for the same request. CAD learns one action digit as "
        "the evidence varies. At inference, CAD uses only the request and the selected schema "
        "to keep the original call or ask about a required field.",
        618,
    )
    _training(f)
    _inference(f)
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
    f.dot(691, 96, 5.3, DOT, WHITE, 1)
    f.label(705, 103, "Missing", 21, PURPLE, "left")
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
    for i, (a, b) in enumerate(points):
        f.line(x(i), y(a), x(i), y(b), "#91a3bc", 2)
    f.line(586, y(THRESHOLD), 982, y(THRESHOLD), AMBER, 2, "6 4")
    for i, (a, b) in enumerate(points):
        f.line(x(i) - 5, y(a), x(i) + 5, y(a), BLUE, 3)
        f.dot(x(i), y(b), 5.3, DOT, WHITE, 1)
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
        "Above the dashed cutoff CAD asks for clarification.",
        471,
    )
    _performance(f, h["methods"])
    _sensitivity(f, h["sensitivity"])
    f.save("results")


if __name__ == "__main__":
    motivation()
    method()
    results()
