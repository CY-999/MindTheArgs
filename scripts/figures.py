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
    # The selected tool identifies a schema. The proposed argument values stay with the executor.
    user(f, 90, 125, 1.24)
    f.label(90, 203, "User + tools", 27)
    f.arrow(147, 123, 258, 123, BLUE)
    executor(f, 333, 132, 1.24)
    f.label(333, 203, "DA-GRPO proposes a call", 27, BLUE)
    f.arrow(402, 123, 546, 123, PURPLE)
    f.label(474, 105, "Tool schema", 27, PURPLE)
    discriminator(f, 608, 123, 1.29)
    f.label(608, 203, "Calibrated CAD", 28, PURPLE)

    f.path("M90 72 V59 Q90 32 117 32 H232 M460 32 H576 Q603 32 603 59 V70", PURPLE, 2.6)
    f.head(603, 70, 90, PURPLE)
    f.label(346, 41, "Original request", 28, PURPLE)

    for y, label, color, fill, icon in [
        (70, "KEEP call", TEAL, MINT, tool),
        (176, "ASK(field)", AMBER, PEACH, chat),
    ]:
        f.path(f"M664 123 C703 123 718 {y} 753 {y}", color, 3)
        f.begin(753, y, 1.2)
        f.head(0, 0, 0, color)
        f.end()
        icon(f, 796, y, 1.1, color, fill)
        f.label(840, y + 11, label, 32, color, "left")


def _policy_learning(f):
    # The signs summarize two behaviors in the same four-rollout group (2341).
    f.label(250, 288, "Decision-aware advantages", 32, BLUE)
    mail(f, 52, 336, 0.8)
    f.label(87, 346, "No email list", 27, INK, "left")
    f.label(292, 346, "GRPO", 27, GRAY)
    f.label(419, 346, "DA-GRPO", 27, BLUE)
    for y, action, sign in [(392, "Verify([])", -1), (450, "Ask for addresses", 1)]:
        f.label(30, y + 9, action, 27, INK, "left")
        f.label(292, y + 10, "0", 29, GRAY)
        f.arrow(317, y, 382, y, BLUE)
        f.dot(419, y, 18, ICE)
        f.line(410, y, 428, y, BLUE, 3.8)
        if sign > 0:
            f.line(419, y - 9, 419, y + 9, BLUE, 3.8)


def _action_learning(f):
    f.label(750, 288, "Single-token supervision", 32, PURPLE)
    calendar(f, 555, 335, 0.8)
    f.label(597, 346, "Book a visit", 27, INK, "left")
    # Pair g2802. Show the actions encoded by the two target digits, independent of menu order.
    f.path("M656 378 Q690 377 755 375 L757 407 L656 409Z", "none", 0, MINT)
    f.label(706, 401, "at 3 pm", 27, TEAL)
    f.line(661, 455, 747, 455, AMBER, 2.5, "6 7")
    for y, action, color, fill in [
        (392, "KEEP", TEAL, MINT),
        (450, "ASK(time)", AMBER, PEACH),
    ]:
        f.label(529, y + 9, "Tomorrow", 27, INK, "left")
        f.arrow(770, y, 813, y, PURPLE)
        f.rect(824, y - 21, width(action, 29) + 24, 42, fill, 7)
        f.label(836, y + 10, action, 29, color, "left")


def method():
    f = Figure(
        "How MindTheArgs chooses between calling a tool and asking for clarification",
        "DA-GRPO proposes a call. Calibrated CAD uses the original request and selected tool schema "
        "to keep the call or ask for a missing field. Without email addresses, GRPO gives both "
        "behaviors zero advantage. DA-GRPO penalizes the empty call and favors asking for addresses. "
        "Removing the visit time changes the supervised action from KEEP to ASK(time).",
        492,
    )
    _inference(f)
    f.line(25, 236, 975, 236, RULE, 1.8)
    f.line(500, 263, 500, 470, RULE, 1.7, "4 7")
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


if __name__ == "__main__":
    motivation()
    method()
    results()
