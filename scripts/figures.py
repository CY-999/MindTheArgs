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
    schema,
    shuffle,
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


def _brace(f, left, right, label, color):
    """Annotate a term on the common baseline of the two training objectives."""
    mid = (left + right) / 2
    f.path(
        f"M{left} 447 q1.5 7 10 7 H{mid - 10} q8 0 10 6 q2 -6 10 -6 H{right - 10} q8.5 0 10 -7",
        color,
        1.8,
    )
    f.label(mid, 486, label, 21, color)


def _policy_learning(f):
    # Group 2341 contains three call attempts and one valid reply. Show a representative
    # of each kind and the signs computed in the original four-rollout group.
    mail(f, 70, 136, 0.96)
    f.label(298, 145, "Verify a few email addresses.", 26)
    f.path("M154 187 H145 Q129 187 129 205 M392 187 H400 Q416 187 416 205", BLUE, 2.1)
    for x in (129, 416):
        f.head(x, 205, 90, BLUE)
    f.label(273, 194, "Missing list · 4 rollouts", 20.5, GRAY)

    # Both the call with an empty list and the untagged reply receive zero format reward.
    f.rect(27, 260, 503, 64, "#f1f4f8", 4)
    f.line(174, 306, 194, 306, RULE)
    f.line(351, 306, 371, 306, RULE)
    f.label(273, 285, "Format tie", 21, INK)
    f.label(269, 313, "Vanilla", 20, GRAY, "right")
    f.math(278, 313, "𝐴 = 0", 21.5, GRAY, "left")
    for x, icon, label, reward, sign in [
        (129, tool, "Verify([])", 0, "<"),
        (416, chat, "Ask for the list", 1, ">"),
    ]:
        start = x - (width(label, 24.5) + 48) / 2
        icon(f, start + 16, 235, 0.72, BLUE, ICE)
        f.label(start + 48, 243, label, 24.5, INK, "left")
        f.math(x, 314, "𝐹 = 0", 24.5, GRAY)
        f.label(x, 285, "Untagged reply" if reward else "Unexpected call", 20, GRAY)
        f.math(x - 61, 363, f"𝐷 = {reward}", 27.5, BLUE)
        f.arrow(x - 20, 354, x + 15, 354, BLUE)
        f.math(x + 62, 363, f"𝐴 {sign} 0", 27.5, BLUE)

    f.math(275, 434, "𝐴 = 𝑍_𝐺(𝐷)  +  𝜆 𝑍_𝐺(𝐷 ⋅ 𝐹)", 36)
    _brace(f, 154, 245, "Decision credit", BLUE)
    _brace(f, 324, 463, "Gated format credit", BLUE)
    f.math(33, 518, "𝐷", 23.5, BLUE)
    f.label(48, 518, "rewards valid abstention", 20.5, GRAY, "left")
    f.label(276, 518, "·", 23.5, GRAY)
    f.math(306, 518, "𝑍_𝐺", 23.5, BLUE)
    f.label(326, 518, "standardizes by group", 20.5, GRAY, "left")


def _token(f, x, y, digit, size, color, fill=WHITE):
    f.rect(x - size / 2, y - size / 2, size, size, fill, 6, color, 1.9)
    f.label(x, y + size * 0.24, digit, size * 0.74, color)


def _action_learning(f):
    # First-epoch menu for g2802. Only ASK indices are shuffled, once for both inputs.
    calendar(f, 631, 132, 0.97)
    f.label(865, 144, "Book a visit · date and time required", 24)
    shuffle(f, 654, 188, 0.87)
    f.label(683, 196, "Shared menu", 22.3, PURPLE, "left")
    f.math(823, 196, "𝜎", 26, PURPLE)
    f.label(845, 196, "· shuffle ASK indices", 22, PURPLE, "left")
    menu = ("KEEP", "ASK(date)", "ASK(time)")
    for digit, x in enumerate((622, 754, 946)):
        color = TEAL if digit == 0 else AMBER
        _token(f, x, 238, digit, 33, color)
        f.label(x + 27, 246, menu[digit], 23, color, "left")

    for y, query, digit, color, tint in [(300, "𝑥^+", 0, TEAL, MINT), (357, "𝑥^−", 2, AMBER, PEACH)]:
        f.math(605, y + 8, query, 28)
        f.label(643, y + 8, "Tomorrow", 25, INK, "left")
        if digit == 0:
            f.path(f"M759 {y - 14}l97 -2 v32 l-97 1Z", "none", 0, MINT)
            f.label(807, y + 8, "at 3 pm", 25, TEAL)
        else:
            f.line(762, y + 6, 851, y + 6, AMBER, 2.3, "6 6")
        f.arrow(867, y, 897, y, PURPLE)
        f.math(924, y + 8, "𝑎 =", 24)
        _token(f, 972, y, digit, 42, color, tint)
        f.label(1003, y + 8, menu[digit], 21.5, color, "left")

    f.math(842, 434, "−log 𝑝_𝜙(𝑎 ∣ 𝑥, 𝑇, 𝜎)", 34)
    _brace(f, 704, 982, "Single-token cross-entropy", PURPLE)
    f.label(842, 518, "Two separate inputs · one target digit each", 21.5, GRAY)


def _inference(f):
    f.line(24, 544, 1096, 544, RULE, 1.7)
    f.label(29, 587, "(c) Selective intervention at inference", 29, INK, "left")
    user(f, 71, 730)
    f.label(71, 800, "Request", 23)
    f.arrow(113, 728, 170, 728, BLUE)
    f.label(142, 708, "+ tools", 20.5, BLUE)
    executor(f, 222, 731, 0.97)
    f.label(196, 800, "Executor", 23, BLUE)
    f.math(265, 800, "𝜋_𝜃", 27.5, BLUE)
    f.arrow(276, 728, 361, 728, BLUE)
    f.label(319, 692, "Eligible", 20.5, BLUE)
    f.label(319, 716, "single call", 20.5, BLUE)
    schema(f, 399, 725, 1.03)
    f.label(399, 795, "Selected tool", 21.5)
    f.label(399, 820, "schema + menu", 21.5)
    f.arrow(438, 728, 496, 728, PURPLE)
    discriminator(f, 544, 727, 1.04)
    f.label(526, 800, "CAD", 23, PURPLE)
    f.math(571, 800, "𝑝_𝜙", 28, PURPLE)

    # The request reaches CAD independently of the call used to look up the tool.
    f.path("M71 676 V654 Q71 633 92 633 H191 M426 633 H523 Q544 633 544 654 V676", PURPLE, 2.4)
    f.head(544, 676, 90, PURPLE)
    f.label(307, 642, "Original request", 24, PURPLE)
    f.label(309, 860, "CAD sees no proposed values or reasoning.", 22, GRAY)

    # The axis increases upward as in the paired margin plot. Equality belongs to KEEP.
    f.label(855, 587, "Maximum ASK margin", 25)
    f.math(853, 639, "𝑠 = max_{1≤𝑗≤𝑚} [log 𝑝_𝜙(𝑗) − log 𝑝_𝜙(0)]", 30)
    f.arrow(596, 746, 650, 746, PURPLE)
    f.math(625, 729, "𝑠", 28, PURPLE)
    f.line(672, 677, 672, 746, AMBER, 3.3)
    f.head(672, 671, -90, AMBER)
    f.line(672, 746, 672, 832, TEAL, 3.3)
    f.dot(672, 746, 4.5, TEAL)
    f.line(681, 746, 805, 746, AMBER, 1.9, "5 5")
    f.line(1001, 746, 1091, 746, AMBER, 1.9, "5 5")
    f.label(888, 752, "Calibrated cutoff", 20.5, GRAY)
    f.math(976, 752, "𝜏", 25, GRAY)
    for y, rule, label, meaning, color, icon, tint in [
        (686, "𝑠 > 𝜏", "ASK", "Clarify the top-ranked field", AMBER, chat, PEACH),
        (787, "𝑠 ≤ 𝜏", "KEEP", "Preserve the original call", TEAL, tool, MINT),
    ]:
        f.math(736, y + 24, rule, 27.5, color)
        icon(f, 817, y + 13, 0.89, color, tint)
        f.label(852, y + 7, label, 25, color, "left")
        if label == "ASK":
            f.math(900, y + 7, "(𝑓^∗)", 25, color, "left")
        f.label(852, y + 39, meaning, 20.5, INK, "left")


def method():
    f = Figure(
        "Two contrasts for learning grounded tool use",
        "On a pre-call abstention task, DA-GRPO breaks a format tie with a decision reward. "
        "It standardizes decision and gated format rewards separately. CAD starts from the "
        "executor weights and learns a single digit for each member of a counterfactual pair. "
        "At inference only the request and selected tool schema and menu reach CAD. "
        "If the best ASK log probability exceeds KEEP by more than the calibrated cutoff, "
        "ask about that field. Otherwise retain the original call.",
        888,
        1120,
    )
    for x, title, contrast, color in [
        (273, "(a) Policy learning · DA-GRPO", "Same request, different actions.", BLUE),
        (847, "(b) Action learning · CAD", "Same task, different evidence.", PURPLE),
    ]:
        f.label(x, 44, title, 30.5, color)
        f.label(x, 85, contrast, 27)
    f.line(560, 71, 560, 521, RULE, 1.7, "4 7")
    f.label(560, 26, "Copy weights", 20, GRAY)
    f.arrow(493, 40, 627, 40, GRAY, "5 5")
    _policy_learning(f)
    _action_learning(f)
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
