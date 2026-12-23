"""Regenerate the three vector figures from the frozen results with uv run python -m scripts.figures."""

from statistics import mean, pstdev

from mindtheargs.config import THRESHOLD
from mindtheargs.evaluation.report import METHODS, paired, rows
from scripts.drawing import (
    AMBER,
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
from scripts.icons import chat, frozen, model, park, schema, tool, trainable, user


def motivation():
    """When2Call. The typed arguments agree even though their serialization order differs."""
    (pair,) = [
        x
        for x in rows("paired/holdout")
        if x["id"] == "live_multiple_460-145-11" and x["cad"] == "1" and x["policy"] == "da-grpo"
    ]
    assert pair["same_call"] == pair["trigger"] == "1" and pair["blocked"] == "0"
    f = Figure(
        "Same call, different evidence",
        "Both park searches produce New York, NY. CAD keeps the first call and asks for "
        "a city when the request omits New York. The vertical tick marks the calibrated threshold.",
        450,
    )
    for j, (title, color, fill) in enumerate(
        [("City specified", TEAL, MINT), ("City omitted", AMBER, PEACH)]
    ):
        f.begin(j * 500, 0)
        user(f, 52, 85, 1.06)
        f.label(113, 31, title, 23, color, "left")
        f.path(
            "M105 57 Q105 43 120 43 H458 Q475 43 475 59 V134 Q475 150 457 150 H121 "
            "Q105 150 105 134 V105 L87 90 L105 92Z",
            RULE,
            1.7,
            "#fafcfe",
        )
        f.label(123, 72, "Can you find me a list of parks", 22, INK, "left")
        if j == 0:
            f.rect(119, 80, 125, 26, fill, 4)
            f.label(123, 101, "in New York", 22, color, "left")
        else:
            f.line(125, 95, 236, 95, color, 2.3, "6 7")
        f.label(250, 101, "that have free entry", 22, INK, "left")
        f.label(123, 130, "and are suitable for children?", 22, INK, "left")
        f.arrow(289, 156, 289, 191, BLUE)
        f.label(274, 179, "DA-GRPO", 19, BLUE, "right")
        f.begin(18 if j else -10, 0)
        park(f, 95, 231, 1.04)
        f.label(151, 218, "Travel_1_FindAttractions", 22, INK, "left")
        f.rect(252, 229, 149, 32, fill, 5)
        f.label(151, 253, "location =", 22, GRAY, "left")
        f.label(325, 253, '"New York, NY"', 22, color)
        f.label(151, 282, "Park  ·  Free entry  ·  Kid-friendly", 19, GRAY, "left")
        f.end()
        f.end()
    f.line(500, 23, 500, 157, RULE, 1.6, "4 7")
    f.label(500, 212, "Same call", 20, GRAY)
    for y in [230, 241]:
        f.line(481, y, 519, y, INK, 4)
    f.label(500, 314, "CAD margin for location", 21)

    def axis(score):
        return 500 + (score - 1.56) * 34.5

    y = 345
    threshold = axis(THRESHOLD)
    f.line(79, y, threshold, y, TEAL, 3)
    f.line(threshold, y, 921, y, PURPLE, 3)
    f.line(threshold, y - 13, threshold, y + 14, INK, 2)
    f.label(threshold + 8, y + 31, f"Threshold {THRESHOLD:.2f}", 18, GRAY)
    for k, label, col in [
        ("positive_margin", "KEEP", TEAL),
        ("negative_margin", "ASK(location)", PURPLE),
    ]:
        score = float(pair[k])
        x = axis(score)
        f.dot(x, y, 8, col, WHITE, 2)
        f.label(x, y - 14, f"{score:+.2f}".replace("-", "−"), 22, col)
        f.label(x, y + 39, label, 25, col)
    tool(f, 102, 409, 0.88)
    f.label(254, 420, "Search in New York.", 22)
    chat(f, 625, 409, 0.9)
    f.label(771, 420, "Ask for the city.", 22)
    f.save("motivation")


def method():
    f = Figure(
        "MindTheArgs training and inference",
        "DA-GRPO assigns group-relative credit to pre-call decisions. A separate adapter "
        "learns one digit per counterfactual request. At inference only the request and "
        "selected schema enter CAD, which keeps the original call or asks for one field.",
        790,
    )
    # (a) One recorded group, in sampling order. The only non-call is the last trajectory.
    group = next(x for x in rows("training/credit") if x["responses"] == "call call call valid")
    decisions = list(map(int, group["decision_rewards"].split()))
    assert decisions == [0, 0, 0, 1] and group["format_rewards"] == "0 0 0 0"
    f.label(23, 34, "(a) Policy training  ·  DA-GRPO", 26, BLUE, "left")
    frozen(f, 713, 26)
    f.label(735, 33, "Frozen", 20, GRAY, "left")
    trainable(f, 845, 26)
    f.label(863, 33, "Trainable", 20, GRAY, "left")
    f.label(115, 79, "Pre-call request", 21)
    user(f, 73, 131, 0.93)
    schema(f, 151, 131, 0.96)
    f.label(115, 198, "No call expected", 19, GRAY)
    f.arrow(198, 132, 238, 132)
    model(f, 306, 132, "executor", training=True)
    f.label(306, 78, "Executor LoRA", 21, BLUE)
    f.label(306, 198, "Qwen3.5-4B", 19, GRAY)
    f.arrow(374, 132, 412, 132)
    f.label(474, 69, "Rollouts", 20)
    f.label(602, 69, "Decision D", 19)
    f.label(736, 69, "Gated D × F", 19)
    f.label(897, 69, "Advantage A", 19)
    f.line(424, 79, 966, 79, RULE, 1.45)
    for i, d in enumerate(decisions):
        y = 98 + 32 * i
        color = TEAL if d else AMBER
        if d:
            chat(f, 437, y, 0.46, TEAL, MINT)
        else:
            tool(f, 437, y, 0.46, AMBER, PEACH)
        f.label(460, y + 7, "Abstain" if d else "Call", 20, color, "left")
        f.label(602, y + 7, d, 20, color if d else GRAY)
        f.label(736, y + 7, 0, 20, GRAY)
        value = (d - mean(decisions)) / (pstdev(decisions) + 1e-6)
        f.rect(882 + min(0, value * 42), y - 8, abs(value) * 42, 16, "#7dcbb8" if d else "#f1ac76", 1)
        f.label(
            888 if not d else 853,
            y + 7,
            f"{value:+.2f}".replace("-", "−"),
            19,
            color,
            "left" if not d else "right",
        )
    f.line(882, 84, 882, 209, GRAY, 1.45)
    f.arrow(533, 146, 560, 146, GRAY)
    f.arrow(789, 146, 816, 146, GRAY)
    f.path("M922 217 V224 Q922 237 909 237 H321 Q306 237 306 222 V213", BLUE, 2.2)
    f.head(306, 213, -90, BLUE)
    f.rect(400, 217, 411, 31, WHITE)
    f.label(605, 243, "PPO update     A = Z(D) + 0.25 Z(D × F)", 21, BLUE)

    # (b) A shortened appointment example from the training split.
    f.line(21, 267, 258, 267, RULE, 1.6, "5 6")
    f.line(353, 267, 979, 267, RULE, 1.6, "5 6")
    f.label(23, 303, "(b) CAD training", 26, PURPLE, "left")
    f.dot(306, 247, 3.6, PURPLE)
    f.arrow(306, 247, 306, 356, PURPLE, "6 6")
    f.label(326, 300, "Initialize CAD from the trained executor", 20, PURPLE, "left")
    f.label(128, 350, "Book an appointment", 21)
    for j, label in enumerate(["Tomorrow at 3 pm", "Tomorrow"]):
        y = 383 + 39 * j
        f.label(39, y + 6, "x+" if j == 0 else "x−", 21, TEAL if j == 0 else PURPLE)
        if j == 0:
            f.rect(153, y - 17, 82, 31, MINT, 4)
        f.label(63, y + 6, label, 20, INK, "left")
        f.arrow(239, y, 254, y, GRAY)
    f.label(128, 469, "Date and time required", 19, GRAY)
    model(f, 306, 404, "cad", training=True, scale=0.84)
    f.label(306, 468, "CAD LoRA", 20, PURPLE)
    f.arrow(404, 403, 364, 403)
    f.label(505, 350, "Shuffled menu", 21)
    for i, label in enumerate(["KEEP", "ASK(time)", "ASK(date)"]):
        y = 379 + 32 * i
        f.rect(433, y - 15, 27, 27, [MINT, LILAC, ICE][i], 5)
        f.label(447, y + 5, i, 19, [TEAL, PURPLE, GRAY][i])
        f.label(472, y + 5, label, 20, INK, "left")
    f.line(624, 334, 624, 453, RULE, 1.6, "4 6")
    f.label(806, 350, "Action targets", 21)
    for j, digit in enumerate([0, 1]):
        y = 382 + 46 * j
        color = TEAL if j == 0 else PURPLE
        f.label(667, y + 6, "x+" if j == 0 else "x−", 21, color)
        for k in range(5):
            f.rect(696 + k * 23, y - 12, 18, 25, "#e5ebf0", 3)
        f.rect(818, y - 16, 32, 33, MINT if j == 0 else LILAC, 5, color)
        f.label(834, y + 7, digit, 22, color)
        f.label(865, y + 7, "KEEP" if j == 0 else "ASK(time)", 20, color, "left")
    f.label(752, 468, "Masked prompt", 18, GRAY)
    f.path("M834 449 V476 Q834 493 819 493 H385 Q368 493 368 476 V462 Q368 451 349 441", PURPLE, 2.2)
    f.head(349, 441, -150, PURPLE)
    f.rect(456, 473, 290, 31, WHITE)
    f.label(600, 499, "Single-token cross-entropy", 21, PURPLE)

    # (c) The two frozen policies have separate inputs. The adapter never reads generated values.
    f.line(21, 526, 979, 526, RULE, 1.6, "5 6")
    f.label(23, 562, "(c) Selective intervention at inference", 26, INK, "left")
    f.label(975, 562, "Both adapters frozen", 19, GRAY, "right")
    user(f, 76, 652, 0.89)
    f.label(76, 716, "User + tools", 20)
    f.arrow(118, 652, 169, 652)
    model(f, 226, 652, "executor", scale=0.82)
    f.label(226, 716, "Executor", 20, BLUE)
    f.arrow(284, 652, 342, 652)
    schema(f, 387, 652, 0.91)
    f.label(387, 716, "Selected schema", 19)
    f.arrow(424, 652, 475, 652)
    f.path("M76 611 V610 Q76 594 90 594 H517 Q531 594 531 607 V610", GRAY, 2.2)
    f.head(531, 610, 90, GRAY)
    f.rect(218, 578, 177, 32, WHITE)
    f.label(307, 601, "Original request", 20, GRAY)
    model(f, 531, 652, "cad", scale=0.82)
    f.label(531, 716, "CAD", 20, PURPLE)
    f.arrow(589, 652, 628, 652)
    f.path("M632 652 L703 602 L774 652 L703 702Z", PURPLE, 2, LILAC)
    f.label(703, 648, "Above", 19, PURPLE)
    f.label(703, 668, "threshold?", 18, PURPLE)
    f.label(703, 730, "Max margin", 19, GRAY)
    for y, caption, action, c in [(610, "Yes", "ASK(field)", PURPLE), (694, "No", "KEEP", TEAL)]:
        f.path(f"M760 {642 if y == 610 else 662} Q780 {y} 798 {y} H822", c, 2.1)
        f.head(822, y, 0, c)
        (chat if y == 610 else tool)(f, 853, y, 0.71)
        f.label(930, y - 2, action, 20, c)
        f.label(930, y + 21, "Clarify" if y == 610 else "Original call", 18, GRAY)
        f.label(790, y - 11 if y == 610 else y + 25, caption, 18, c)
    f.path("M226 727 V751 Q226 762 240 762 H853", GRAY, 1.9, "none", "6 5")
    f.head(853, 762, 0, GRAY)
    f.rect(437, 746, 210, 32, WHITE)
    f.label(541, 768, "No eligible single call", 20, GRAY)
    f.label(920, 768, "Pass through", 19, GRAY)
    f.save("method")


def results():
    """Three aligned zero-based axes. The four bars have the same order in every panel."""
    data = paired("holdout")["methods"]
    f = Figure(
        "Paired performance on When2Call",
        "Each percentage uses 309 held-out pairs. The four groups vary the execution policy "
        "and the presence of the frozen CAD discriminator.",
        362,
    )
    palette = [("#c6d1df", "#56697e"), ("#85b8ec", BLUE), ("#c2afe3", PURPLE), ("#56b49e", "#075c54")]
    labels = ["Vanilla GRPO", "DA-GRPO", "Vanilla GRPO + CAD", "DA-GRPO + CAD"]
    x = 500 - (sum(width(label, 21) + 35 for label in labels) + 3 * 42) / 2
    for label, (fill, edge) in zip(labels, palette, strict=True):
        f.rect(x, 19, 23, 16, fill, 1, edge, 1.5)
        f.label(x + 33, 34, label, 21, INK, "left")
        x += width(label, 21) + 35 + 42
    for index, (key, title) in enumerate(
        [("aware_pda", "(a) DA-PDA"), ("clarify", "(b) Correct clarification"), ("aware", "(c) DA-EM")]
    ):
        left = 76 + 311 * index
        for tick in range(0, 101, 20):
            y = 298 - tick * 2.30
            if index == 0:
                f.label(left - 10, y + 6, f"{tick}%", 18, GRAY, "right")
            f.line(
                left,
                y,
                left + 277,
                y,
                RULE if tick else GRAY,
                1.2 if tick else 1.8,
                "4 5" if tick else "none",
            )
        f.line(left, 68, left, 298, GRAY, 1.6)
        for j, (name, (fill, edge)) in enumerate(zip(METHODS, palette, strict=True)):
            value = data[name]["percent"][key]
            x = left + 39 + j * 66
            f.rect(x - 22, 298 - value * 2.30, 44, value * 2.30, fill, 0, edge, 1.4)
            f.label(x, 289 - value * 2.30, f"{value:.2f}", 20, INK if j < 3 else edge)
        f.label(left + 138, 337, title, 22)
    f.save("results")


if __name__ == "__main__":
    motivation()
    method()
    results()
