"""Original line drawings in local coordinates. Anchors are icon centers."""

from scripts.drawing import AMBER, BLUE, GRAY, ICE, INK, LILAC, MINT, PEACH, PURPLE, TEAL, WHITE


def user(f, x, y, scale=1):
    f.begin(x, y, scale)
    f.path("M-31 30 Q-30 11 -8 10 L8 10 Q30 11 31 30 Q0 35 -31 30Z", INK, 2.35, "#a9cff4")
    f.path("M-7 6 V13 L0 21 L7 13 V6", INK, 2, PEACH)
    f.path("M-14 12 L-7 19 L0 21 L-5 26 M14 12 L7 19 L0 21 L5 26", BLUE, 1.9)
    f.path(
        "M-17 -5 Q-26 -12 -17 -14 L-15 -21 H16 L17 -14 Q25 -12 17 -5 Q14 10 1 10 Q-12 10 -17 -5Z",
        INK,
        2.2,
        "#ffe1ba",
    )
    f.path(
        "M-18 -13 C-26 -32 -9 -36 1 -34 Q13 -36 17 -27 Q24 -23 18 -13 "
        "L14 -9 L13 -18 Q3 -19 -3 -25 Q-5 -19 -13 -18 L-15 -9Z",
        INK,
        2.3,
        "#485d75",
    )
    f.path("M-13 -30 Q-7 -33 -2 -31", "#a6bdcf", 2)
    for u in (-6, 7):
        f.dot(u, -10, 1.8, INK)
    f.path("M-3 -2 Q1 1 5 -2", INK, 1.8)
    f.end()


def park(f, x, y, scale=1):
    f.begin(x, y, scale)
    f.path("M-43 4 L-16 -7 L14 1 L40 -7 L45 23 L14 34 L-18 26 L-45 34Z", INK, 2.2, "#fff5df")
    f.path("M-17 -6 L-18 25 L13 33 L14 2Z", "none", 0, "#bde8d2")
    f.path("M-44 20 L-16 11 L14 21 L41 9", WHITE, 7)
    f.path("M-16 -4 L-18 25 M14 1 L14 32", GRAY, 1.4)
    for u, v, s in [(-9, 1, 0.78), (-25, 10, 1)]:
        f.begin(u, v, s)
        f.path("M0 0 V-19", INK, 3)
        f.path(
            "M-4 -7 C-22 -4 -20 -21 -12 -23 Q-13 -39 -1 -39 Q10 -39 10 -26 C23 -13 13 -5 4 -7Z",
            TEAL,
            2.3,
            "#8ed5b6",
        )
        f.path("M0 -3 V-23 M0 -13 L-6 -18 M0 -16 L5 -21", TEAL, 2)
        f.end()
    f.path("M10 15 Q22 20 36 13", "#c7b182", 2, dash="3 4")
    f.path("M23 11 C17 1 5 -9 5 -21 A18 18 0 0 1 41 -21 Q41 -9 23 11Z", INK, 2.3, "#f4ab71")
    f.dot(23, -21, 6.7, WHITE, AMBER, 2)
    f.end()


def chat(f, x, y, scale=1, color=PURPLE, fill=LILAC):
    f.begin(x, y, scale)
    f.path("M-12 12 C-36 -5 -16 -28 7 -22 C32 -18 30 17 1 17 L-13 25Z", color, 2.7, fill)
    f.path("M-5 -8 C-4 -17 13 -15 7 -6 Q6 -4 2 -2 L1 2", color, 3.2)
    f.dot(1, 9, 2.1, color)
    f.end()


def tool(f, x, y, scale=1, color=TEAL, fill=MINT):
    f.begin(x, y, scale, -4)
    f.path(
        "M5 -6 Q1 -24 18 -24 L11 -15 L17 -8 L26 -16 Q27 -1 12 0 L-9 22 C-17 29 -26 19 -19 12Z",
        color,
        2.6,
        fill,
    )
    f.dot(-13, 16, 2.6, color)
    f.end()


def schema(f, x, y, scale=1):
    f.begin(x, y, scale)
    f.rect(-16, -30, 43, 52, ICE, 4, GRAY, 1.8)
    f.rect(-23, -23, 43, 52, WHITE, 4, INK, 2.2)
    f.line(-15, -14, 11, -14, BLUE, 3.2)
    for y0, col in [(-3, TEAL), (8, AMBER), (19, TEAL)]:
        f.dot(-13, y0, 2.5, col)
        f.line(-5, y0, 10, y0, GRAY, 2.35)
    f.end()


def frozen(f, x, y, scale=1):
    f.begin(x, y, scale)
    for angle in range(0, 360, 60):
        f.begin(0, 0, 1, angle)
        f.path("M0 0 V-13 M-4 -11 L0 -7 L4 -11", BLUE, 2.1)
        f.end()
    f.end()


def trainable(f, x, y, scale=1):
    f.begin(x, y, scale)
    f.path(
        "M-6 11 Q-14 7 -9 -6 L-5 -2 Q0 -6 -1 -15 C11 -7 16 7 5 12 Q-1 15 -6 11Z", AMBER, 1.9, "#ffb96f"
    )
    f.path("M-3 9 Q-5 5 1 0 Q7 6 3 10 Q0 13 -3 9Z", "none", 0, WHITE)
    f.end()


def model(f, x, y, role, *, training=False, scale=1):
    """The color of the upper slab identifies the adapter across all panels."""
    f.begin(x, y, scale)
    color, face = (BLUE, "#a4cef9") if role == "executor" else (PURPLE, "#d2bbf4")
    for i in range(3):
        f.begin(0, 22 - 23 * i)
        base, fill = (color, face) if i == 2 else (GRAY, "#e7eef5")
        f.path("M-53 -5 L-34 -17 H52 L34 -5Z", base, 2, fill)
        f.path("M34 -5 L52 -17 V1 L34 14Z", base, 2, fill)
        f.rect(-53, -5, 87, 19, fill, 2, base, 2)
        for u in (-43, -35, -27):
            f.dot(u, 4.5, 2.2, base)
        f.line(-13, 4.5, 19, 4.5, base, 2)
        f.end()
    f.dot(44, 22, 15, WHITE)
    frozen(f, 44, 22, 0.95)
    f.dot(44, -27, 15, WHITE)
    (trainable if training else frozen)(f, 44, -27, 1)
    f.end()
