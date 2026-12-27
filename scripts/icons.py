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


def mail(f, x, y, scale=1):
    f.begin(x, y, scale, -7)
    f.rect(-28, -19, 56, 38, "#e0efff", 5, BLUE, 2.8)
    f.path("M-26 16 L-7 0 M26 16 L7 0", BLUE, 2.1)
    f.path("M-27 -16 L-4 3 Q0 6 4 3 L27 -16", BLUE, 2.6, "#bddcff")
    f.end()


def calendar(f, x, y, scale=1):
    f.begin(x, y, scale, 3)
    f.rect(-24, -22, 48, 46, WHITE, 5, PURPLE, 2.7)
    f.path("M-24 -8H24V-17Q24 -22 19 -22H-19Q-24 -22 -24 -17Z", PURPLE, 2.3, "#cebdf0")
    for i in (-13, 12):
        f.line(i, -27, i, -16, PURPLE, 4.0)
    for j in (-1, 8, 17):
        for i in (-15, -5, 5, 15):
            f.dot(i, j, 2.4, PURPLE)
    f.dot(15, 13, 15, WHITE, PURPLE, 2.4)
    f.path("M15 4 V13 L22 18", PURPLE, 2.8)
    f.end()


def shuffle(f, x, y, scale=1):
    """Cross the two field indices, leaving KEEP fixed."""
    f.begin(x, y, scale)
    for a in (9, -9):
        route = f"M-16 {a} C-1 {a} -4 {-a} 14 {-a}"
        f.path(route, WHITE, 6)
        f.path(route + f" l-5 -5 M14 {-a} l-5 5", PURPLE, 2.4)
    f.end()


def executor(f, x, y, scale=1):
    f.begin(x, y, scale)
    f.line(0, -32, 0, -45, BLUE, 2.8)
    f.dot(0, -46, 5, "#afd5ff", BLUE, 2.5)
    f.rect(-43, -12, 86, 23, ICE, 6, BLUE, 2.5)
    f.path(
        "M-36 8 Q-40 -30 -19 -31 H20 Q39 -31 36 7 Q36 25 20 25 H-20 Q-36 25 -36 8 Z", BLUE, 3, "#cbe4ff"
    )
    f.rect(-27, -19, 54, 34, WHITE, 13, BLUE, 2.4)
    for i in [-12, 12]:
        f.rect(i - 2.8, -9, 5.6, 11, INK, 3)
    f.path("M-5 5 Q0 10 5 5", INK, 2.3)
    f.end()


def discriminator(f, x, y, scale=1):
    """Inspect the field scores for the selected tool."""
    f.begin(x, y, scale)
    f.rect(-30, -30, 45, 57, WHITE, 5, PURPLE, 2.3)
    for v in (-17, -4, 9):
        f.line(-20, v, 4, v, PURPLE, 2.5)
    f.line(17, 13, 33, 30, PURPLE, 8)
    f.line(17, 13, 33, 30, "#d4c4ef", 3.5)
    f.dot(10, 5, 18, WHITE, PURPLE, 2.7)
    f.line(1, -2, 19, -2, PURPLE, 3.2)
    f.line(1, 5, 13, 5, "#a590c1", 3.2)
    f.line(1, 12, 8, 12, "#a590c1", 3.2)
    f.end()
