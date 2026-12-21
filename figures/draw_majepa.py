"""Render the paper figure next to this file with Python 3 and Matplotlib.

All symbols are schematic. Positions use a top-left origin and scale to the
print width given by INCHES. SVG outlines preserve labels on other machines.
"""

from math import cos, hypot, radians, sin
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Wedge
from matplotlib.path import Path as Curve

OUT = Path(__file__).resolve().parent
W, H = 1800, 981
INCHES = 7.0
PT = 72 * INCHES / W
FONTS = {f.name for f in font_manager.fontManager.ttflist}
FAMILY = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in FONTS)
FONT_SCALE = 0.91 if FAMILY == "DejaVu Sans" else 1
mpl.rcParams.update(
    {
        "font.family": [FAMILY, "DejaVu Sans"],
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "axes.linewidth": 0,
    }
)
fig = plt.figure(figsize=(INCHES, H * INCHES / W), facecolor="white", dpi=200)
ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(H, 0))
ax.set_axis_off()

INK, EDGE, RULE = "#172333", "#32485d", "#bccbd4"
BLUE, GREEN, RUST = "#2667b1", "#078473", "#ca663d"
AGENTS = (BLUE, GREEN, RUST)
HEAD = (-34, -144, 132)
WHITE = "white"
# Schematic embedding patterns, not measured activations or model dimensions.
NOW = (0.75, 0.21, 0.46, 0.92, 0.33, 0.62, 0.18, 0.54)
PRED = (
    (0.24, 0.81, 0.48, 0.72, 0.12, 0.43, 0.87, 0.35),
    (0.88, 0.43, 0.19, 0.67, 0.42, 0.24, 0.59, 0.86),
    (0.32, 0.68, 0.18, 0.39, 0.87, 0.76, 0.35, 0.59),
)
TARGET = (
    (0.32, 0.75, 0.37, 0.85, 0.26, 0.36, 0.76, 0.29),
    (0.81, 0.56, 0.28, 0.71, 0.32, 0.21, 0.51, 0.92),
    (0.23, 0.79, 0.29, 0.45, 0.74, 0.83, 0.31, 0.49),
)


def tint(c, amount):
    return tuple(1 - amount * (1 - v) for v in colors.to_rgb(c))


def txt(x, y, s, size=29, bold=False, c=INK, align="center", **kw):
    return ax.text(
        x,
        y,
        s,
        ha=align,
        va="center",
        color=c,
        fontsize=size * PT * FONT_SCALE,
        weight="bold" if bold else "regular",
        linespacing=1.04,
        zorder=10,
        **kw,
    )


def shape(p, clip=None):
    ax.add_patch(p)
    if clip is not None:
        p.set_clip_path(clip)
    return p


def box(x, y, w, h, face, edge="none", lw=2, r=8, z=2, clip=None):
    return shape(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=face,
            edgecolor=edge,
            linewidth=lw * PT,
            zorder=z,
        ),
        clip,
    )


def dot(x, y, r, face, edge="none", lw=2, z=4, clip=None):
    return shape(Circle((x, y), r, facecolor=face, edgecolor=edge, lw=lw * PT, zorder=z), clip)


def polygon(points, face, edge="none", lw=2, z=3, clip=None):
    return shape(
        Polygon(
            points,
            closed=True,
            facecolor=face,
            edgecolor=edge,
            linewidth=lw * PT,
            joinstyle="round",
            zorder=z,
        ),
        clip,
    )


def line(points, c=EDGE, lw=2.8, z=3, clip=None):
    (art,) = ax.plot(
        *zip(*points),
        color=c,
        lw=lw * PT,
        zorder=z,
        solid_capstyle="round",
        solid_joinstyle="round",
    )
    if clip is not None:
        art.set_clip_path(clip)


def path(coords, c=EDGE, lw=2.7, z=3):
    verts, codes = [coords[0]], [Curve.MOVETO]
    for part in coords[1:]:
        verts.extend(zip(part[::2], part[1::2]))
        codes += [{2: Curve.LINETO, 4: Curve.CURVE3, 6: Curve.CURVE4}[len(part)]] * (
            len(part) // 2
        )
    shape(
        PathPatch(
            Curve(verts, codes),
            fill=False,
            lw=lw * PT,
            edgecolor=c,
            capstyle="round",
            joinstyle="round",
            zorder=z,
        )
    )


def arrow(*points, c=EDGE, lw=2.9, head=14, z=3):
    x, y = points[-1]
    u, v = points[-2][-2:]
    d = hypot(x - u, y - v)
    dx, dy = head * (x - u) / d, head * (y - v) / d
    path([*points[:-1], (x - 0.72 * dx, y - 0.72 * dy)], c, lw, z)
    polygon(
        [
            (x, y),
            (x - dx - 0.47 * dy, y - dy + 0.47 * dx),
            (x - dx + 0.47 * dy, y - dy - 0.47 * dx),
        ],
        c,
        z=z + 1,
    )


def forward(x1, x2, y, **kw):
    arrow((x1, y), (x2, y), **kw)


def panel(x, w, y, letter, title):
    txt(x, y, letter, 40, True, align="left")
    txt(x + 48, y + 1, title, 36, True, align="left")
    line([(x, y + 35), (x + w, y + 35)], RULE, 2, z=1)


def pointer(x, y, angle, r, col, clip=None):
    a = radians(angle)
    pts = [
        (x + r * (u * cos(a) - v * sin(a)), y + r * (u * sin(a) + v * cos(a)))
        for u, v in [(1, 0), (-0.8, 0.72), (-0.49, 0), (-0.8, -0.72)]
    ]
    polygon(pts, col, WHITE, 1.8, 7, clip)


# The agent views are cropped from the same illustrative scene.
POS = ((-42, 18), (51, 3), (16, -55))
BLOCKS = (
    (-62, -58, 54, 24),
    (-47, -33, 24, 32),
    (77, -41, 24, 44),
    (2, 53, 43, 23),
    (54, 71, 62, 24),
    (-82, 57, 20, 45),
)


def scene(x, y, radius, agent=None, after=False):
    overall = agent is None
    positions = [
        (u + int(after) * 12 * cos(radians(a)), v + int(after) * 12 * sin(radians(a)))
        for (u, v), a in zip(POS, HEAD)
    ]
    if overall:
        cx, cy = 0, 0
        scale = radius / 100
        clip = box(x, y, 2 * radius, 2 * radius, "#f5f8fa", r=13, z=1)
    else:
        a = radians(HEAD[agent])
        cx, cy = positions[agent]
        cx, cy = cx + 20 * cos(a), cy + 20 * sin(a)
        scale = radius / 51
        clip = dot(x, y, radius, "#f5f8fa", z=1)

    def xy(u, v):
        return x + (u - cx) * scale, y + (v - cy) * scale

    for i in range(-100, 101, 25):
        line([xy(i, -110), xy(i, 110)], "#dde6ec", 1.3, 1, clip)
        line([xy(-110, i), xy(110, i)], "#dde6ec", 1.3, 1, clip)
    for u, v, w, h in BLOCKS:
        box(*xy(u, v), w * scale, h * scale, "#bdcbd5", r=scale * 3, clip=clip)
    focus = 0 if overall else agent
    a = HEAD[focus]
    col = AGENTS[focus]
    shape(
        Wedge(
            xy(*positions[focus]),
            scale * 68,
            a - 31,
            a + 31,
            facecolor=tint(col, 0.22),
            edgecolor=tint(col, 0.60),
            lw=1.5 * PT,
            zorder=3,
        ),
        clip,
    )
    tx, ty = xy(-4, -7)
    polygon(
        [(tx + scale * i, ty + scale * j) for i, j in [(0, -9), (9, 0), (0, 9), (-9, 0)]],
        WHITE,
        EDGE,
        max(1.6, 2 * scale),
        5,
        clip,
    )
    for j in range(3) if overall else [agent]:
        if overall and j:
            dot(*xy(*positions[j]), 20 * scale, tint(AGENTS[j], 0.14), z=5, clip=clip)
        pointer(*xy(*positions[j]), HEAD[j], (18 if overall else 11) * scale, AGENTS[j], clip)
    if overall:
        box(x, y, 2 * radius, 2 * radius, "none", "#8fa3b1", 2, r=13, z=9)
    else:
        dot(x, y, radius, "none", AGENTS[agent], 2.7, z=9)


def encoder(x, y, w, h, rev=False):
    a = w / (-2 if rev else 2)
    b = h / 2
    pts = [(x - a, y - b), (x + a, y - b * 0.53), (x + a, y + b * 0.53), (x - a, y + b)]
    polygon(pts, "#dbeaf8", "#315f93", 2.5)
    for dx in (-0.48, 0, 0.48):
        span = b * (0.765 - 0.235 * dx) * 0.70
        line([(x + a * dx, y - span), (x + a * dx, y + span)], "#6a98c8", 3.3, 4)


def vector(x, y, pattern=NOW, col=BLUE, w=124, h=45):
    step = w / len(pattern)
    for i, a in enumerate(pattern):
        box(x - w / 2 + step * (0.5 + i), y, step - 1.6, h, tint(col, a), r=0, z=5)
    box(x, y, w, h, "none", tint(col, 0.9), 2, r=1.5, z=6)


def history(x, y, j=0, w=104, h=45, prior=False, imagined=False):
    col = AGENTS[j]
    box(x, y, w, h, tint(col, 0.09), col, 2.4, r=h * 0.25, z=4)
    variants = (
        (0.33, 0.68, 0.5, 0.88, 0.57, 0.35),
        (0.57, 0.32, 0.71, 0.45, 0.28, 0.8),
        (0.71, 0.42, 0.29, 0.88, 0.27, 0.54),
        (0.88, 0.35, 0.3, 0.57, 0.74, 0.39),
    )
    values = variants[-1 if prior else j]
    if imagined:
        values = values[2:] + values[:2]
    for i, v in enumerate(values):
        b = w / 8
        dx = x + (i - 2.5) * b
        box(dx, y, b * 0.72, h * 0.63, tint(col, v), r=1.8, z=5)


def state(x, y, j=0, s=1, prior=True):
    c = AGENTS[j]
    history(x, y - 23 * s, j, 128 * s, 45 * s, prior)
    for row in range(2):
        for i in range(7):
            box(
                x + (i - 3) * 18 * s,
                y + (15 + row * 18) * s,
                15 * s,
                15 * s,
                tint(c, 0.92 if i == ((4, 1) if prior else (2, 5))[row] else 0.19),
                r=1.8,
                z=5,
            )


def policy(x, y, w=117, h=86, bars=(0.28, 0.55, 1, 0.43, 0.19)):
    for i, v in enumerate(bars):
        c = BLUE if v == 1 else "#a5c3e1"
        box(x + (i - 2) * w * 0.19, y + (1 - v) * h * 0.5, w * 0.145, v * h, c, r=3.5, z=4)
    line([(x - w / 2, y + h * 0.5), (x + w / 2, y + h * 0.5)], EDGE, 2.8, 5)


def action(x, y, j=0, r=34, turn=0):
    dot(x, y, r, tint(AGENTS[j], 0.09), AGENTS[j], 2.4)
    a = radians(HEAD[j] + turn)
    u, v = cos(a) * r * 0.69, sin(a) * r * 0.69
    arrow(
        (x - u * 0.85, y - v * 0.85),
        (x + u, y + v),
        c=AGENTS[j],
        head=r * 0.61,
        lw=r * 0.17,
        z=6,
    )


def joint(x, y, w, dy, reverse=False):
    """Attention over agent tokens shown as a single bipartite graph."""
    box(x, y, w, 2 * dy + w * 0.48, "#f1ecf9", "#8e76ad", 2.5, r=18)
    a, b = x - w * 0.325, x + w * 0.325
    if reverse:
        a, b = b, a
    for i in (2, 1, 0):
        for j in (2, 1, 0):
            r, t = y + (i - 1) * dy, y + (j - 1) * dy
            mid = (b - a) * 0.40
            path(
                [(a, r), (a + mid, r, b - mid, t, b, t)],
                tint("#644190", 0.75 if j == 0 else 0.38),
                max(2.2, w * (0.024 if j == 0 else 0.017)),
                4,
            )
    for xx in (a, b):
        for i, col in enumerate(AGENTS):
            dot(xx, y + (i - 1) * dy, w * 0.078, col, WHITE, 2, z=6)


def acting():
    panel(20, 1760, 28, "a", "Decentralized execution")
    y = 224
    for x, label in [
        (120, "Environment"),
        (370, "Local observation"),
        (566, "Encoder"),
        (762, "Embedding"),
        (972, "Local state"),
        (1188, "Shared policy"),
        (1397, "Action"),
        (1650, "Updated history"),
    ]:
        txt(x, 106, label)
    scene(120, y, 92)
    scene(370, y, 69, 0)
    encoder(566, y, 93, 115)
    vector(762, y)
    state(972, y)
    policy(1188, y)
    action(1397, y, r=45)
    history(1650, y, 0, 146, 62)
    for x1, x2 in [
        (229, 289),
        (452, 508),
        (625, 688),
        (837, 896),
        (1049, 1118),
        (1259, 1339),
        (1456, 1563),
    ]:
        forward(x1, x2, y)
    arrow(
        (972, 280),
        (972, 296),
        (972, 312, 988, 312),
        (1634, 312),
        (1650, 312, 1650, 296),
        (1650, 268),
    )
    txt(
        1312,
        310,
        "Recurrent update",
        27,
        c=EDGE,
        bbox=dict(facecolor="white", edgecolor="none", pad=2.8),
    )
    txt(688, 311, "History", 28, align="right")
    history(762, 311, 0, 106, 43, True)
    arrow((827, 311), (849, 311), (865, 311, 865, 295), (865, 232), head=12)
    dot(865, 224, 4.6, EDGE)


def objective():
    panel(20, 1100, 385, "b", "Learning from replay")
    for x, label in [
        (124, "Updated history\nand action"),
        (358, "Cross-agent\nattention"),
        (561, "Prediction"),
        (750, "Target"),
        (904, "Target\nencoder"),
        (1053, "Next\nobservation"),
    ]:
        txt(x, 475, label, 28)
    joint(358, 693, 178, 108)
    for i, col in enumerate(AGENTS):
        y = 585 + i * 108
        history(79, y, i, 102, 45)
        txt(150, y - 1, "+", 29, c=EDGE)
        action(200, y, i, r=28)
        forward(237, 289, y, head=12)
        forward(428, 490, y, head=12)
        vector(561, y, PRED[i], col, w=117, h=40)
        txt(656, y + 3, "≈", 41, c=EDGE)
        vector(750, y, TARGET[i], col, w=117, h=40)
        forward(865, 820, y, head=12)
        encoder(904, y, 60, 67, True)
        forward(1005, 945, y, head=12)
        scene(1053, y, 39, i, True)

    txt(358, 877, "Joint predictor", 27)


def imagine():
    panel(1168, 612, 385, "c", "Imagined rollouts")
    x1, x2, x3 = 1255, 1490, 1696
    for x, label in [(x1, "Predicted\nembedding"), (x2, "Local state"), (x3, "Shared\npolicy")]:
        txt(x, 475, label, 28)
    y = 570
    vector(x1, y, PRED[0], w=117, h=40)
    forward(x1 + 72, x2 - 63, y)
    state(x2, y, 0, 0.82, False)
    forward(x2 + 65, x3 - 59, y)
    policy(x3, y, 95, 65, (0.18, 0.34, 0.65, 1, 0.43))
    joint(x1, 731, 125, 54, reverse=True)
    arrow((x1, 637), (x1, 601), head=12)
    arrow((x3, 615), (x3, 647), head=12)
    arrow((x2, 616), (x2, 647), head=12)
    for i, col in enumerate(AGENTS):
        y = 677 + 54 * i
        box(1586, y, 325, 49, tint(col, 0.07), r=11, z=1)
        action(x3, y, i, r=21.5, turn=(37, 0, -41)[i])
        history(x2, y, i, 101, 36, imagined=True)
        txt(1605, y - 1, "+", 28, c=EDGE)
        forward(1415, 1307, y, head=12)
    # Only the updated local history bypasses attention on its way to the next state.
    arrow(
        (1452, 656),
        (1452, 651),
        (1452, 637, 1438, 637),
        (1389, 637),
        (1375, 637, 1375, 623),
        (1375, 578),
        head=12,
        c=BLUE,
    )
    dot(1375, 570, 4.5, EDGE)

    txt(x1, 877, "Joint predictor", 27)
    txt(x2, 877, "Updated histories", 27)
    txt(x3 + 16, 877, "Actions", 27)


def outcomes():
    for left, right, label in (
        (20, 1120, "Predict each agent’s next observation embedding"),
        (1168, 1780, "Train the policy and centralized critic"),
    ):
        x = (left + right) / 2
        path(
            [
                (left, 898),
                (left, 902),
                (left, 911, left + 9, 911),
                (x - 10, 911),
                (x, 920),
                (x + 10, 911),
                (right - 9, 911),
                (right, 911, right, 902),
                (right, 898),
            ],
            "#97acbb",
            2,
        )
        txt(x, 948, label, 29, True, c=EDGE)


if __name__ == "__main__":
    acting()
    objective()
    imagine()
    outcomes()
    title = "MA-JEPA | Decentralized execution, learning from replay and imagined rollouts"
    description = (
        "Each agent acts on its own observation and history. Cross-agent attention "
        "predicts a separate next observation embedding for each agent. These predictions "
        "replace encoded observations during imagined rollouts for actor–critic learning."
    )
    for ext in ("svg", "pdf", "png"):
        metadata = {"Title": title, "Subject" if ext == "pdf" else "Description": description}
        fig.savefig(OUT / ("ma-jepa." + ext), dpi=600, facecolor=WHITE, metadata=metadata)
    plt.close(fig)
