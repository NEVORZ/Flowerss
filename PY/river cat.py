
import argparse
import subprocess
from functools import lru_cache
from math import cos, exp, sin, tau
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image, ImageColor, ImageDraw

FPS, LOOP = 60, 20


def winter_on_the_han(t):
    t %= LOOP
    angle = tau * t / LOOP
    amplitude = 4
    wind = amplitude * sin(angle)
    frame = city.copy()
    powder.fall(frame, t, wind)
    departure = 0.6
    speed = 50 / 3
    travel = (t - departure) * speed
    left = round(travel) - train.width
    if -train.width < left < frame.width:
        frame.paste(train, (left, 58), train)
    frame.paste(bridge, mask=bridge)
    frame.paste(park, mask=park)
    lamp(frame)
    snow.fall(frame, t, wind)
    seated_cat(frame)
    period = 4.0
    phase = t % period
    tail_pose = 0
    if 0.23 <= phase < 1.17:
        tail_pose = 2
        if 0.47 <= phase < 0.93:
            tail_pose = 3
        elif phase < 0.32 or phase >= 1.08:
            tail_pose = 1
    tail(frame, tail_pose)
    nearby.fall(frame, t, wind)
    return frame


W, H = 180, 184
SX, SY = 117, 37
DARK = "#18293e"
BARK = "#293a50"
ICE = "#93b1cc"
SNOW = "#dbe7eb"
GOLD = "#ffe3ad"


@lru_cache(None)
def rgb(c):
    return ImageColor.getrgb(c) if isinstance(c, str) else c


def mix(a, b, w):
    f = min(1, max(0, w))
    return tuple(round(int(x) + (int(y) - int(x)) * f) for x, y in zip(rgb(a), rgb(b)))


def horizon():
    rng = Random(7684)
    y, x = np.mgrid[:H, :W]
    stops = [
        (0, "#3b657f"),
        (22, "#6894a9"),
        (36, "#99b4c3"),
        (49, "#d7cad0"),
        (64, "#dbbdba"),
        (83, "#9eb5bf"),
    ]
    base = np.stack(
        [
            np.interp(y, [p for p, c in stops], [rgb(c)[i] for p, c in stops])
            for i in range(3)
        ],
        axis=2,
    )

    light = np.exp(-(((x - SX) / 41) ** 2) - ((y - SY) / 20) ** 2)[:, :, None]
    dist = np.hypot(x - SX, y - SY)
    sky = base * (1 - 0.67 * light) + np.array([255, 193, 146]) * 0.67 * light
    sky += np.exp(-((dist / 13) ** 2))[:, :, None] * [52, 48, 34]
    sky[dist < 6.8] = [255, 235, 192]
    sky[dist < 6.25] = [255, 246, 212]
    a = Image.fromarray(np.clip(sky, 0, 255).astype("uint8"))
    p = ImageDraw.Draw(a)
    for u, v, l in [
        (7, 21, 26),
        (39, 26, 19),
        (51, 25, 4),
        (90, 36, 13),
        (98, 39, 23),
        (104, 40, 9),
        (113, 42, 33),
        (130, 41, 35),
        (154, 27, 26),
        (156, 26, 13),
        (98, 21, 7),
        (123, 28, 19),
    ]:
        color = mix(a.getpixel((u, v)), "#ffdcc1", 0.35 if v < 39 else 0.65)
        p.line((u, v, u + l, v), color)

    def ridge(anchors, shade, wash):
        ys = np.interp(np.arange(W), *zip(*anchors))
        for u, v in enumerate(ys):
            top = round(v + 0.56 * sin(u * 0.64) + rng.uniform(-0.6, 0.6))
            for j in range(top, 78):
                tint = mix(shade, wash, (j - v + sin(0.71 * u + 0.3 * j) * 1.6) / 13)
                if j - top < 5 and rng.random() < 0.25:
                    tint = mix(tint, wash, 0.4)
                p.point((u, j), tint)

    ridge(
        [
            (0, 39),
            (23, 46),
            (48, 51),
            (70, 46),
            (93, 52),
            (104, 48),
            (122, 54),
            (139, 47),
            (151, 44),
            (155, 46),
            (166, 41),
            (179, 46),
        ],
        "#ab9fae",
        "#d4bdba",
    )
    ridge(
        [
            (0, 43),
            (29, 52),
            (40, 49),
            (52, 44),
            (62, 44),
            (71, 47),
            (83, 51),
            (92, 52),
            (111, 59),
            (137, 54),
            (148, 51),
            (165, 53),
            (179, 48),
        ],
        "#697e97",
        "#9ca9b9",
    )

    p.line((59, 10, 59, 44), "#435775")
    p.line((60, 26, 60, 44), "#e6c6b4")
    p.line((58, 19, 60, 19), "#485f7a")
    p.line((58, 21, 60, 21), "#485f7a")
    p.rectangle((56, 23, 62, 26), "#425372")
    p.line((57, 22, 61, 22), "#e2dddd")
    p.line((56, 24, 62, 24), "#818394")
    p.line((60, 24, 62, 24), "#ffd89d")
    p.line((57, 27, 61, 27), "#73798b")
    p.point((59, 10), "#fba086")
    for j in [13, 16]:
        p.point((59, j), "#d7c8bb")
    p.line((55, 43, 63, 43), "#495f78")
    for i in [49, 52, 67]:
        p.line((i, 46, i, rng.randrange(38, 42)), "#697995")
    for i, pal in enumerate(
        [
            ("#8a93a8", "#a4a4b2", "#ceafb0"),
            ("#667d98", "#8191a6", "#bca5a3"),
            ("#415f7f", "#577794", "#9e909a"),
        ]
    ):
        u = -3
        while u < W:
            w = rng.randint(4 + i, 8 + i)
            v = (
                rng.randint(53, 62)
                + i * 5
                - round(
                    12 * exp(-(((u - 18) / 13) ** 2))
                    + 10 * exp(-(((u - 150) / 19) ** 2))
                    + 6 * exp(-(((u - 85) / 7) ** 2))
                )
            )
            v = max(v, 30)
            if 47 < u < 69:
                v += 3
            d, b, r = pal
            a0 = u + w - 2 if u < 111 else u + 1
            a1 = u + w - 1 if u < 111 else u
            p.rectangle((u, v, u + w - 1, 78), b)
            p.rectangle((min(a0, a1), v, max(a0, a1), 78), r)
            p.line((u, v, u + w - 1, v), mix(b, "#ffeacf", 0.64))
            p.line((u + 1, v - 1, u + w - 2, v - 1), d)
            if rng.random() < 0.25:
                p.line((u + 2, v - 1, u + 2, v - 3), d)
            for xx in range(u + 1, u + w - 1, 2):
                for yy in range(v + 2, 76, 3):
                    ink = d if rng.random() > 0.1 else mix(b, "#ffc68a", 0.86)
                    if rng.random() < 0.16:
                        continue
                    p.line((xx, yy, xx, yy + 1), ink)
            u += w + rng.randrange(1, 4)
    for j in range(135):
        x = rng.randrange(W)
        y = rng.randint(72, 76)
        p.ellipse(
            (x - 2, y, x + 2, y + 4), rng.choice(["#466681", "#56728b", "#405d77"])
        )
    p.line((0, 76, W, 76), "#8ea5b5")
    p.line((0, 77, W, 77), "#455e79")
    z = np.array(a)
    y, x = np.mgrid[:78, :W]
    haze = (
        0.12 + 0.5 * np.exp(-(((x - SX) / 36) ** 2) - ((y - 52) / 22) ** 2)
    ) * np.clip((y - 38) / 13, 0, 1)
    z[:78] = (
        z[:78] * (1 - haze[:, :, None]) + np.array([241, 202, 177]) * haze[:, :, None]
    )
    return Image.fromarray(z)


def water(im):
    rng = Random(516)
    p = ImageDraw.Draw(im)

    for y in range(78, 124):
        j = y - 78
        tint = mix("#94acbb", "#487293", j / 32)
        if 5 < j < 17:
            tint = mix(tint, "#2c516e", 0.47 * (1 - abs(j - 12) / 10))
        x = 0
        while x < W:
            k = rng.randrange(3, 19)
            col = mix(tint, rng.choice(["#597d9b", "#b5c2cf"]), rng.random() * 0.26)
            a = 0.45 * exp(-(((x + k * 0.5 - 117) / (18 + j * 0.28)) ** 2))
            p.line((x, y, x + k, y), mix(col, "#ffc293", a))
            x += k
        for u in [13, 81, 149]:
            if 6 < j < 27:
                dx = rng.randint(-3, 3)
                p.line(
                    (u - 3 + dx, y, u + 4 + dx, y),
                    mix(tint, "#203d5b", 0.45 * (1 - (j - 6) / 21)),
                )
        for k in range(9):
            x = rng.randrange(W)
            p.line(
                (x, y, x + rng.randrange(1, 10), y),
                mix(
                    im.getpixel((x, y)),
                    rng.choice(["#385d7a", "#b6cdd6"]),
                    rng.random() * 0.43,
                ),
            )
        for k in range(3):
            x = round(rng.gauss(117, 4 + j * 0.14))
            l = rng.randrange(1, 5 + int(j * 0.16))
            col = rng.choice(["#ffe3b9", "#f9c398", "#eef1df", "#f7b98d"])
            p.line(
                (x - l, y, x, y),
                mix(im.getpixel((x, y)), col, 0.83 if k == 0 else 0.36),
            )


def span():
    im = Image.new("RGBA", (W, H))
    d = ImageDraw.Draw(im)
    for x in [-55, 13, 81, 149]:
        for u in range(69):
            y = round(68 - 14 * (1 - (2 * u / 68 - 1) ** 2))
            k = x + u
            if u % 8 == 6:
                d.line((k, y, k, 68), "#385875")
            d.line((k, y, k, y + 2), "#31658b")
            d.point((k, y + 2), "#234669")
            d.point((k, y), "#a3bfcb")
            if u % 9 == 2:
                d.point((k, y + 1), "#3c80a3")
        d.polygon(
            [
                (x - 7, 72),
                (x + 7, 72),
                (x + 4, 76),
                (x + 4, 83),
                (x - 4, 83),
                (x - 4, 76),
            ],
            "#455d77",
        )
        d.rectangle((x - 5, 82, x + 5, 84), "#3a536d")
        d.line((x - 4, 82, x + 5, 82), "#678095")
        d.line((x + 3, 76, x + 3, 81), "#ae9193")
        d.line((x + 4, 76, x + 4, 81), "#c79e90")
        d.line((x - 6, 73, x + 6, 73), "#2e4864")
        d.line((x - 7, 85, x + 5, 85), "#445f79")
    for y, c in enumerate(["#25415b", "#d6d8d7", "#375b7a", "#274862", "#253e59"], 68):
        d.line((0, y, W, y), c)
    for x in range(2, W, 5):
        d.point((x, 70), "#69859b")
    return im


def skyline():
    a = horizon()
    water(a)
    p = ImageDraw.Draw(a)
    p.line((0, 58, W, 58), "#737f93")
    for x in range(6, W, 34):
        p.line((x, 55, x, 68), "#5b6780")
        p.line((x - 2, 56, x + 3, 56), "#677384")
        p.line((x, 58, x + 2, 56), "#677384")
    return a


@lru_cache(None)
def metro():
    im = Image.new("RGBA", (135, 11))
    p = ImageDraw.Draw(im)
    for i in range(4):
        x = i * 34
        if i:
            p.line((x - 1, 5, x - 1, 9), "#374861")
        p.rectangle((x, 4, x + 32, 9), "#b1bec6")
        p.line((x + 1, 4, x + 31, 4), "#ece1d5")
        p.line((x, 8, x + 32, 8), "#1587a0")
        p.line((x, 9, x + 32, 9), "#356586")
        p.line((x + 1, 10, x + 31, 10), "#223650")
        for j in (5, 21):
            p.line((x + j, 3, x + j + 6, 3), "#728197")
        if i in (1, 3):
            p.line((x + 11, 3, x + 9, 1, x + 11, 0, x + 14, 0), "#50637b")
        for j in (4, 10, 16, 22, 28):
            u = x + j
            p.rectangle((u - 1, 5, u + 2, 6), "#355678")
            p.line((u - 1, 5, u + 1, 5), "#ffd298")
            if (j + 2 * i) % 4:
                p.point((u, 6), "#d9a77d")
            p.line((u - 2, 5, u - 2, 7), "#7389a2")
        if i in (0, 3):
            edge = x if i == 0 else x + 32
            direction = 1 if i == 0 else -1
            for j in (0, 1):
                p.line((edge + direction * j, 5, edge + direction * j, 7), "#243852")
            p.point((edge, 8), "#f66d52" if i == 0 else "#fff6c2")
            p.point((edge, 4), (0, 0, 0, 0))
            p.point((edge, 9), (0, 0, 0, 0))
    return im


class Flakes:
    def __init__(self, count, layer):
        rng = np.random.default_rng(2017 + layer)
        self.layer = layer
        self.seed = rng.random(count)
        self.center = rng.uniform(0, W, count)
        self.sway = (
            rng.uniform(0.5, 3, count) if layer != 2 else rng.uniform(3.5, 6, count)
        )
        self.phase = rng.uniform(0, 2 * np.pi, count)
        self.cycles = rng.choice(
            [1, 2, 3],
            size=count,
            p=[0.48, 0.44, 0.08] if layer != 2 else [0.84, 0.16, 0],
        )
        self.opacity = rng.uniform(
            *[(0.27, 0.65), (0.45, 0.87), (0.35, 0.70)][layer], count
        )
        self.size = 1 + (rng.random(count) < [0.01, 0.11, 0.85][layer]).astype(int)

    def fall(self, im, seconds, wind):
        phase = seconds * np.pi / 5
        drift = self.sway * np.sin(phase + self.phase)
        if self.layer < 2:
            drift += wind
        x = np.rint(self.center + drift).astype(int) % W

        y = np.rint((self.seed + self.cycles * seconds / 20) % 1 * (H + 6) - 3).astype(
            int
        )
        d = ImageDraw.Draw(im, "RGBA")
        for i, j, s, f in zip(
            x.tolist(), y.tolist(), self.size.tolist(), self.opacity.tolist()
        ):
            if j < -1 or j >= H:
                continue
            c = (255, 251, 235) if 118 < i < 147 and 73 < j < 111 else (238, 249, 255)
            if self.layer == 2 and 104 <= i <= 122 and 116 <= j <= 134:
                f *= 0.26
            d.rectangle((i, j, i + s - 1, j + s - 1), (*c, round(255 * f)))


SEAT = (110, 132)
PALETTE = {
    "#": "#323b52",
    "s": "#504556",
    "b": "#78504b",
    "r": "#a4644e",
    "o": "#d18c59",
    "g": "#eeb37e",
    "p": "#c58374",
    "w": "#f9e6c6",
    "c": "#dfc8b2",
    "m": "#897680",
    "i": "#3c3140",
    "a": "#b59991",
}
PALETTE = {k: ImageColor.getrgb(v) for k, v in PALETTE.items()}


FUR = (
    "...#.....s...",
    "...so...gb...",
    "...bpbrboob..",
    "..srororgogb.",
    "..srobbowggb.",
    "..sroiiwwiigb",
    ".msocwwppwwbm",
    "...srocwwwb..",
    "..srobrcwcb..",
    ".srorbrocws..",
    ".brorroccwb..",
    "#rorbrscscb..",
    "sbrbsmcwscwb.",
    ".##sssmssms..",
)


def stamp(im, rows, x, y):
    for j, row in enumerate(rows):
        for i, mark in enumerate(row):
            if mark != ".":
                im.putpixel((x + i, y + j), PALETTE[mark])


def seated_cat(im):
    x, y = SEAT

    p = ImageDraw.Draw(im, "RGBA")
    p.ellipse((x - 12, y - 1, x + 5, y + 1), (79, 96, 137, 84))
    p.line((x - 8, y + 1, x + 3, y + 1), (59, 68, 103, 72))
    stamp(im, FUR, x - 5, y + 1 - len(FUR))


TIPS = (
    (".ss...", ".mc...", ".srb..", "..robs", "...sro", "....#s"),
    ("......", ".ss...", ".mc...", ".srobs", "..bsro", "...s#s"),
    ("......", "......", ".sm...", "swcobs", ".rbsro", "..s##s"),
    ("......", "......", "......", ".mmobs", "swbsro", ".ss##s"),
)
BASE = (
    "....b...",
    "..sbrrb.",
    "oborborb",
    "brbbsrs.",
    "ss##ss..",
)


def tail(im, bend):
    x, y = SEAT
    stamp(im, BASE, x - 9, y - 4)
    stamp(im, TIPS[bend], x - 13, y - 5)


PLUM = "#364358"
RIM = "#705361"
FROST = "#5c7c9a"


def branches():
    im = Image.new("RGBA", (W, H))
    p = ImageDraw.Draw(im)
    rng = Random(3421)

    def limb(nodes, snow=0):
        line = []
        for (x, y, r), (X, Y, R) in zip(nodes, nodes[1:]):
            n = max(abs(X - x), abs(Y - y))
            for i in range(n + 1):
                s = i / max(n, 1)
                line.append(
                    (round(x + (X - x) * s), round(y + (Y - y) * s), r + (R - r) * s)
                )

        def mark(x, y, r, c):
            if r <= 0:
                p.point((x, y), c)
            else:
                p.ellipse((x - r, y - r, x + r, y + r), c)

        for x, y, r in line:
            mark(x, y, int(r), DARK)
        for x, y, r in line:
            if r >= 1:
                mark(x, y - 1, round(r - 0.9), BARK)
            if r > 2:
                mark(x + int(r * 0.47), y - 1, int(r * 0.4), PLUM)
        for i, (x, y, r) in enumerate(line):
            if r > 1.4 and rng.random() < 0.62:
                p.point((x + round(r) - 1, y - 1), RIM)
            if r > 3 and rng.random() < 0.38:
                p.line((x - 2, y - 1, x - 3, y + 2), DARK)
        if snow:
            for i, (x, y, r) in enumerate(line):
                h = round(
                    snow * (0.74 + 0.32 * sin(i * 0.41) + 0.18 * cos(0.23 * i))
                    + 0.18 * r
                )
                y -= int(r)
                if i > len(line) - 3 or h < 1:
                    continue
                p.line((x, y - h, x, y), ICE)
                p.point((x, y), FROST)
                if h >= 2:
                    p.line((x, y - h, x, y - h + round(h * 0.34)), SNOW)
                    if h > 3:
                        p.point((x, y - h + 2), "#d6e4f1")
                if h > 2 and rng.random() < 0.062:
                    p.line((x, y, x, y + rng.randint(1, 3)), ICE)

    def twig(*xy):
        p.line(xy, BARK)
        if rng.random() < 0.6:
            p.point(xy[-1], PLUM)

    for xy in [
        [(19, 37), (26, 40), (33, 39), (41, 43)],
        [(30, 39), (34, 45), (39, 47)],
        [(21, 36), (33, 34), (36, 30), (43, 28)],
        [(39, 13), (44, 18), (48, 21), (49, 26)],
        [(47, 20), (51, 19), (54, 21)],
        [(32, 17), (35, 10), (33, 6), (35, 1)],
        [(22, 23), (20, 14), (24, 9), (29, 8)],
        [(71, 1), (84, 7), (94, 7), (99, 12)],
        [(84, 7), (86, 14), (85, 18)],
        [(89, 7), (94, 5), (102, 5)],
        [(61, 1), (65, 7), (71, 8), (78, 14)],
        [(70, 8), (76, 7)],
        [(172, 10), (163, 17), (154, 19), (151, 23)],
        [(164, 16), (167, 22), (166, 26)],
        [(154, 5), (148, 11), (141, 13)],
        [(148, 11), (148, 15), (145, 18)],
        [(168, 14), (172, 23), (179, 29)],
    ]:
        twig(*xy)
    limb([(9, 55, 3), (14, 42, 2), (20, 35, 1.1), (29, 35, 0.6), (43, 34, 0)], 1.7)
    limb(
        [
            (5, 53, 5),
            (10, 33, 3),
            (7, 18, 2.2),
            (12, 9, 1.4),
            (12, 0, 0.7),
            (14, -5, 0.1),
        ],
        1,
    )
    limb([(7, 20, 2), (2, 9, 0.9), (-3, 6, 0.4)], 1)
    limb([(20, 25, 2), (31, 19, 1.2), (40, 17, 0.7), (45, 10, 0)], 2)
    limb([(40, 12, 1.6), (48, 8, 1.2), (55, 8, 0.5), (65, 3, 0.2)], 1.3)
    limb(
        [
            (0, 99, 6),
            (6, 54, 5.5),
            (10, 38, 4),
            (20, 25, 3.5),
            (27, 19, 3),
            (41, 11, 2.2),
            (53, 5, 2.2),
            (59, 1, 1.6),
            (71, 1, 0.9),
            (87, -4, 0),
        ],
        3,
    )
    limb([(16, 31, 3), (17, 18, 2), (14, 9, 1), (22, -3, 0.5)], 1)
    limb(
        [
            (187, 25, 4),
            (177, 15, 3),
            (170, 12, 2.5),
            (161, 6, 1.5),
            (147, 4, 1),
            (139, -3, 0.5),
        ],
        2.6,
    )
    limb([(177, 15, 2), (175, 4, 1), (166, -3, 0.5)], 1.2)
    limb([(4, 139, 7), (5, 122, 6), (3, 97, 6), (5, 72, 5), (9, 52, 4)], 0.6)
    return im


def path():
    im = Image.new("RGBA", (W, H))
    p = ImageDraw.Draw(im)
    rng = Random(23)

    for j in range(3):
        for u in range(W):
            wave = (
                sin(u * 0.13 + j) * 1.2
                + sin(u * 0.048 - j * 1.6) * 2
                + 0.52 * sin(u * 0.36)
            )
            y = round(
                106
                + j * 6
                + wave
                + min(5, (u / 28))
                - 9 * exp(-(((u - 166) / 26) ** 2))
            )
            p.line((u, y, u, H), ["#819db7", "#90b1ca", "#7699b6"][j])
            p.line((u, y, u, y + 1), ["#c4d3dc", "#c2d9e0", "#d6e5ea"][j])
            if j == 2:
                p.line((u, y + 2, u, y + 4), "#a9c1d5")

    for v in range(119, H):
        k = max(0, (v - 124) / 60)
        axis = 115 - 45 * k - 19 * sin(k * 1.8)
        radius = 9 + 23 * k
        for u in range(W):
            if not im.getpixel((u, v))[3]:
                continue
            n = (
                sin(0.31 * u + 0.76 * v) * 0.67
                + 0.54 * cos(u * 0.13 - v * 0.39)
                + rng.uniform(-0.4, 0.4)
            )
            q = abs(axis - u) - radius - 2 * n
            tint = mix("#a7c5dc", "#446d94", k * 0.88)
            if q < 1.8:
                tint = mix(tint, "#487191", 0.24)
            if -4 < q < 1 and n < 0.43:
                tint = mix(tint, "#27466a", 0.34)
            if 3 < q < 7 and n > -0.46:
                tint = mix(tint, SNOW, 0.34)
            if q > 10:
                run = sin(v * 0.39 + u * 0.075 + 0.3 * n)
                if run > 0.53:
                    tint = mix(tint, "#e3edee", 0.28)
                if run < -0.3:
                    tint = mix(tint, "#395b85", 0.28)
            f = exp(
                -(((u - 120) / 34) ** 2)
                - ((v - 128 + 0.055 * (u - 120) + 0.82 * n) / 8.0) ** 2
            )
            tint = mix(tint, "#ffdab0", min(1, 1.36 * f) ** 0.78)
            p.point((u, v), tint)

    for j, (x, y) in enumerate(
        [
            (106, 135),
            (100, 136),
            (97, 139),
            (90, 140),
            (85, 144),
            (77, 146),
            (73, 152),
            (64, 153),
            (59, 160),
            (50, 163),
            (46, 171),
            (34, 176),
        ]
    ):
        r = 1 if j < 6 else 2
        c = mix("#6788a9", "#2d5277", j / 12)
        p.line((x - r, y + 1, x + r, y + 1), mix(ICE, SNOW, 0.48))
        p.line((x - r, y, x + r, y), c)
        p.point([(x - r, y - 1), (x + 1, y - 2), (x + r + 1, y - 1)], c)
        if r > 1:
            p.line((x - 1, y - 1, x + 1, y - 1), c)
    for i in range(130):
        x, y = rng.randrange(W), rng.randrange(122, 184)
        c = im.getpixel((x, y))
        p.line(
            (x, y, x + rng.choice([0, 0, 1, 2, 4]), y),
            mix(c, rng.choice([SNOW, BARK]), 0.19),
        )
    return im


def bench(im):
    p = ImageDraw.Draw(im)
    p.polygon(
        [(20, 138), (40, 131), (66, 128), (64, 131), (39, 139), (25, 140)], "#6489aa"
    )
    for x, y in [(29, 133), (62, 129)]:
        p.line((x, y - 15, x, y + 1), DARK, 2)
        p.line((x + 4, y - 5, x + 4, y - 2), BARK, 2)
        p.line((x + 1, y - 14, x + 1, y), "#50627b")
    for j in (0, 4):
        p.polygon(
            [(25, 118 + j), (64, 114 + j), (64, 117 + j), (25, 121 + j)], "#392c3b"
        )
        p.line((25, 119 + j, 64, 115 + j), "#805055")
        p.line((25, 118 + j, 64, 114 + j), ICE if j else SNOW)
        for x in (29, 61):
            p.point((x, 119 + j - (x - 25) // 10), DARK)
    p.polygon([(24, 129), (30, 125), (66, 121), (64, 126), (24, 131)], "#34455d")
    p.polygon([(24, 128), (30, 125), (66, 121), (61, 125)], "#c4d8e3")
    p.line((24, 128, 61, 124), SNOW)
    p.line((25, 129, 62, 125), "#785050")
    p.line((24, 117, 64, 113), SNOW)
    p.line((24, 116, 49, 114), "#e7edf2")
    p.line((54, 113, 65, 112), "#c3dae4")
    p.line((26, 134, 31, 134), ICE)
    p.line((60, 130, 64, 130), ICE)


def lamp(im):
    p = ImageDraw.Draw(im)
    x, y = 133, 88
    p.ellipse((125, 125, 136, 127), "#c2a9a7")
    p.rectangle((x - 1, y + 4, x + 1, 126), "#243146")
    p.line((x - 1, y + 6, x - 1, 123), "#856262")
    p.line((x + 1, y + 7, x + 1, 123), "#18293e")
    p.rectangle((x - 2, 119, x + 2, 125), DARK)
    p.line((x - 2, 119, x + 1, 119), "#66576a")
    p.rectangle((x - 3, 125, x + 3, 126), BARK)
    p.line((x - 4, 127, x + 3, 127), "#e8c9b9")
    p.polygon(
        [(x - 5, y - 4), (x + 5, y - 4), (x + 3, y + 4), (x - 3, y + 4)], "#3a3948"
    )
    p.rectangle((x - 3, y - 3, x + 3, y + 2), "#ffba72")
    p.rectangle((x - 2, y - 3, x + 2, y + 2), "#fff3be")
    p.line((x - 2, y - 3, x - 2, y + 2), "#d87d47")
    p.line((x + 2, y - 3, x + 2, y + 2), "#dc8953")
    p.line((x - 3, y + 4, x + 3, y + 4), DARK)
    p.polygon([(x - 6, y - 4), (x - 1, y - 9), (x + 1, y - 9), (x + 6, y - 4)], BARK)
    p.line((x - 6, y - 5, x - 1, y - 9, x + 1, y - 9, x + 6, y - 5), ICE, 2)
    p.line((x - 6, y - 6, x - 1, y - 10, x + 1, y - 10, x + 5, y - 7), SNOW)
    p.line((x, y - 10, x, y - 11), DARK)
    for j in range(-21, 22):
        for i in range(-21, 22):
            a = (i * i + j * j) ** 0.5
            f = 0.32 * exp(-((a / 7.4) ** 2)) + 0.27 * exp(-((a / 13) ** 2))
            pt = (x + i, y + j)
            r, g, b = im.getpixel(pt)[:3]
            p.point(
                pt,
                (
                    min(255, round(r + 198 * f)),
                    min(255, round(g + 90 * f)),
                    min(255, round(b + 21 * f)),
                ),
            )


def edges(im):
    rng = Random(300)
    p = ImageDraw.Draw(im)
    for start, y, scale in [
        (1, 134, 22),
        (21, 112, 11),
        (165, 115, 14),
        (178, 113, 26),
        (7, 177, 26),
    ]:
        for i in range(17):
            z = start + rng.randrange(-7, 7)
            h = rng.randint(4, scale)
            end = z + rng.randrange(-h // 2, h // 2 + 1)
            c = rng.choice([DARK, "#324c66", "#476280"])
            p.line((z, y, z, y - h // 3, end, y - h), c)
            p.line((end, y - h, end + rng.choice([1, -1]), y - h - 2), c)
            if i % 3 == 0:
                p.line((end - 1, y - h - 1, end + 1, y - h - 1), ICE)
        p.ellipse((start - 11, y - 3, start + 12, y + 2), "#94b1ca")
        p.line((start - 7, y - 3, start + 8, y - 3), "#d6e1e4")

    def rail(u):
        return round(139 + (u - 135) * 0.5)

    for u in range(135, 183, 7):
        v = rail(u)
        p.line((u, v, u, v + 16 + (u - 135) // 5), DARK, 2)
        p.line((u - 1, v + 3, u - 1, v + 15), "#527291")
    for j, c in [
        (2, "#1a2d47"),
        (1, BARK),
        (0, "#526b85"),
        (-1, "#a6bdd6"),
        (-2, "#dce6ec"),
    ]:
        p.line((135, rail(135) + j, 181, rail(181) + j), c)
    for u in (135, 170):
        v = rail(u)
        p.rectangle((u - 2, v - 2, u + 2, v + 19 + (u - 135) // 6), DARK)
        p.line((u - 2, v, u - 2, v + 17), "#506b89")
        p.line((u - 3, v - 3, u + 3, v - 3), ICE)
        p.line((u - 2, v - 4, u + 2, v - 4), SNOW)


def front():
    im = path()
    bench(im)
    edges(im)
    tree = branches()
    im.paste(tree, mask=tree)
    p = ImageDraw.Draw(im)
    p.polygon(
        [
            (0, 140),
            (7, 141),
            (14, 143),
            (21, 148),
            (32, 150),
            (36, 154),
            (21, 153),
            (17, 150),
            (0, 149),
        ],
        "#b0c9da",
    )
    p.polygon(
        [(0, 144), (10, 144), (17, 148), (27, 151), (36, 154), (26, 157), (0, 154)],
        "#5f85a5",
    )
    p.polygon(
        [(0, 147), (10, 146), (19, 151), (26, 152), (12, 152), (8, 150), (0, 151)],
        "#456587",
    )
    for x in (135, 170):
        y = 159 + round((x - 135) * 0.65)
        p.ellipse((x - 5, y - 2, x + 5, y + 1), "#7d9fba")
        p.line((x - 4, y - 2, x + 3, y - 2), "#b1ccda")
    return im


city = skyline()
bridge = span()
train = metro()
park = front()
powder = Flakes(134, layer=0)
snow = Flakes(171, layer=1)
nearby = Flakes(22, layer=2)


def export(frames, fps, seconds):
    options = argparse.ArgumentParser()
    options.add_argument("--at", type=float)
    options.add_argument("--out", type=Path)
    args = options.parse_args()
    if args.at is not None and not 0 <= args.at < seconds:
        options.error(f"Choose a time between 0 and {seconds} seconds (exclusive).")
    path = args.out or Path("preview.png" if args.at is not None else "animation.mp4")
    if path.exists():
        options.error("File exists. Choose another name with --out.")
    count = round(seconds * fps)
    if args.at is not None:
        Image.fromarray(next(frames(int(args.at * fps), 1))).save(path)
    else:
        images = frames(0, count)
        first = next(images)
        h, w, _ = first.shape
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "15",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            str(path),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as video:
            video.stdin.write(first.tobytes())
            for i, frame in enumerate(images, 1):
                video.stdin.write(frame.tobytes())
                if i % fps == 0:
                    print(f"{i}/{count}", flush=True)
        if video.returncode:
            raise SystemExit("FFmpeg failed")
    print(path)


def frames(start, count):
    for n in range(start, start + count):
        frame = winter_on_the_han(n / FPS)
        top = frame.resize((1080, 1104), Image.Resampling.NEAREST)
        yield np.asarray(top.convert("RGB"))[2:1102]


if __name__ == "__main__":
    export(frames, FPS, LOOP)
