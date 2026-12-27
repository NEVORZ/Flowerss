
import argparse
import subprocess
from functools import lru_cache
from math import sin, tau
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

FPS = 60


SECONDS = 16
SUN = 102
SHORE = 35


def hanriver(t):
    t %= SECONDS
    scene = twilight(t, SUN, SHORE)
    waves = river(t, SHORE)
    water = sunlight(waves, SUN)
    for layer, ink in zip(scene, water):
        layer[SHORE:] = ink
    willow(scene, t)
    grasses(scene, t)
    return scene


def sat(v):
    return np.clip(v, 0.0, 1.0)


def ease(v):
    k = sat(v)
    return k * k * (3.0 - 2.0 * k)


def mix(a, b, v):
    return a + (b - a) * np.asarray(v)[..., None]


def alphabet(s):
    return np.frombuffer(s.encode("ascii"), np.uint8)


def ramp(s, v):
    return alphabet(s)[(sat(v) * (len(s) - 0.001)).astype("i")]


@lru_cache(None)
def col(h):
    return np.array(tuple(bytes.fromhex(h)), dtype="f")


@lru_cache(None)
def seq(s):
    return np.stack([col(k) for k in s.split()])


def tint(s, v):
    p = seq(s)
    g = sat(v) * (len(p) - 1)
    i = np.minimum(g.astype("i"), len(p) - 2)
    return mix(p[i], p[i + 1], g - i)


def finish(ch, c):
    c[ch == 32] = 0
    return ch, np.rint(c).clip(0, 255).astype("u1")


def paper(h=120, w=180):
    return np.full((h, w), 32, "u1"), np.zeros((h, w, 3), "f")


Y, X = np.indices((120, 180), dtype="f")
rng = np.random.default_rng(339)
grain = rng.random(X.shape, dtype="f")


def twilight(t, sun, H):
    ch, c = paper()
    y, x = Y[:H], X[:H]
    a = t * tau / 16
    sy = 16.6 - 0.22 * sin(a)
    d = np.hypot(x - sun, (y - sy) * 1.66)
    g = grain[:H]
    wash = 0.12 + 0.42 * y / H + 0.4 * np.exp(-d / 32) + 0.09 * g
    silk = (
        np.sin(0.235 * x + y * 1.7 - a)
        + np.sin(0.081 * x + 2.2 * y - 2 * a)
        + 0.7 * np.sin(0.17 * x + 5 * y - a)
    )
    wash += 0.04 * silk + 0.24 * np.exp(-d / 9)
    colr = tint("091621 284459 63869b a9b9ba d79965 f6d99f fff6d5", wash)
    cores = d < 9.2
    ch[:H] = ramp("  ...:;~+ox%XW8@", wash * 0.95 + 0.12 * g)
    c[:H] = colr
    ch[:H][cores] = ramp("M88@@", g[cores])
    c[:H][cores] = tint("efbc72 ffedc2 ffffeb", (sy + 7 - y[cores]) / 10)

    h = (
        26.7
        - 7.2 * np.exp(-(((x - 149) / 19) ** 2))
        - 5 * np.exp(-(((x - 37) / 23) ** 2))
        + 0.6 * np.sin(x * 0.26)
        + 0.22 * np.sin(x * 0.63)
    )
    land = y >= h
    ch[:H][land] = ramp("~rx+=;:.", g[land])
    c[:H][land] = mix(col("244c75"), col("d48054"), np.exp(-d[land] / 19))

    def put(i, j, s, k):
        for u, v in enumerate(s):
            if 0 <= i + u < 180 and j >= 0:
                if v == " ":
                    continue
                ch[j, i + u] = ord(v)
                c[j, i + u] = col(k)

    for j, s in enumerate(
        [
            "  +  ",
            "  !  ",
            "  |  ",
            "  i  ",
            " .|. ",
            "/===\\",
            "[###]",
            " \\=/ ",
            "  H  ",
            "  H  ",
            "  H  ",
            " /H\\ ",
            "/MMM\\",
        ]
    ):
        put(
            147,
            j + 9,
            s.strip().center(5, " "),
            ["ff6047", "ffb26a"][j % 2] if j < 2 else "122333",
        )
    put(147, 15, "-:::=", "ffd184")
    p = Random(110)
    i = -1
    while i < 180:
        top = p.randrange(24 if i < 73 or i > 124 else 28, 33)
        w = p.randrange(2, 7)
        for j in range(top, 35):
            put(i, j, "|" + "H" * (w - 1), "0a182d")
            for k in range(1, w):
                if p.random() < 0.2:
                    put(i + k, j, "+", p.choice(["e48b4c", "ffe39b", "75baff"]))
        i += w + p.randrange(2)
    for i in range(180):
        q = (i - 7) % 29
        put(i, 32, "_", "9c7963" if i % 7 else "ffe8a6")
        put(i, 33, "=", "102039")
        put(i, 34, "H" if q < 3 else "-", "213049" if q < 3 else "458ba1")
    c[:H] *= 0.91
    return finish(ch, c)


def sprays():
    r = Random(134)
    b = []
    for x, run, h in [
        (-10, 9, 59),
        (1, 14, 38),
        (8, 1, 46),
        (11, 19, 63),
        (16, 9, 56),
        (24, 7, 33),
        (23, 20, 45),
        (30, 20, 48),
        (39, 18, 31),
        (43, 8, 25),
        (51, 19, 36),
        (62, 11, 22),
        (70, 13, 12),
        (158, 21, 17),
        (174, -5, 28),
        (182, -6, 36),
    ]:
        phi = r.uniform(0, tau)
        knots = []
        for j in range(-4, h):
            u = j / h
            base = x + run * (1 - (1 - u) ** 2) + 1.35 * sin(j * 0.20 + phi)
            knots.append((base, j, "/" if j > h * 0.8 else "|", 0, 0))
            if j % 3 != 0:
                continue
            for side in [1, -1]:
                if r.random() < 0.40:
                    continue
                span = r.uniform(2.7, 9.7) * (1 - u * 0.45)
                length = r.randrange(5, 13)
                for i in range(length):
                    v = i / length
                    mid = base + side * span * (v + 0.29 * sin(v * 3))
                    half = sin(v * 3.14) ** 0.65 * r.uniform(1.05, 1.85)
                    for k in range(-int(half), int(half) + 1):
                        rim = k == int(half) and side > 0
                        knots.append(
                            (
                                mid + k,
                                j + i,
                                "\\" if side > 0 else "/",
                                1 if rim else 0,
                                side * v * v,
                            )
                        )
        b.append((h, phi, knots))
    return b


willows = sprays()


def breeze(phase, x, h):
    return (
        0.93 * sin(phase * 2 - 0.022 * x - 0.7 * h)
        + 0.39 * sin(3 * phase - 0.036 * x - 1.14 * h)
        + 0.25 * sin(5 * phase - 0.089 * x - 0.73 * h)
    )


def willow(scene, t):
    ch, c = scene
    a = t * tau / 16
    for h, p, knots in willows:
        anchor = knots[0][0]
        for xx, y, k, rim, tip in knots:
            if y < 0:
                continue
            u = y / h
            bend = u**1.46 * (2.25 * breeze(a, anchor, u) + 0.87 * sin(3 * a + p - u))
            flutter = tip * (
                0.68 * sin(5 * a + p - 0.11 * y) + 0.78 * sin(2 * a - 0.15 * y)
            )
            x = round(xx + bend + flutter)
            if 0 <= x < 180:
                ch[y, x] = ord(k)
                c[y, x] = (44, 65, 72) if rim else (3, 8, 15)


def roots():
    r = Random(998)
    bank = []
    for origin, size, count in [
        (2, 16, 17),
        (17, 10, 10),
        (30, 11, 7),
        (44, 6, 8),
        (61, 6, 5),
        (79, 4, 8),
        (121, 5, 5),
        (155, 7, 7),
        (173, 10, 12),
    ]:
        for i in range(count):
            x = origin + r.uniform(-9, 10)
            length = r.uniform(0.45, 1.03) * size
            lean = r.uniform(-0.97, 1.18) * length
            bank.append((x, length, lean, r.uniform(-4, 4), r.uniform(0, tau)))
    return bank


reeds = roots()


def grasses(scene, t):
    ch, c = scene
    phase = t * tau / 16

    edge = (
        117.4
        + 0.049 * X[0]
        + 1.6 * np.sin(0.027 * X[0] - 1)
        - 0.00095 * np.maximum(X[0] - 103, 0) ** 2
    )
    edge += 0.62 * np.sin(0.19 * X[0]) + 0.44 * grain[0]
    mask = Y >= edge
    ch[mask] = 32
    c[mask] = 0
    for x0, size, lean, bow, p in reeds:
        base = round(min(121.5, edge[round(x0) % 180] + 1.7))
        h = max(3, round(size))
        last = round(x0)
        for j in range(h + 1):
            u = j / h
            bend = 1.05 * breeze(phase, x0, u) + 0.45 * sin(phase * 3 + p - 0.94 * u)
            xx = x0 + lean * u**1.55 + bow * u * (1 - u) * 2 + bend * u * u * size / 9
            x = round(xx)
            y = base - j
            sym = ord("/" if x > last else "\\" if x < last else "|")
            for k in range(min(x, last), max(x, last) + 1):
                if not (0 <= k < 180 and 0 <= y < 120):
                    continue
                if u < 0.59:
                    ch[y, max(0, k - 1) : k + 1] = sym
                    c[y, max(0, k - 1) : k + 1] = (8, 12, 15)
                ch[y, k] = sym
                light = 0.19 + 0.81 * u * u
                c[y, k] = col("a68963" if p < 1.92 else "536467") * light
            last = x


@lru_cache(None)
def spectrum(H):
    r = np.random.default_rng(416)
    x = X[H:]
    y = Y[H:] - H
    u = y / float(len(x) - 1)
    z = 61 * np.log1p(y / 28)
    scale = 1.24 - 0.47 * u
    bends = np.sin(0.074 * x + 0.116 * z) * 0.46 + 0.32 * np.sin(0.18 * x - 0.31 * z)
    surf = []
    for length, width, cycles in [
        (18, 2.7, 1),
        (10, 1.01, 2),
        (5, 0.62, 3),
        (2.05, 0.42, 5),
        (1.08, 0.21, 7),
    ]:
        arg = []
        for _ in range(2):
            n = r.normal(size=(234, 290)).astype("f")
            n = gaussian_filter(n, (width * 2, length))
            f = map_coordinates(
                n, [17 + 2 * (z + bends * 0.46), 145 + (x - 90) * scale], order=1
            )
            arg.append((f - f.mean()) / f.std())
        surf.append((arg[0], arg[1], cycles))

    for k in (3, 6):
        n = gaussian_filter(
            r.normal(size=x.shape).astype("f"), (0.19, 3.8 if k == 3 else 1.28)
        )
        m = gaussian_filter(
            r.normal(size=x.shape).astype("f"), (0.19, 3.8 if k == 3 else 1.28)
        )
        surf.append((n / n.std(), m / m.std(), k))
    return x, y, u, surf


def river(t, H):
    x, y, u, fields = spectrum(H)
    a = t * tau / 16
    waves = []
    for ca, sa, n in fields:
        phase = (
            n * a
            + 0.31 * np.sin(0.22 * y - 0.024 * x + a)
            + 0.17 * np.cos(2 * a + 0.085 * x)
        )
        waves.append(0.707 * (ca * np.cos(phase) + sa * np.sin(phase)))
    long, swale, short, facet, fine, cap, grain = waves
    moving = 0.53 * np.sin(y * 1.54 + 0.063 * x + swale * 0.66 - 3 * a + 0.16 * long)
    facet = 0.62 * facet + 0.61 * cap + 0.39 * moving
    fine = 0.66 * fine + 0.61 * grain
    tilt = (
        0.25 * long
        + 0.52 * swale
        + 0.55 * short
        + 0.35 * facet
        + 0.60 * moving
        + 0.41 * cap
    )
    return x, y, u, tilt, long, facet, fine


def sunlight(waves, sun):
    x, y, u, tilt, swell, facet, fine = waves

    offset = x - sun + 2.3 * swell + 1.8 * tilt + 2.45 * facet
    spread = 8.05 + 5.8 * u + 3.4 * np.exp(-y / 7)
    path = np.exp(-((offset / spread) ** 2))
    fringe = np.exp(-np.abs(offset) / (20 + 11 * u))
    shadow = np.exp(-y / 4) * 0.24
    value = (
        0.48
        + 0.157 * tilt
        + 0.035 * swell
        + 0.027 * fine
        + 0.09 * (1 - u)
        - 0.075 * u**3
        - shadow
    )
    slate = tint("061526 112c43 274d6b 557f9b 8eafc1 bedeeb", value)
    veil = tint("161e27 493f3c 866f57 b99a70 fce4b6", value)
    pigment = mix(slate, veil, sat(0.54 * fringe + 0.46 * path))
    letters = ramp("   ..,:~-~=++oX", value + 0.041 * facet)

    surface = 0.42 + 0.235 * tilt + 0.31 * facet + 0.24 * fine + 0.045 * swell
    flux = (path * 0.87 + 0.21 * fringe) * np.maximum(0, surface)
    sparks = (fringe**1.6) * sat(
        (0.29 * tilt + 0.56 * facet + 0.75 * fine - 0.66) * 1.38
    ) ** 2

    micro = sat((0.64 * fine + 0.52 * facet + 0.27 * tilt - 1.18) * 2.12) ** 2
    flux += 0.72 * sparks + micro * fringe * 1.35
    shoulder = gaussian_filter(sat(flux - 0.52), (0.42, 1.46))
    lit = flux + 0.48 * shoulder
    tinting = tint("b67b42 eeb05d ffda93 fff7dc ffffff", sat((lit - 0.12) * 1.22))
    pigment = mix(pigment, tinting, ease((lit - 0.03) * 2.65))
    visible = lit > 0.15
    letters[visible] = ramp("~==+xooO8MW@@", (lit[visible] - 0.15) * 1.31)
    return finish(letters, pigment)


LEVELS = (0, 12, 26, 48, 76, 106, 145, 184, 220, 240, 255)
SKY = (
    (0, 16, 40, 84, 127, 165, 205, 234, 248, 253, 255),
    (0, 14, 37, 79, 123, 159, 194, 227, 246, 252, 255),
    (0, 13, 33, 74, 118, 158, 192, 220, 242, 251, 255),
)
WATER = (
    (0, 14, 37, 76, 116, 151, 194, 225, 244, 251, 255),
    (0, 17, 45, 89, 130, 172, 208, 231, 245, 251, 255),
    (0, 16, 41, 84, 132, 175, 213, 236, 248, 253, 255),
)
GOLD = (
    (0, 14, 42, 90, 148, 190, 224, 244, 251, 254, 255),
    (0, 14, 35, 72, 109, 147, 183, 217, 242, 251, 255),
    (0, 13, 30, 58, 91, 128, 171, 211, 238, 249, 255),
)


@lru_cache(None)
def curves(palette):
    return np.array([np.interp(np.arange(256), LEVELS, p) for p in palette], "f")


def brighten(ink, shore, strength=1.0):
    base = ink.astype("f")
    red, green, blue = base.transpose(2, 0, 1)
    warm = np.clip((red - blue + 16) / 40, 0, 1)[..., None]
    channel = np.arange(3)
    target = curves(WATER)[channel, ink]
    target[:shore] = curves(SKY)[channel, ink[:shore]]
    target += warm * (curves(GOLD)[channel, ink] - target)
    return np.rint(base + strength * (target - base)).clip(0, 255).astype("u1")


def font(size, weight):
    return ImageFont.truetype(
        str(Path(__file__).with_name(f"IBMPlexMono-{weight}.ttf")), size
    )


@lru_cache(None)
def masks(w, h):
    atlas = np.zeros((128, h, w), np.uint8)
    mono = font(140, "SemiBold")
    for n in range(33, 127):
        tile = Image.new("L", (168, 216))
        g = chr(n)
        ImageDraw.Draw(tile).text(
            (84, 149), g, font=mono, anchor="ms", fill=255, stroke_width=3
        )
        x, y, r, b = tile.getbbox()
        ph = min(129, b - y)
        pw = min(90, r - x)
        top = max(6, min(140 - ph, y - 20))
        if g in ".,'-~+=*:":
            top = (144 - ph) // 2
        blank = Image.new("L", (96, 144))
        blank.paste(
            tile.crop((x, y, r, b)).resize((pw, ph), Image.Resampling.LANCZOS),
            ((96 - pw) // 2, top),
        )
        a = np.array(blank.resize((w, h), Image.Resampling.BOX), dtype="f") / 255
        atlas[n] = np.rint(255 * np.minimum(1, 1.23 * a**0.62))
    return atlas


def graded(t):
    letters, ink = hanriver(t)
    return letters, brighten(ink, SHORE)


def paint(data):
    letters, rgb = data
    assert letters.min() >= 32 and letters.max() <= 126 and rgb.dtype == np.uint8
    assert rgb.shape == (*letters.shape, 3) and not rgb[letters == 32].any()
    h, w = letters.shape
    atlas = masks(1080 // w, 1200 // h)
    tiles = atlas[letters].transpose(0, 2, 1, 3).reshape(1200, 1080)
    color = Image.fromarray(rgb).resize((1080, 1200), Image.Resampling.NEAREST)
    return Image.composite(color, Image.new("RGB", color.size), Image.fromarray(tiles))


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
        t = n / FPS
        yield np.asarray(paint(graded(t)))


if __name__ == "__main__":
    export(frames, FPS, SECONDS)
