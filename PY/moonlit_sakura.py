from __future__ import annotations

import argparse
import math
import multiprocessing
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 1080, 1920
VIDEO_SCALE = 4 / 3
FPS = 30
VIDEO_FOLDER = "video"
INTRO_SECONDS = 4.0
LOOP_SECONDS = 11.0
BACKGROUND = (0, 0, 0)
SEED = 23
VIEW_WIDTH = 1.0
WORKERS = max(1, min(6, (os.cpu_count() or 2) - 2))

PETAL_COUNT = 5
GLOW_INTENSITY = 1.0

MOON_TIMES = (0.0, 1.5)
LOWER_STEM_TIMES = (0.1, 1.1)
BRANCH_TIMES = (0.8, 2.1)
WRAP_TIMES = (1.2, 2.5)
LEAF_TIMES = (2.0, 2.8)
BLOOM_TIMES = (1.4, 2.7, 1.2)
BOW_TIMES = (2.5, 3.3)
TAIL_TIMES = (2.8, 3.7)
PETAL_TIMES = (1.4, 2.4)
SPARKLE_TIMES = (1.9, 3.6)
GROW_LIGHT = 1.5
BLOOM_FLASH = 1.7

FRAME_WIDTH, FRAME_HEIGHT = 413.0, 734.0
SPRITE_DETAIL = 1.6
SUPERSAMPLE = 2
MESH_DETAIL = 4.2
MESH_FLOOR = 0.62

CHAR_SIZE = 6.75
LINE_HEIGHT = 0.90
BOLD = True
CELL_SAMPLES = (3, 5)
CELL_FILL = 0.66
BRIGHTNESS = 1.38
SHARPNESS = 0.75
GLOW_TINT = 0.35
EDGE_CONTRAST, EDGE_SHARE = 0.10, 0.34
EDGE_FILL = 0.35
EDGE_LIGHT = 1.10
DARKEST_LETTER = 0.035
FONT_NAMES = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"
HUD_SIZE, HUD_MARGIN = 26, 56
USERNAME = "diamondart.dev"
HUD_COLOR = (225, 225, 230)
HUD_DIM = (128, 112, 120)

KNOT = (265.0, 516.0)
BOUQUET_CENTER = (205.0, 335.0)
FLOWER_RADIUS = 30.0
BACK_DIM = 0.42
FLOWERS = (
    (222, 285, 0.92, 0.10, -0.60, 0.34, -1),
    (138, 290, 0.84, -0.30, -0.10, 0.34, -1),
    (204, 328, 0.88, 0.10, 0.10, 0.34, -1),
    (262, 338, 0.92, 0.30, 0.35, 0.36, -1),
    (292, 380, 0.82, 0.70, 0.30, 0.46, -1),
    (150, 384, 0.86, -0.10, 0.60, 0.40, -1),
    (200, 252, 0.94, 0.15, -0.55, 0.34, 0),
    (120, 318, 0.96, -0.55, 0.10, 0.34, 0),
    (302, 330, 0.86, 0.35, -0.45, 0.38, 0),
    (198, 291, 0.92, 0.10, -0.25, 0.30, 0),
    (141, 352, 0.92, -0.25, 0.45, 0.32, 0),
    (158, 243, 0.98, -0.12, -0.50, 0.34, 0),
    (119, 271, 1.00, -0.60, -0.30, 0.32, 0),
    (322, 322, 0.74, 1.05, -0.35, 0.60, 0),
    (237, 257, 1.00, 0.30, -0.45, 0.28, 0),
    (310, 357, 0.86, 0.70, 0.15, 0.36, 0),
    (108, 369, 0.94, -0.65, 0.15, 0.40, 0),
    (274, 299, 1.00, 0.50, -0.20, 0.30, 0),
    (272, 383, 0.94, 0.25, 0.65, 0.36, 0),
    (170, 350, 0.98, -0.10, 0.20, 0.26, 0),
    (163, 305, 1.00, -0.25, -0.12, 0.24, 0),
    (235, 314, 1.04, 0.12, 0.00, 0.22, 0),
    (222, 357, 1.00, 0.08, 0.28, 0.24, 0),
    (89, 411, 0.90, -1.00, 0.25, 0.50, 1),
    (180, 414, 0.96, 0.15, 0.80, 0.40, 1),
    (127, 412, 0.96, -0.30, 0.40, 0.30, 1),
)
PETAL_MESH = (290, 220)
NOTCH_DEPTH = 0.15
VEIN_DEPTH = 0.50
STAMENS = 20
LIGHT = (-0.46, -0.74, 0.49)

LEAVES = (
    ((104, 300), (84, 290), (54, 291), 5.4),
    ((104, 298), (86, 282), (67, 285), 4.4),
    ((106, 300), (84, 304), (76, 331), 5.0),
    ((160, 285), (150, 268), (133, 264), 5.0),
    ((258, 290), (268, 272), (262, 250), 5.4),
    ((178, 275), (166, 268), (160, 255), 4.0),
    ((292, 318), (302, 304), (318, 301), 4.2),
    ((206, 396), (196, 380), (203, 360), 6.0),
    ((250, 400), (246, 372), (256, 340), 6.0),
)
LOWER_STEMS = (
    ((262, 515), (279, 590), (281, 679), 2.6),
    ((264, 515), (286, 566), (312, 629), 2.2),
    ((267, 515), (282, 560), (300, 611), 1.9),
    ((261, 515), (272, 565), (290, 640), 1.8),
    ((268, 515), (276, 540), (292, 588), 1.6),
)

WRAP_FRONT = (((255, 517), (275, 517)), ((203, 500), (300, 478)),
              ((135, 438), (176, 436), (222, 402), (268, 407), (312, 391)), 0.23)
WRAP_BACK = (((256, 517), (274, 517)), ((208, 490), (301, 474)),
             ((141, 434), (186, 404), (236, 392), (284, 378), (311, 392)), 0.15)
WRAP_SKIRT = (((257, 515), (274, 515)), ((258, 535), (284, 535)),
              ((262, 566), (272, 580), (281, 573), (290, 584), (297, 572)), 0.20)
WRAP_CREASES = (
    (0.86, 1.10, 0.12, 0.45),
    (0.66, -1.30, 0.36, 0.62),
    (0.60, 1.40, 0.52, 0.80),
    (0.80, -0.90, 0.62, 0.94),
    (0.72, 1.60, 0.24, 0.46),
)

BOW_LOOPS = (
    (((0, 0), (14, -11), (34, -11), (50, -3), (43, 7), (22, 5), (0, 2)), 7.0, (0.60, 0.80), 0.35),
    (((0, 0), (-14, -8), (-32, 3), (-43, 19), (-33, 25), (-16, 13), (0, 3)), 6.6, (0.90, 0.44), 1.2),
)
BOW_TAILS = (
    (((0, 2), (-12, 18), (-30, 34), (-27, 58), (-37, 84)), 5.4, 0.4),
    (((0, 3), (-5, 26), (3, 52), (-4, 78), (2, 103)), 5.0, 2.0),
    (((2, 2), (20, 14), (42, 24), (45, 46), (59, 78)), 5.2, 3.4),
)

SWAY = 5.5
FLOWER_BOB = 1.1
FLOWER_TURN = 3.0
RIBBON_SWAY = 5.0
LIGHT_BREATH = 0.28

MOON_CENTER, MOON_RADIUS = (140.0, 262.0), 92.0
MOON_LIGHT, MOON_HALO, MOON_RISE = 0.39, 0.15, 16.0
GUST_TIMES = (0.00, 0.13, 0.32, 0.62)
GUST_LEAN, GUST_FLUTTER = 10.0, 0.16
STORM_PETALS = 64
STORM_START = (-0.13, 0.34)
STORM_SECONDS = (2.4, 4.2)
SPARKLES, AIR_SPARKLES = 64, 26
SPARKLE_REACH = (6.0, 17.0)
SPARKLE_WIDTH = 0.62
SPARKLE_RATE = (3, 7)
SPARKLE_LIGHT = 2.6
SPARKLE_SHARPNESS = 7.0

PETAL_PATHS = (
    (((436, 190), (386, 300), (384, 440), (322, 560), (236, 668), (170, 790)), 2, 27.0, (0.2, 1.3), 1.0, (2, 1, 3)),
    (((92, 408), (64, 470), (46, 560), (34, 630), (2, 700), (-40, 760)), 2, 21.0, (0.6, 0.9), 0.62, (1, 2, 2)),
    (((318, 322), (352, 319), (372, 380), (366, 470), (396, 560), (440, 640)), 1, 20.0, (0.3, 0.5), 0.85, (1, 1, 1)),
)
FALLING_SLIM = 0.66
PETAL_PATH_START = (0.335, 0.28, 0.16)
PETAL_PATH_HIDDEN = (0.0, 0.12, 0.25)
DUST_COUNT = 240
DUST_SIZE = (0.45, 1.7)

PETAL_DEEP = (148, 88, 100)
PETAL_BODY = (218, 160, 164)
PETAL_PALE = (250, 208, 202)
PETAL_SHADE = (142, 108, 122)
PETAL_VEIN = (150, 74, 92)
RIM_WARM = (255, 214, 190)
RIM_PALE = (255, 228, 225)
CENTER_DARK = (74, 28, 36)
CENTER_LIGHT = (98, 42, 50)
ANTHER_LIGHT = (176, 96, 84)
BRANCH_DARK = (62, 39, 35)
BRANCH_LIGHT = (112, 78, 72)
LEAF_DARK = (74, 66, 56)
LEAF_LIGHT = (156, 108, 88)
WRAP_SHADE = (158, 139, 147)
WRAP_PALE = (243, 229, 245)
WRAP_SHINE = (255, 246, 248)
RIBBON_DARK = (46, 35, 74)
RIBBON_BODY = (75, 59, 110)
RIBBON_LIGHT = (110, 90, 158)
RIBBON_SHINE = (196, 168, 238)
MOON_PALE = (255, 212, 198)
MOON_SEA = (158, 104, 124)
HALO_COLOR = (226, 150, 160)
GROW_COLOR = (255, 206, 196)
SPARKLE_COLOR = (255, 238, 234)
DUST_COLORS = ((255, 209, 220), (255, 240, 245), (255, 206, 160))

BLOOM_SCALE = 4
BLOOM_RADII = (2, 6, 18)
BLOOM_GAINS = (0.32, 0.28, 0.19)
BLOOM_THRESHOLD = 0.30
BLOOM_TINT = (1.0, 0.72, 0.66)

NONE_M, PETAL_M, POLLEN_M, BRANCH_M, LEAF_M, WRAP_M, RIBBON_M, MOON_M, SPARK_M = range(9)
WORDS = {
    PETAL_M: "sakurapetalbloompink",
    POLLEN_M: "*.:o",
    BRANCH_M: "branchstem",
    LEAF_M: "leaf",
    RIBBON_M: "ribbonbowtie",
    MOON_M: "moonlight",
    SPARK_M: "*+\u00b7",
}
WRAP_STROKES = "\\|/"
EDGE_CHARS = "/\\|_-=()[]<>^v~'`\",.:;+*LJTYV7rjilcoxzbdpq"
LUMA = np.array([0.30, 0.59, 0.11], np.float32)

TAU = 2 * math.pi


def tone(color) -> np.ndarray:
    return np.array(color, np.float32) / 255.0


def smoothstep(low, high, value):
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(first, second, amount) -> np.ndarray:
    amount = np.asarray(amount, np.float32)
    return first + (second - first) * amount[..., None]


def unit(vector) -> np.ndarray:
    vector = np.asarray(vector, np.float32)
    return vector / np.linalg.norm(vector)


def steps(count: int, detail: float) -> int:
    return round(count * max(MESH_FLOOR, detail / MESH_DETAIL))


def progress(times, seconds: float) -> float:
    return float(np.clip((seconds - times[0]) / (times[1] - times[0]), 0.0, 1.0))


def growing(distance, amount: float):
    if amount >= 1.0:
        return None
    edge = 1.16 * amount

    def veil(x, y):
        far = distance(x, y)
        return smoothstep(edge, edge - 0.12, far), GROW_LIGHT * np.exp(-((far - edge + 0.07) / 0.05) ** 2)
    return veil


def curve(points, t: np.ndarray) -> np.ndarray:
    points = np.asarray(points, np.float32)
    padded = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    place = np.clip(t, 0.0, 1.0) * (len(points) - 1)
    index = np.minimum(place.astype(np.int64), len(points) - 2)
    f = (place - index)[..., None]
    a, b, c, d = (padded[index + k] for k in range(4))
    return 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)


def bezier(start, control, end, t: np.ndarray) -> np.ndarray:
    start, control, end = (np.asarray(p, np.float32) for p in (start, control, end))
    t = t[..., None]
    return (1 - t) ** 2 * start + 2 * t * (1 - t) * control + t ** 2 * end


def sideways(line: np.ndarray) -> np.ndarray:
    along = np.gradient(line, axis=0)
    side = np.stack([-along[:, 1], along[:, 0]], -1)
    return side / np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)


def surface_normals(position: np.ndarray) -> np.ndarray:
    normal = np.cross(np.gradient(position, axis=0), np.gradient(position, axis=1))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    return normal * np.where(normal[..., 2:] < 0, -1.0, 1.0)


def box_blur(image: np.ndarray, radius: int, axis: int) -> np.ndarray:
    pad = [(0, 0)] * image.ndim
    pad[axis] = (radius + 1, radius)
    total = np.cumsum(np.pad(image, pad), axis=axis, dtype=np.float32)
    size, width = image.shape[axis], 2 * radius + 1
    high = np.take(total, np.arange(width, width + size), axis=axis)
    return ((high - np.take(total, np.arange(size), axis=axis)) / width).astype(np.float32)


def soft_blur(image: np.ndarray, radius: int) -> np.ndarray:
    for _ in range(3):
        image = box_blur(box_blur(image, radius, 0), radius, 1)
    return image


class Sprite:
    def __init__(self, image: np.ndarray, kind: np.ndarray, low, detail: float):
        self.height, self.width = kind.shape
        self.image = image.reshape(-1, 7)
        self.kind = kind.reshape(-1)
        solid = self.image[:, 6] > 0
        self.seen = solid.copy()
        self.seen[:-self.width - 1] |= solid[self.width + 1:]
        self.low = np.asarray(low, np.float32)
        self.high = self.low + np.array([self.width, self.height]) / detail
        self.detail = detail


class Parts:
    def __init__(self):
        self.items = []

    def add(self, position, color, shine, kind: int, alpha=1.0) -> None:
        position = np.asarray(position, np.float32)
        shape = position.shape[:-1]
        layer = np.empty((*shape, 7), np.float32)
        opacity = np.broadcast_to(np.asarray(alpha, np.float32), shape)
        layer[..., :3] = np.broadcast_to(color, (*shape, 3)) * opacity[..., None]
        layer[..., 3:6] = np.broadcast_to(shine, (*shape, 3))
        layer[..., 6] = opacity
        self.items.append((position.reshape(-1, 3), layer.reshape(-1, 7), np.full(position.size // 3, kind, np.uint8)))

    def sprite(self, detail: float, shadow: float = 0.0) -> Sprite:
        position, layer, kind = (np.concatenate(part) for part in zip(*self.items))
        pad = 4.0 + 8.0 * (shadow > 0)
        low = np.floor(position[:, :2].min(axis=0) - pad)
        size = np.ceil((position[:, :2].max(axis=0) + pad - low) * detail).astype(np.int64)
        fine = size * SUPERSAMPLE
        cell = ((position[:, :2] - low) * detail * SUPERSAMPLE).astype(np.int64)
        flat = cell[:, 1] * fine[0] + cell[:, 0]
        top = np.full(fine[0] * fine[1], -1, np.int64)
        order = np.argsort(position[:, 2], kind="stable")
        top[flat[order]] = order
        filled = np.flatnonzero(top >= 0)
        image = np.zeros((fine[0] * fine[1], 7), np.float32)
        image[filled] = layer[top[filled]]
        kinds = np.zeros(fine[0] * fine[1], np.uint8)
        kinds[filled] = kind[top[filled]]
        image = image.reshape(size[1], SUPERSAMPLE, size[0], SUPERSAMPLE, 7).mean(axis=(1, 3))
        kinds = kinds.reshape(size[1], SUPERSAMPLE, size[0], SUPERSAMPLE).max(axis=(1, 3))
        if shadow:
            dark = soft_blur(image[..., 6], max(1, round(2.2 * detail))) * shadow
            image[..., 6] += (1 - image[..., 6]) * dark
        return Sprite(image, kinds, low, detail)


def petal_shape(u: np.ndarray, v: np.ndarray, cup: float, wave) -> np.ndarray:
    width = 0.75 * u ** 0.80 * (1.0 - 0.48 * u ** 3.8)
    notch = NOTCH_DEPTH * np.exp(-(v / 0.24) ** 2) * u ** 7
    along = u * (1.0 - (0.12 * v ** 2 + 0.22 * v ** 4) * u ** 2) - notch
    along = along + 0.014 * np.sin(8 * v + wave[0]) * u ** 8
    across = v * width * (1.0 + 0.025 * np.sin(13 * u + wave[1]))
    height = cup * u ** 1.7 + 0.09 * v ** 2 * u + 0.045 * v * u
    height = height + 0.035 * np.sin(5.5 * v + wave[2]) * u ** 2 - 0.07 * smoothstep(0.75, 1.0, u)
    return np.stack([along, across, height], axis=-1).astype(np.float32)


def petal_tint(u: np.ndarray, v: np.ndarray, light: np.ndarray, wave) -> np.ndarray:
    color = mix(tone(PETAL_DEEP), tone(PETAL_BODY), smoothstep(0.10, 0.52, u))
    color = mix(color, tone(PETAL_PALE), 0.75 * smoothstep(0.50, 1.0, u))
    fan = np.abs(np.sin(math.pi * (3.5 * v + 0.35 * np.sin(5 * u + wave[0]) * v)))
    vein = np.exp(-(fan / 0.24) ** 2) * smoothstep(0.08, 0.25, u) * smoothstep(1.0, 0.55, u)
    color = mix(color, tone(PETAL_VEIN), VEIN_DEPTH * vein)
    cool = color * (tone(PETAL_SHADE) / tone(PETAL_BODY)) * 0.86
    return mix(cool, color * 1.04, np.clip(light, 0, 1)) * (0.60 + 0.46 * np.clip(light, 0, 1.15))[..., None]


def petal_edge(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.maximum(smoothstep(0.925, 0.99, u), smoothstep(0.90, 0.985, np.abs(v)) * smoothstep(0.25, 0.6, u))


def facing(x: float, y: float, spin: float) -> np.ndarray:
    normal = unit((x, y, 1.0))
    side = unit(np.cross((0.0, 1.0, 0.0), normal))
    up = np.cross(normal, side)
    c, s = math.cos(spin), math.sin(spin)
    turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], np.float32)
    return turn @ np.stack([side, up, normal]).astype(np.float32)


def sun_level(x: float, y: float) -> float:
    dx, dy = x - BOUQUET_CENTER[0], y - BOUQUET_CENTER[1]
    return float(np.clip(0.56 - 0.0016 * dx - 0.0046 * dy, 0.12, 1.0))


def build_flower(spec, rng: np.random.Generator, detail: float, bloom: float = 1.0) -> Sprite:
    x, y, size, tilt_x, tilt_y, cup, _ = spec
    closed = 1.0 - bloom
    density = detail if closed == 0 else 0.80 * detail * (0.40 + 0.60 * bloom)
    rows, columns = (steps(n, detail) if closed == 0 else round(n * density / MESH_DETAIL) for n in PETAL_MESH)
    radius, sun = FLOWER_RADIUS * size * (0.22 + 0.78 * bloom), sun_level(x, y) * (BACK_DIM if spec[6] < 0 else 1.0)
    matrix = facing(tilt_x, tilt_y, rng.uniform(0, TAU))
    parts = Parts()
    u, v = np.meshgrid(np.linspace(0.03, 1, rows, dtype=np.float32),
                       np.linspace(-1, 1, columns, dtype=np.float32), indexing="ij")
    toward = unit(LIGHT[:2])
    raised = 1.25 * closed
    fold = np.array([[math.cos(raised), 0, math.sin(raised)], [0, 1 - 0.50 * closed, 0],
                     [-math.sin(raised), 0, math.cos(raised)]], np.float32)
    for number in range(5):
        wave = rng.uniform(0, TAU, 3)
        angle = TAU * number / 5 + rng.normal(0, 0.05) - 0.9 * closed
        local = petal_shape(u, v, cup + rng.normal(0, 0.035), wave)
        c, s = math.cos(angle), math.sin(angle)
        around = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], np.float32)
        place = local @ fold @ around @ matrix * np.float32(rng.uniform(0.95, 1.04))
        normal = surface_normals(place)
        lean = place[..., 0] * toward[0] + place[..., 1] * toward[1]
        light = 0.60 * sun + 0.46 * lean + 0.42 * np.clip(normal @ unit(LIGHT), 0, 1) - 0.06
        light = light - 0.42 * smoothstep(0.35, 1.0, np.abs(v)) * smoothstep(0.95, 0.45, u)
        color = petal_tint(u, v, light, wave)
        core = smoothstep(0.25, 0.08, u + 0.06 * np.sin(17 * v + wave[1]))
        color = mix(color, tone(CENTER_LIGHT), 0.85 * core)
        edge = petal_edge(u, v)
        color = mix(color, tone(PETAL_PALE) * (0.62 + 0.38 * sun), 0.45 * edge)
        catch = smoothstep(-0.15, 0.85, lean) * (0.12 + 0.88 * sun ** 1.3)
        wash = 0.16 * smoothstep(0.35, 1.0, u) * catch
        shine = tone(RIM_WARM) * wash[..., None] + tone(RIM_PALE) * (0.62 * edge * catch)[..., None]
        parts.add(place * radius, color, shine, PETAL_M)
    if bloom > 0.3:
        add_stamens(parts, rng, matrix, radius * bloom, sun)
    return parts.sprite(detail, shadow=0.55 * bloom)


def add_stamens(parts: Parts, rng: np.random.Generator, matrix: np.ndarray, radius: float, sun: float) -> None:
    angle = TAU * (np.arange(STAMENS) + rng.uniform(-0.35, 0.35, STAMENS)) / STAMENS
    s = np.linspace(0, 1, 100)[:, None]
    out = rng.uniform(0.18, 0.40, STAMENS) * s
    rise = np.broadcast_to(0.05 + 0.24 * s * (1 - 0.35 * s), out.shape)
    line = np.stack([np.cos(angle) * out, np.sin(angle) * out, rise], -1).astype(np.float32) @ matrix * radius
    turn = np.linspace(0, TAU, 28, endpoint=False)
    circle = np.stack([np.cos(turn), np.sin(turn), 0 * turn], -1)
    disc = np.concatenate([r * circle for r in np.linspace(0, 1, 9)])
    parts.add(line[:, :, None] + 0.24 * disc[::5], tone(CENTER_LIGHT) * (0.75 + 0.35 * sun), 0.0, POLLEN_M)
    tips = line[-1][:, None] + rng.uniform(0.55, 0.85, (STAMENS, 1, 1)) * disc + (0, 0, 1)
    lit = np.broadcast_to(smoothstep(0.1, 1.0, -(disc[:, 0] + disc[:, 1])), tips.shape[:2])
    parts.add(tips, mix(tone(CENTER_DARK), tone(ANTHER_LIGHT), 0.75 * lit), 0.0, POLLEN_M)


def add_strip(parts: Parts, line: np.ndarray, width: np.ndarray, depth: float, shine, rows: int = 50) -> None:
    side = sideways(line)
    v = np.linspace(-1, 1, rows, dtype=np.float32)
    flat = line[:, None] + side[:, None] * (width[:, None] * v)[..., None]
    toward = side @ unit(LIGHT[:2])
    lit = np.clip(0.42 + 0.55 * toward[:, None] * v, 0, 1) * np.sqrt(np.clip(1 - 0.75 * v ** 2, 0, 1))
    glint = smoothstep(0.50, 0.9, toward[:, None] * v) * np.asarray(shine)[:, None]
    place = np.concatenate([flat, np.full((*flat.shape[:2], 1), depth)], -1)
    parts.add(place, mix(tone(BRANCH_DARK), tone(BRANCH_LIGHT), lit), tone(RIM_WARM) * glint[..., None], BRANCH_M)


def build_branches(detail: float) -> Sprite:
    parts = Parts()
    t = np.linspace(0, 1, steps(3200, detail))
    for number, (x, y, *_) in enumerate(FLOWERS):
        start = (KNOT[0] - 6 + 12 * (number * 0.618 % 1), KNOT[1])
        control = (236 + 0.22 * (x - 205) + 7 * math.sin(number * 2.4), 428 + 0.12 * (y - 335))
        add_strip(parts, bezier(start, control, (x, y), t), 1.35 - 0.45 * t, number * 0.1, 0.18 * t)
    return parts.sprite(detail)


def build_lower_stems(detail: float) -> Sprite:
    parts = Parts()
    t = np.linspace(0, 1, steps(2400, detail))
    for number, (start, control, end, width) in enumerate(LOWER_STEMS):
        line = bezier(start, control, end, t)
        line[:, 0] += 2.0 * np.sin(6 * t + 2.1 * number) * t
        knots = sum(np.exp(-((t - k) / 0.012) ** 2) for k in (0.38 + 0.05 * number, 0.71 - 0.04 * number))
        add_strip(parts, line, width * (1 - 0.18 * t) * (1 + 0.28 * knots), -number * 0.2, 0.16 * smoothstep(0.2, 0.6, t),
                  steps(80, detail))
    return parts.sprite(detail, shadow=0.4)


def build_leaf(spec, detail: float) -> Sprite:
    start, control, end, width = spec
    parts = Parts()
    t = np.linspace(0, 1, steps(800, detail))
    v = np.linspace(-1, 1, steps(180, detail))
    line = bezier(start, control, end, t) - np.asarray(start, np.float32)
    side = sideways(line)
    shape = width * np.sin(math.pi * t ** 0.8) ** 0.85 * (1 - 0.35 * t)
    flat = line[:, None] + side[:, None] * (shape[:, None] * v)[..., None]
    branching = np.sin(math.pi * (9 * t[:, None] - 2.4 * np.abs(v)))
    vein = np.exp(-(v / 0.07) ** 2) + 0.45 * np.exp(-(branching / 0.22) ** 2)
    sun = sun_level(*end)
    half = np.sign(v) * (side @ unit(LIGHT[:2]))[:, None]
    lit = np.clip(0.15 + 0.35 * sun + 0.30 * half + 0.24 * vein, 0, 1)
    edge = smoothstep(0.84, 0.97, np.abs(v)) * smoothstep(0.1, 0.5, t)[:, None]
    place = np.concatenate([flat, np.zeros((*flat.shape[:2], 1))], -1)
    parts.add(place, mix(tone(LEAF_DARK), tone(LEAF_LIGHT), lit), tone(RIM_WARM) * (0.42 * sun * edge)[..., None], LEAF_M)
    return parts.sprite(detail, shadow=0.35)


def folds(a: np.ndarray, t: np.ndarray, rng: np.random.Generator, count: int, sharp: float) -> np.ndarray:
    total = np.zeros(a.shape, np.float32)
    for place in (np.arange(count) + rng.uniform(0.15, 0.85, count)) / count:
        bend, drift = rng.normal(0, 0.035), rng.normal(0, 0.03)
        begin, end = rng.uniform(0.0, 0.30), rng.uniform(0.55, 1.15)
        power, width = rng.uniform(0.25, 1.0), sharp * rng.uniform(0.6, 1.6)
        near = np.flatnonzero(np.abs(a[0] - place) < abs(bend) + abs(drift) + 3 * width)
        if not len(near):
            continue
        strip = slice(near[0], near[-1] + 1)
        high = t[:, :1]
        line = a[:, strip] - place - bend * np.sin(math.pi * high) - drift * high ** 2
        fade = power * smoothstep(begin - 0.12, begin + 0.12, high) * smoothstep(end, end - 0.3, high)
        total[:, strip] += fade * np.exp(-(line / width) ** 2)
    return total


def build_wrap(spec, rng: np.random.Generator, detail: float) -> Sprite:
    neck, control, rim, body = spec
    reach = math.dist(rim[0], rim[-1]) / math.dist(WRAP_FRONT[2][0], WRAP_FRONT[2][-1])
    share = max(0.4, min(1.0, reach))
    t, a = np.meshgrid(np.linspace(0, 1, steps(round(1500 * share), detail), dtype=np.float32),
                       np.linspace(0, 1, steps(round(1900 * share), detail), dtype=np.float32), indexing="ij")
    start, middle = (mix(np.array(pair[0], np.float32), np.array(pair[1], np.float32), a) for pair in (neck, control))
    end = curve(rim, a)
    end[..., 1] += 2.2 * np.sin(TAU * 2.6 * a + 0.7) * np.sin(math.pi * a)
    place = bezier(start, middle, end, t)
    wide = np.minimum(folds(a, t, rng, 9, 0.030), 1.3)
    thin = np.minimum(folds(a, t, rng, 24, 0.0045), 1.0)
    glint = np.minimum(folds(a, t, rng, 13, 0.0085), 1.0) * (0.5 + 0.5 * np.sin(TAU * (2.3 * t + 5 * a))) ** 3
    soft = 0.5 + 0.5 * np.sin(TAU * (3.2 * a + 0.35 * t) + 1.3 * np.sin(TAU * 1.7 * a + 2 * t))
    crease = 0.0
    for low, rise, left, right in WRAP_CREASES:
        line = t - low - rise * (a - 0.5) - 0.015 * np.sin(14 * a + low * 40)
        crease += np.exp(-(line / 0.005) ** 2) * smoothstep(0.0, 0.1, a - left) * smoothstep(0.0, 0.1, right - a)
    thin = np.minimum(thin + 0.55 * crease, 1.0)
    border = np.exp(-((1 - t) / 0.0075) ** 2) + np.exp(-(np.minimum(a, 1 - a) / 0.0055) ** 2) * smoothstep(0.08, 0.3, t)
    border = np.minimum(border, 1.0)
    roll = np.exp(-((1 - t - 0.035) / 0.014) ** 2) * (0.4 + 0.6 * soft)
    alpha = body * (0.55 + 0.75 * soft) + 0.16 * wide + 0.22 * thin + 0.16 * smoothstep(0.35, 0.0, t)
    alpha = np.clip(alpha + 0.40 * border + 0.12 * roll, 0, 0.86)
    pale = np.clip(0.10 + 0.42 * wide + 0.45 * thin + 0.4 * border, 0, 1)
    color = mix(tone(WRAP_SHADE) * 0.62, tone(WRAP_PALE) * 0.92, pale)
    spark = 0.30 * thin ** 1.4 + 0.62 * glint + 0.60 * border + 0.12 * roll
    shine = tone(WRAP_SHINE) * spark[..., None] + tone(RIM_WARM) * (0.07 * wide)[..., None]
    parts = Parts()
    place = np.concatenate([place, np.zeros((*t.shape, 1), np.float32)], -1)
    parts.add(place, color, shine * (0.5 + 2.2 * body), WRAP_M, alpha)
    return parts.sprite(detail)


def add_ribbon(parts: Parts, spine, side, width, depth, shade, rng: np.random.Generator, rows: int, forked: bool = False) -> None:
    v = np.linspace(-1, 1, rows, dtype=np.float32)
    flat = spine[:, None] + side[:, None] * (width[:, None] * v)[..., None]
    silk = 0.5 + 0.5 * np.sin(TAU * 3.5 * v + rng.uniform(0, TAU))
    thread = np.exp(-(np.sin(math.pi * 3.0 * (v + 1)) / 0.20) ** 2) * (np.abs(v) < 0.9)
    edge = smoothstep(0.84, 0.95, np.abs(v))
    shade = np.clip(shade, 0, 1)[:, None]
    lit = np.clip(shade * (0.66 + 0.42 * silk), 0, 1)
    color = mix(tone(RIBBON_DARK) * 0.6, tone(RIBBON_BODY), smoothstep(0.08, 0.62, lit))
    color = mix(color, tone(RIBBON_LIGHT), smoothstep(0.45, 1.0, lit))
    shine = tone(RIBBON_SHINE) * ((0.16 + 0.42 * shade) * edge + 0.40 * shade ** 2 * thread + 0.26 * shade ** 4)[..., None]
    height = np.broadcast_to(np.asarray(depth, np.float32).reshape(-1, 1, 1), (*flat.shape[:2], 1))
    place = np.concatenate([flat, height], -1)
    if forked:
        along = np.linspace(0, 1, len(spine))[:, None]
        keep = along < 0.985 - 0.075 * (1 - np.abs(v))
        place, color, shine = place[keep], color[keep], shine[keep]
    parts.add(place, color, shine, RIBBON_M)


def build_bow(rng: np.random.Generator, detail: float) -> Sprite:
    parts = Parts()
    s = np.linspace(0, 1, steps(1500, detail))
    rows = steps(260, detail)
    for points, width, axis, offset in BOW_LOOPS:
        side = np.broadcast_to(unit(axis), (len(s), 2))
        size = width * (0.38 + 0.62 * np.sin(math.pi * s) ** 0.6)
        front = smoothstep(0.42, 0.58, s)
        shade = 0.34 + 0.50 * np.sin(math.pi * (1.7 * s + 0.1)) ** 2 - 0.18 * front + 0.12 * np.sin(9 * s + offset)
        shade = shade * smoothstep(0.0, 0.16, np.minimum(s, 1 - s) + 0.03)
        add_ribbon(parts, curve(points, s), side, size, 1.0 + 1.5 * (1 - front), shade, rng, rows)
    knot = np.stack([1.5 * np.sin(5 * s), -7 + 15 * s], -1)
    across = np.stack([np.ones_like(s), np.full_like(s, 0.18)], -1)
    bulge = np.sin(math.pi * s)
    add_ribbon(parts, knot, across, 5.8 - 1.4 * bulge, 5.0, 0.28 + 0.55 * bulge ** 2, rng, rows)
    return parts.sprite(detail, shadow=0.45)


def build_tail(points, width: float, rng: np.random.Generator, detail: float) -> Sprite:
    parts = Parts()
    s = np.linspace(0, 1, steps(1500, detail))
    spine = curve(points, s)
    twist = np.cos(TAU * 1.15 * s + 0.6)
    size = width * (0.72 + 0.28 * twist) * smoothstep(-0.12, 0.2, s)
    shade = 0.16 + 0.62 * (0.5 + 0.5 * np.cos(TAU * 1.15 * s + 3.4)) ** 1.5 + 0.10 * s
    add_ribbon(parts, spine, sideways(spine), size, 0.0, shade, rng, steps(200, detail), forked=True)
    return parts.sprite(detail, shadow=0.35)


def build_moon(rng: np.random.Generator, detail: float) -> Sprite:
    size = math.ceil(2 * (MOON_RADIUS + 3) * detail)
    axis = (np.arange(size, dtype=np.float32) + 0.5) / detail - MOON_RADIUS - 3
    x, y = axis[None] / MOON_RADIUS, axis[:, None] / MOON_RADIUS
    far = np.sqrt(x ** 2 + y ** 2)
    depth = np.sqrt(np.clip(1 - far ** 2, 0, 1))
    u, v = x / (0.55 + 0.45 * depth), y / (0.55 + 0.45 * depth)
    sea = np.zeros_like(far)
    for frequency, weight in ((1.6, 1.0), (3.1, 0.6), (6.3, 0.34), (12.7, 0.20), (25.0, 0.10)):
        for _ in range(3):
            angle, first, second = rng.uniform(0, TAU, 3)
            along = math.cos(angle) * u + math.sin(angle) * v
            across = math.cos(angle) * v - math.sin(angle) * u
            sea += weight / 3 * np.sin(frequency * along * 2 + first + 1.4 * np.sin(frequency * across * 1.3 + second))
    tint = mix(tone(MOON_PALE), tone(MOON_SEA), 0.80 * smoothstep(-0.10, 0.75, sea))
    lit = MOON_LIGHT * (0.72 + 0.28 * depth) * (1.0 - 0.22 * (x + y))
    cover = np.clip((MOON_RADIUS - far * MOON_RADIUS) * detail + 0.5, 0, 1)
    rim = 0.16 * np.exp(-((1 - far) / 0.035) ** 2) * smoothstep(-0.4, 0.9, -(x + y))
    image = np.zeros((size, size, 7), np.float32)
    image[..., :3] = tint * (lit * cover)[..., None]
    image[..., 3:6] = tone(MOON_PALE) * (rim * cover)[..., None]
    image[..., 6] = cover
    return Sprite(image, (cover > 0.5).astype(np.uint8) * MOON_M, (-MOON_RADIUS - 3, -MOON_RADIUS - 3), detail)


class Scene:
    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.k = width / (FRAME_WIDTH * VIEW_WIDTH)
        self.shift = np.array([width / 2 - FRAME_WIDTH / 2 * self.k, height / 2 - FRAME_HEIGHT / 2 * self.k], np.float32)
        detail = self.k * SPRITE_DETAIL
        rng = [np.random.default_rng((SEED, number)) for number in range(len(FLOWERS) + 10)]
        self.flowers = [build_flower(spec, rng[10 + i], detail) for i, spec in enumerate(FLOWERS)]
        self.leaves = [build_leaf(spec, detail) for spec in LEAVES]
        self.branches = build_branches(detail)
        self.lower_stems = build_lower_stems(detail)
        self.wrap_back, self.wrap_front, self.wrap_skirt = (
            build_wrap(spec, rng[i], detail) for i, spec in enumerate((WRAP_BACK, WRAP_FRONT, WRAP_SKIRT)))
        self.bow = build_bow(rng[3], detail)
        self.tails = [build_tail(points, size, rng[4 + i], detail) for i, (points, size, _) in enumerate(BOW_TAILS)]
        self.petal_waves = rng[8].uniform(0, TAU, (len(PETAL_PATHS), 3))
        self._build_dust(rng[9])
        self.moon = build_moon(np.random.default_rng((SEED, 100)), self.k)
        self._build_halo()
        self.sky = None
        self._build_storm(np.random.default_rng((SEED, 101)))
        self._build_sparkles(np.random.default_rng((SEED, 102)))
        far = np.array([math.dist(spec[:2], KNOT) for spec in FLOWERS])
        self.bloom_start = BLOOM_TIMES[0] + (BLOOM_TIMES[1] - BLOOM_TIMES[0]) * (far - far.min()) / np.ptp(far)

    def _build_halo(self) -> None:
        x = ((np.arange(self.width) + 0.5 - self.shift[0]) / self.k - MOON_CENTER[0]) / MOON_RADIUS
        y = ((np.arange(self.height) + 0.5 - self.shift[1]) / self.k - MOON_CENTER[1]) / MOON_RADIUS
        far = np.sqrt(x[None] ** 2 + y[:, None] ** 2)
        light = np.maximum(MOON_HALO * np.exp(-np.maximum(far - 0.9, 0) / 0.26) - 0.002, 0).astype(np.float32)
        self.halo = (light[..., None] * tone(HALO_COLOR)).reshape(-1, 3)

    def _build_storm(self, rng: np.random.Generator) -> None:
        near = rng.random(STORM_PETALS) ** 2.2
        self.storm = [dict(start=start, life=life, top=top, drop=drop, curl=curl, size=8.5 + 18 * depth, light=0.50 + 0.45 * depth,
                           blur=0.15 + 1.1 * max(0.0, depth - 0.6), front=depth > 0.30, spins=spins, wave=wave)
                      for depth, start, life, top, drop, curl, spins, wave in zip(
                          near, rng.uniform(*STORM_START, STORM_PETALS), rng.uniform(*STORM_SECONDS, STORM_PETALS),
                          rng.uniform(30, 590, STORM_PETALS), rng.uniform(20, 170, STORM_PETALS), rng.uniform(8, 34, STORM_PETALS),
                          rng.integers(1, 4, (STORM_PETALS, 3)), rng.uniform(0, TAU, (STORM_PETALS, 3)))]

    def _build_sparkles(self, rng: np.random.Generator) -> None:
        order = np.array([i for i, spec in enumerate(FLOWERS) if spec[6] >= 0])
        count = SPARKLES + AIR_SPARKLES
        self.sparkle_flower = order[np.arange(count) % len(order)]
        angle = rng.uniform(0, TAU, count)
        far = np.concatenate([rng.uniform(0.45, 1.05, SPARKLES), rng.uniform(1.3, 3.4, AIR_SPARKLES)])
        size = FLOWER_RADIUS * np.array([FLOWERS[i][2] for i in self.sparkle_flower])
        self.sparkle_offset = np.stack([np.cos(angle) * far * size, np.sin(angle) * far * size], -1)
        self.sparkle_phase = rng.random(count)
        self.sparkle_rate = rng.integers(*SPARKLE_RATE, count)
        self.sparkle_reach = SPARKLE_REACH[0] + (SPARKLE_REACH[1] - SPARKLE_REACH[0]) * rng.random(count) ** 1.8
        self.sparkle_start = rng.uniform(*SPARKLE_TIMES, count)

    def _build_dust(self, rng: np.random.Generator) -> None:
        near = rng.random(DUST_COUNT) < 0.55
        around = rng.normal(0, 1, (DUST_COUNT, 2)) * (105, 150) + (215, 400)
        middle = np.array([FRAME_WIDTH, FRAME_HEIGHT]) / 2
        anywhere = middle + rng.uniform(-1, 1, (DUST_COUNT, 2)) * (middle * VIEW_WIDTH + 10)
        self.dust = np.where(near[:, None], around, anywhere)
        self.dust_drift = np.stack([rng.normal(3, 7, DUST_COUNT), -rng.uniform(8, 34, DUST_COUNT)], -1)
        self.dust_life = rng.integers(1, 3, DUST_COUNT)
        self.dust_phase = rng.random(DUST_COUNT)
        self.dust_rate = rng.integers(1, 4, DUST_COUNT)
        self.dust_size = DUST_SIZE[0] + (DUST_SIZE[1] - DUST_SIZE[0]) * rng.random(DUST_COUNT) ** 3.5
        self.dust_light = rng.uniform(0.45, 1.0, DUST_COUNT)
        self.dust_color = np.stack([tone(c) for c in DUST_COLORS])[rng.integers(0, 3, DUST_COUNT)]

    def stamp(self, sprite: Sprite, place, angle: float = 0.0, bend=None, phase: float = 0.0, veil=None,
              fade: float = 1.0, boost: float = 1.0) -> None:
        corners = np.array([[x, y] for x in (sprite.low[0], sprite.high[0]) for y in (sprite.low[1], sprite.high[1])])
        c, s = math.cos(angle), math.sin(angle)
        turned = np.stack([c * corners[:, 0] - s * corners[:, 1], s * corners[:, 0] + c * corners[:, 1]], -1)
        slack = np.array([34.0 if bend else 1.0, 1.0])
        origin = np.asarray(place, np.float32) * self.k + self.shift
        low = np.floor(origin + (turned.min(axis=0) - slack) * self.k).astype(np.int64)
        high = np.ceil(origin + (turned.max(axis=0) + slack) * self.k).astype(np.int64)
        left, top = max(0, low[0]), max(0, low[1])
        right, bottom = min(self.width, high[0]), min(self.height, high[1])
        if left >= right or top >= bottom:
            return
        x = ((np.arange(left, right) + 0.5 - origin[0]) / self.k).astype(np.float32)[None]
        y = ((np.arange(top, bottom) + 0.5 - origin[1]) / self.k).astype(np.float32)[:, None]
        if bend:
            x = x - bend(y)
        sx = (c * x + s * y - sprite.low[0]) * sprite.detail - 0.5
        sy = (-s * x + c * y - sprite.low[1]) * sprite.detail - 0.5
        sx, sy = np.broadcast_arrays(sx, sy)
        inside = np.flatnonzero((sx >= 0) & (sy >= 0) & (sx < sprite.width - 1) & (sy < sprite.height - 1))
        sx, sy = sx.ravel()[inside], sy.ravel()[inside]
        ix, iy = sx.astype(np.int64), sy.astype(np.int64)
        base = iy * sprite.width + ix
        image = sprite.image
        seen = sprite.seen.take(base)
        base, inside = base[seen], inside[seen]
        fx, fy = (sx - ix)[seen, None].astype(np.float32), (sy - iy)[seen, None].astype(np.float32)
        value = image.take(base, axis=0)
        value += (image.take(base + 1, axis=0) - value) * fx
        lower = image.take(base + sprite.width, axis=0)
        lower += (image.take(base + sprite.width + 1, axis=0) - lower) * fx
        lower -= value
        lower *= fy
        value += lower
        if fade != 1:
            value *= np.float32(fade)
        shown = fade > 0.4
        if veil:
            amount, heat = veil((sx[seen] + 0.5) / sprite.detail + sprite.low[0], (sy[seen] + 0.5) / sprite.detail + sprite.low[1])
            value[:, 3:6] += (heat * value[:, 6])[:, None] * tone(GROW_COLOR)
            value *= amount[:, None]
            shown = amount > 0.4
        columns = right - left
        row, col = inside // columns + top, inside % columns + left
        target = row * self.width + col
        ripple = np.sin(phase + (0.9 * col + 1.6 * row) / (self.k * 46.0)).astype(np.float32)
        shimmer = np.float32(boost) * (1 + LIGHT_BREATH * ripple)
        result = self.image.take(target, axis=0)
        result *= 1 - value[:, 6:]
        result += value[:, :3]
        result += value[:, 3:6] * shimmer[:, None]
        self.image[target] = result
        kind = sprite.kind[base + (fx[:, 0] > 0.5) + sprite.width * (fy[:, 0] > 0.5)]
        shown = shown & (kind > 0)
        self.kind[target[shown]] = kind[shown]

    def render(self, seconds: float) -> tuple[np.ndarray, np.ndarray, float, float]:
        turn = ((seconds - INTRO_SECONDS) / LOOP_SECONDS) % 1.0
        phase = TAU * turn
        rise, fall = smoothstep(*GUST_TIMES[:2], turn), smoothstep(*GUST_TIMES[2:], turn)
        gust = float(rise * (1 - fall)) if seconds >= INTRO_SECONDS else 0.0
        flutter = gust * GUST_FLUTTER * math.sin(9 * phase)
        wind = SWAY * (math.sin(phase) + 0.30 * math.sin(2 * phase + 0.8)) + GUST_LEAN * (gust + flutter)
        glow = float(smoothstep(*MOON_TIMES, seconds))
        self._sky(glow, np.float32(glow * (1 + 0.5 * LIGHT_BREATH * math.sin(phase))))

        def lean(y):
            height = (KNOT[1] - y) / 290.0
            return wind * np.sign(height) * np.abs(height) ** 1.6

        def from_knot(reach):
            return lambda x, y: np.hypot(x - KNOT[0], y - KNOT[1]) / reach

        self._dust(turn)
        arrived = float(smoothstep(*PETAL_TIMES, seconds))
        self._petals(turn, True, arrived)
        self._storm(turn, False, seconds)
        wrap = progress(WRAP_TIMES, seconds)
        branch = progress(BRANCH_TIMES, seconds)
        lower = progress(LOWER_STEM_TIMES, seconds)
        if wrap:
            self.stamp(self.wrap_back, (0, 0), bend=lean, phase=-phase, veil=growing(from_knot(150), wrap))
        if lower:
            self.stamp(self.lower_stems, (0, 0), bend=lean, phase=-phase, veil=growing(lambda x, y: (682 - y) / 168, lower))
        if branch:
            self.stamp(self.branches, (0, 0), bend=lean, phase=-phase, veil=growing(from_knot(300), branch))
        leafing = progress(LEAF_TIMES, seconds)
        for i, (leaf, spec) in enumerate(zip(self.leaves, LEAVES)):
            if leafing:
                x, y = spec[0]
                turned = 0.06 * math.sin(phase + 1.7 * i) + 0.10 * gust * math.sin(7 * phase + 1.7 * i)
                self.stamp(leaf, (x + lean(y), y), turned, phase=-phase, veil=growing(lambda x, y: np.hypot(x, y) / 52, leafing))
        self.places = np.zeros((len(FLOWERS), 2))
        self._flowers(seconds, phase, gust, lean, -1)
        self._flowers(seconds, phase, gust, lean, 0)
        if wrap:
            self.stamp(self.wrap_front, (0, 0), bend=lean, phase=-2 * phase, veil=growing(from_knot(155), wrap))
        self._flowers(seconds, phase, gust, lean, 1)
        if wrap:
            self.stamp(self.wrap_skirt, (0, 0), bend=lean, phase=-phase, veil=growing(lambda x, y: (y - 512) / 74, wrap))
        unroll = progress(TAIL_TIMES, seconds)
        for tail, (_, _, offset) in zip(self.tails, BOW_TAILS):
            def wave(y, offset=offset):
                reach = np.maximum(y, 0) / 100.0
                swing = RIBBON_SWAY * np.sin(phase - 2.4 * reach + offset)
                return reach ** 1.4 * (swing + gust * (15 + 4 * np.sin(8 * phase - 3.5 * reach + offset)))
            if unroll:
                self.stamp(tail, KNOT, bend=wave, phase=-phase, veil=growing(lambda x, y: y / 106, unroll))
        tie = progress(BOW_TIMES, seconds)
        if tie:
            self.stamp(self.bow, KNOT, 0.02 * math.sin(phase + 0.6), phase=-phase, veil=growing(lambda x, y: np.hypot(x, y) / 54, tie))
        self._sparkle(seconds, turn)
        self._petals(turn, False, arrived)
        self._storm(turn, True, seconds)
        bloom = float(np.mean(np.clip((seconds - self.bloom_start) / BLOOM_TIMES[2], 0, 1)))
        return self.image.reshape(self.height, self.width, 3), self.kind.reshape(self.height, self.width), bloom, gust

    def _sky(self, glow: float, breath) -> None:
        if glow >= 1 and self.sky is not None:
            halo, moon, kind = self.sky
            self.image = halo * breath
            self.image += moon
            self.kind = kind.copy()
            return
        place = (MOON_CENTER[0], MOON_CENTER[1] + MOON_RISE * (1 - glow))
        self.image = self.halo * breath
        self.kind = np.zeros(self.width * self.height, np.uint8)
        self.stamp(self.moon, place, fade=glow)
        if glow >= 1:
            ready, kind = self.image, self.kind
            self.image = np.zeros_like(ready)
            self.stamp(self.moon, place)
            moon = self.image
            self.sky = (ready - moon) / breath, moon, kind.copy()
            self.image, self.kind = ready, kind

    def _flowers(self, seconds: float, phase: float, gust: float, lean, layer: int) -> None:
        for i, (flower, spec) in enumerate(zip(self.flowers, FLOWERS)):
            own = phase - 0.012 * spec[0] + 0.9 * math.sin(2.3 * i)
            shake = gust * math.sin(8 * phase + 2.3 * i)
            x = spec[0] + lean(spec[1]) + FLOWER_BOB * (math.sin(own) + 0.8 * shake)
            y = spec[1] + 0.7 * FLOWER_BOB * math.sin(own + 1.4)
            if spec[6] != layer:
                continue
            self.places[i] = x, y
            opened = float(np.clip((seconds - self.bloom_start[i]) / BLOOM_TIMES[2], 0, 1))
            if opened <= 0:
                continue
            angle = math.radians(FLOWER_TURN) * (math.sin(own + 0.5) + 0.9 * shake)
            if opened < 1:
                bloom = 1 - (1 - opened) ** 2.2
                flower = build_flower(spec, np.random.default_rng((SEED, 10 + i)), self.k, bloom)
                flash = 1 + BLOOM_FLASH * math.sin(math.pi * opened)
                self.stamp(flower, (x, y), angle, phase=-phase, fade=float(smoothstep(0, 0.18, opened)), boost=flash)
            else:
                self.stamp(flower, (x, y), angle, phase=-phase)

    def _sparkle(self, seconds: float, turn: float) -> None:
        pulse = (0.5 + 0.5 * np.cos(TAU * (self.sparkle_rate * turn + self.sparkle_phase))) ** SPARKLE_SHARPNESS
        pulse = pulse * smoothstep(self.sparkle_start, self.sparkle_start + 0.3, seconds)
        spots = (self.places[self.sparkle_flower] + self.sparkle_offset) * self.k + self.shift
        for (x, y), light, size in zip(spots, pulse, self.sparkle_reach):
            if light < 0.03:
                continue
            arm = size * self.k * (0.45 + 0.55 * light)
            reach = math.ceil(1.5 * arm)
            left, right = max(0, int(x) - reach), min(self.width, int(x) + reach + 1)
            top, bottom = max(0, int(y) - reach), min(self.height, int(y) + reach + 1)
            if left >= right or top >= bottom:
                continue
            dx = np.abs(np.arange(left, right) + 0.5 - x)[None]
            dy = np.abs(np.arange(top, bottom) + 0.5 - y)[:, None]
            thin = max(0.6, SPARKLE_WIDTH * self.k)
            star = np.exp(-(dy / thin) ** 2 - (dx / (0.55 * arm)) ** 2) + np.exp(-(dx / thin) ** 2 - (dy / (0.55 * arm)) ** 2)
            star += 0.8 * np.exp(-(dx ** 2 + dy ** 2) / (1.6 * self.k) ** 2)
            star = (SPARKLE_LIGHT * light * star).ravel().astype(np.float32)
            target = (np.arange(top, bottom)[:, None] * self.width + np.arange(left, right)).ravel()
            self.image[target] += star[:, None] * tone(SPARKLE_COLOR)
            self.kind[target[star > 0.35]] = SPARK_M

    def _storm(self, turn: float, front: bool, seconds: float) -> None:
        if seconds < INTRO_SECONDS + STORM_START[0] * LOOP_SECONDS:
            return
        half = FRAME_WIDTH / 2 * VIEW_WIDTH + 45
        for petal in self.storm:
            age = ((turn - petal["start"]) % 1.0) * LOOP_SECONDS / petal["life"]
            if petal["front"] != front or age >= 1.0:
                continue
            wave = petal["wave"]
            x = FRAME_WIDTH / 2 - half + 2 * half * age
            y = petal["top"] + petal["drop"] * age ** 1.5 + petal["curl"] * math.sin(TAU * 1.2 * age + wave[0])
            self._petal((x, y), age, petal["size"], petal["blur"], petal["light"], petal["spins"], wave, 1.0)

    def _dust(self, turn: float) -> None:
        age = (turn * self.dust_life + self.dust_phase) % 1.0
        twinkle = 0.45 + 0.55 * (0.5 + 0.5 * np.sin(TAU * (self.dust_rate * turn + self.dust_phase))) ** 2
        light = np.sin(math.pi * age) ** 1.5 * twinkle * self.dust_light
        place = (self.dust + self.dust_drift * (age - 0.5)[:, None]) * self.k + self.shift
        spread = np.maximum(0.75, self.dust_size * self.k * 0.62)
        for (x, y), amount, radius, color in zip(place, light, spread, self.dust_color):
            reach = math.ceil(3 * radius)
            left, right = max(0, int(x) - reach), min(self.width, int(x) + reach + 1)
            top, bottom = max(0, int(y) - reach), min(self.height, int(y) + reach + 1)
            if left >= right or top >= bottom or amount < 0.02:
                continue
            gx = np.exp(-((np.arange(left, right) + 0.5 - x) / radius) ** 2)
            gy = np.exp(-((np.arange(top, bottom) + 0.5 - y) / radius) ** 2)
            spot = (1.9 * amount * gy[:, None] * gx).ravel().astype(np.float32)
            target = (np.arange(top, bottom)[:, None] * self.width + np.arange(left, right)).ravel()
            self.image[target] += spot[:, None] * color
            self.kind[target[spot > 0.08]] = SPARK_M

    def _petals(self, turn: float, behind: bool, arrived: float) -> None:
        number = 0
        for index, (points, loops, size, blur, light, spins) in enumerate(PETAL_PATHS):
            for part in range(loops):
                number += 1
                if number > PETAL_COUNT or arrived <= 0:
                    return
                age = (PETAL_PATH_START[index] + (turn + part) / loops) % 1.0
                if (age < PETAL_PATH_HIDDEN[index]) != behind:
                    continue
                wave = self.petal_waves[index]
                x, y = curve(points, np.array([age]))[0]
                x, y = x + 5 * math.sin(TAU * 2 * age + wave[0]), y + 3 * math.sin(TAU * 3 * age + wave[1])
                fade = arrived * float(smoothstep(0.0, 0.06, age) * smoothstep(1.0, 0.94, age))
                self._petal((x, y), age, size * (0.82 + 0.42 * age), blur[0] + (blur[1] - blur[0]) * age, light, spins, wave, fade)

    def _petal(self, spot, age: float, size: float, blur: float, light: float, spins, wave, fade: float) -> None:
        fine = self.k * size / 54.0
        u, v = np.meshgrid(np.linspace(0.02, 1, max(50, round(150 * fine)), dtype=np.float32),
                           np.linspace(-1, 1, max(40, round(120 * fine)), dtype=np.float32), indexing="ij")
        local = petal_shape(u, v, 0.42, wave) * np.array([1, FALLING_SLIM, 1], np.float32) - np.array([0.55, 0, 0.15], np.float32)
        x = 0.75 * math.sin(TAU * spins[0] * age + wave[0])
        y = 0.75 * math.sin(TAU * spins[1] * age + wave[1]) + 0.45
        place = local @ facing(x, y, 0.5 * spins[2] * TAU * age + wave[2]) * np.float32(size)
        level = light * (0.45 + 0.65 * np.clip(surface_normals(place) @ unit(LIGHT), 0, 1)) + 0.10 * u
        color = petal_tint(0.35 + 0.65 * u, v, level, wave)
        shine = tone(RIM_WARM) * (light * (0.16 * u + 0.36 * petal_edge(u, v)))[..., None]
        parts = Parts()
        parts.add(place, color, shine, PETAL_M)
        sprite = parts.sprite(self.k)
        focus = blur * self.k
        if focus >= 0.8:
            pad = round(2 * focus)
            image = np.pad(sprite.image.reshape(sprite.height, sprite.width, 7), ((pad, pad), (pad, pad), (0, 0)))
            image = soft_blur(image, max(1, round(focus * 0.6)))
            solid = (image[..., 6] > 0.3).astype(np.uint8) * PETAL_M
            sprite = Sprite(image, solid, sprite.low - pad / self.k, self.k)
        self.stamp(sprite, spot, fade=fade)


def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    return pygame.font.Font(pygame.font.match_font(FONT_NAMES, bold=bold), size)


class Painter:
    def __init__(self, width: int, height: int):
        self.size = (width, height)
        self.k = width / WIDTH
        self.canvas = pygame.Surface(self.size, 0, 32)
        size = max(5, round(CHAR_SIZE * self.k))
        font = load_font(size, BOLD)
        self.cell_w = font.size("0")[0]
        self.cell_h = max(1, round(size * LINE_HEIGHT))
        self.cols, self.rows = width // self.cell_w, height // self.cell_h
        self.grid_size = (self.cols * self.cell_w, self.rows * self.cell_h)
        self.hud_font = load_font(max(11, round(HUD_SIZE * self.k)))
        self.sample = (self.cols * CELL_SAMPLES[0], self.rows * CELL_SAMPLES[1])
        self.scene = Scene(self.sample[0], round(self.sample[0] * self.grid_size[1] / self.grid_size[0]))
        self._build_atlas(font)
        self._build_letters()
        self._build_bloom()

    def _build_atlas(self, font: pygame.font.Font) -> None:
        self.chars = sorted(set(" " + "".join(WORDS.values()) + WRAP_STROKES + EDGE_CHARS))
        self.blank = self.chars.index(" ")
        self.atlas = np.zeros((len(self.chars), self.cell_w, self.cell_h), np.uint32)
        shapes = np.zeros((len(self.chars), CELL_SAMPLES[0] * CELL_SAMPLES[1]), np.float32)
        for i, char in enumerate(self.chars):
            cell = pygame.Surface((self.cell_w, self.cell_h), 0, 32)
            glyph = font.render(char, True, (255, 255, 255))
            cell.blit(glyph, (0, (self.cell_h - glyph.get_height()) // 2))
            self.atlas[i] = pygame.surfarray.array3d(cell)[:, :, 0].astype(np.uint32) * 0x010101
            small = pygame.transform.smoothscale(cell, CELL_SAMPLES)
            shapes[i] = pygame.surfarray.array3d(small)[:, :, 0].T.ravel() / 255.0
        self.edge_codes = np.array([self.chars.index(char) for char in dict.fromkeys(EDGE_CHARS)])
        shapes = shapes[self.edge_codes]
        shapes = shapes - shapes.mean(axis=1, keepdims=True)
        self.edge_shapes = (shapes / np.maximum(np.linalg.norm(shapes, axis=1, keepdims=True), 1e-6)).T

    def _build_letters(self) -> None:
        row, col = np.mgrid[0:self.rows, 0:self.cols]
        self.letters = np.full((SPARK_M + 1, self.rows, self.cols), self.blank, np.int64)
        for kind, word in WORDS.items():
            codes = np.array([self.chars.index(char) for char in word])
            self.letters[kind] = codes[(col + 5 * row) % len(word)]
        x = (col + 0.5) * self.scene.width / self.cols / self.scene.k - self.scene.shift[0] / self.scene.k - KNOT[0]
        y = (row + 0.5) * self.scene.height / self.rows / self.scene.k - self.scene.shift[1] / self.scene.k - KNOT[1] - 6
        slope = x / np.where(np.abs(y) < 1, 1, y)
        strokes = np.array([self.chars.index(char) for char in WRAP_STROKES])
        self.letters[WRAP_M] = strokes[np.where(slope > 0.35, 0, np.where(slope < -0.35, 2, 1))]

    def _build_bloom(self) -> None:
        self.shrink = max(1, round(BLOOM_SCALE * self.scene.width / WIDTH))
        self.small = tuple(math.ceil(side / self.shrink) for side in (self.scene.height, self.scene.width))
        self.lerp = []
        for full, small in zip((self.scene.height, self.scene.width), self.small):
            place = np.clip((np.arange(full) + 0.5) / self.shrink - 0.5, 0, small - 1)
            low = np.minimum(place.astype(np.int64), small - 2)
            self.lerp.append((low, (place - low).astype(np.float32)))

    def _bloom(self, image: np.ndarray, breath: float) -> np.ndarray:
        rows, cols = self.small
        padded = np.zeros((rows * self.shrink, cols * self.shrink, 3), np.float32)
        padded[:image.shape[0], :image.shape[1]] = image
        small = padded.reshape(rows, self.shrink, cols, self.shrink, 3).mean(axis=(1, 3))
        peak = small.max(axis=2, keepdims=True)
        bright = small * np.clip((peak - BLOOM_THRESHOLD) / (1 - BLOOM_THRESHOLD), 0, 1)
        glow = sum(gain * soft_blur(bright, max(1, round(radius * self.scene.width / WIDTH * BLOOM_SCALE / self.shrink))) for radius, gain in zip(BLOOM_RADII, BLOOM_GAINS))
        glow = np.maximum(glow * np.array(BLOOM_TINT, np.float32) * GLOW_INTENSITY * breath - 0.003, 0)
        (low, part), (left, share) = self.lerp
        glow = glow[low] * (1 - part)[:, None, None] + glow[low + 1] * part[:, None, None]
        return glow[:, left] * (1 - share)[None, :, None] + glow[:, left + 1] * share[None, :, None]

    def _cells(self, image: np.ndarray, kind: np.ndarray):
        across, down = CELL_SAMPLES
        if image.shape[:2] != self.sample[::-1]:
            surface = pygame.surfarray.make_surface((np.clip(image, 0, 1) * 255).astype(np.uint8).transpose(1, 0, 2))
            surface = pygame.transform.smoothscale(surface, self.sample)
            image = pygame.surfarray.array3d(surface).transpose(1, 0, 2).astype(np.float32) / 255.0
        blocks = image.reshape(self.rows, down, self.cols, across, 3).transpose(0, 2, 1, 3, 4)
        row = ((np.arange(self.sample[1]) + 0.5) * kind.shape[0] / self.sample[1]).astype(np.int64)
        col = ((np.arange(self.sample[0]) + 0.5) * kind.shape[1] / self.sample[0]).astype(np.int64)
        kind = kind[row[:, None], col].reshape(self.rows, down, self.cols, across).max(axis=(1, 3))
        return blocks.reshape(self.rows, self.cols, down * across, 3), kind

    def _characters(self, blocks: np.ndarray, kind: np.ndarray):
        color = blocks.mean(axis=2)
        char = np.take_along_axis(self.letters, kind[None].astype(np.int64), axis=0)[0]
        char[color.max(axis=2) < DARKEST_LETTER] = self.blank
        level = np.maximum(color @ LUMA, 1e-4)
        around = box_blur(box_blur(level, 1, 0), 1, 1)
        color = color * np.clip(1 + SHARPNESS * (1 - around / level), 0.65, 1.5)[..., None]
        front = self._expose(color)
        back = front * CELL_FILL
        light = blocks @ LUMA
        low, high = light.min(axis=2), light.max(axis=2)
        edge = np.flatnonzero(((high - low) > np.maximum(EDGE_CONTRAST, EDGE_SHARE * high)).ravel())
        block, light = blocks.reshape(-1, *blocks.shape[2:])[edge], light.reshape(-1, light.shape[2])[edge]
        low, high = low.ravel()[edge, None], high.ravel()[edge, None]
        share = (light - low) / (high - low)
        match = (share - share.mean(axis=1, keepdims=True)) @ self.edge_shapes
        star = kind.ravel()[edge] == SPARK_M
        char.reshape(-1)[edge] = np.where(star, char.ravel()[edge], self.edge_codes[np.argmax(match, axis=1)])
        bright = (block * (share ** 2)[..., None]).sum(axis=1) / (share ** 2).sum(axis=1, keepdims=True)
        dark = (block * ((1 - share) ** 2)[..., None]).sum(axis=1) / ((1 - share) ** 2).sum(axis=1, keepdims=True)
        front.reshape(-1, 3)[edge] = self._expose(bright * EDGE_LIGHT)
        back.reshape(-1, 3)[edge] = self._expose(dark + (block.mean(axis=1) - dark) * EDGE_FILL) * CELL_FILL
        return char, front, back

    @staticmethod
    def _expose(color: np.ndarray) -> np.ndarray:
        color = color * BRIGHTNESS
        peak = np.maximum(color.max(axis=-1, keepdims=True), 1e-6)
        shown = np.where(peak > 0.75, 1 - 0.25 * np.exp(-(np.maximum(peak, 0.75) - 0.75) / 0.25), peak)
        soft = np.where(color > 0.75, 1 - 0.25 * np.exp(-(np.maximum(color, 0.75) - 0.75) / 0.25), color)
        return 0.5 * (color * (shown / peak) + soft)

    def _layer(self, color: np.ndarray) -> pygame.Surface:
        pixels = (np.clip(color, 0, 1) * 255 + 0.5).astype(np.uint8).transpose(1, 0, 2)
        return pygame.transform.scale(pygame.surfarray.make_surface(pixels), self.grid_size).convert(self.canvas)

    def draw(self, seconds: float) -> pygame.Surface:
        image, kind, bloom_share, gust = self.scene.render(seconds)
        glow = self._bloom(image, 1 + 0.5 * LIGHT_BREATH * math.sin(TAU * (seconds - INTRO_SECONDS) / LOOP_SECONDS))
        char, front, back = self._characters(*self._cells(image + GLOW_TINT * glow, kind))
        ink = self.atlas[char.T].transpose(0, 2, 1, 3).reshape(self.grid_size)
        mask = pygame.Surface(self.grid_size, 0, 32)
        pygame.surfarray.blit_array(mask, ink)
        letters = self._layer(front)
        letters.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        pygame.surfarray.blit_array(mask, 0xFFFFFF - ink)
        ground = self._layer(back)
        ground.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        letters.blit(ground, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        light = pygame.surfarray.make_surface((np.clip(glow, 0, 1) * 255 + 0.5).astype(np.uint8).transpose(1, 0, 2))
        self.canvas.fill(BACKGROUND)
        self.canvas.blit(pygame.transform.smoothscale(light, self.grid_size), (0, 0))
        self.canvas.blit(letters, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        self._draw_hud(bloom_share, gust, int((char != self.blank).sum()))
        return self.canvas

    def _draw_hud(self, bloom: float, wind: float, letters: int) -> None:
        font, margin = self.hud_font, round(HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        lines = ((USERNAME, HUD_COLOR),
                 (f"bloom {bloom:4.0%}   wind {wind:4.0%}", HUD_DIM),
                 (f"letters {letters:,}", HUD_DIM))
        top = self.size[1] - margin - line * len(lines)
        for i, (text, color) in enumerate(lines):
            self.canvas.blit(font.render(text, True, color), (margin, top + i * line))


_worker: dict[str, Painter] = {}


def start_worker(width: int, height: int) -> None:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    _worker["painter"] = Painter(width, height)


def draw_frame(index: int, size: tuple[int, int] | None = None) -> bytes:
    frame = _worker["painter"].draw(index / FPS)
    if size:
        frame = pygame.transform.smoothscale(frame, size)
    return pygame.image.tobytes(frame, "RGB")


def open_pool(width: int, height: int):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    return multiprocessing.get_context("spawn").Pool(WORKERS, start_worker, (width, height))


class Exporter:
    MODES = {
        "lossless": ("libx264rgb", "rgb24", ["-qp", "0", "-preset", "veryfast"]),
        "social": ("libx264", "yuv420p",
                   ["-crf", "18", "-preset", "medium", "-movflags", "+faststart"]),
    }

    def __init__(self, mode: str):
        import imageio.v2 as imageio
        codec, pixfmt, params = self.MODES[mode]
        script = Path(__file__).resolve()
        suffix = "" if mode == "social" else f"_{mode}"
        folder = script.parents[1] / VIDEO_FOLDER
        folder.mkdir(exist_ok=True)
        self.path = folder / f"{script.stem}{suffix}.mp4"
        self.temp = self.path.with_suffix(".part.mp4")
        self.writer = imageio.get_writer(str(self.temp), fps=FPS, codec=codec, quality=None,
                                         pixelformat=pixfmt, macro_block_size=2,
                                         ffmpeg_params=params)

    def add(self, frame: np.ndarray) -> None:
        self.writer.append_data(frame)

    def finish(self) -> None:
        self.writer.close()
        self.temp.replace(self.path)

    def cancel(self) -> None:
        self.writer.close()
        self.temp.unlink(missing_ok=True)


class Recorder:
    def __init__(self, pool, width: int, height: int, mode: str):
        self.pool, self.shape = pool, (height, width, 3)
        self.exporter = Exporter(mode)
        self.path = self.exporter.path
        self.total = round((INTRO_SECONDS + LOOP_SECONDS) * FPS)
        self.sent, self.done = 0, 0
        self.jobs = deque()

    def step(self, wait: bool) -> bool:
        while self.sent < self.total and len(self.jobs) < 3 * WORKERS:
            self.jobs.append(self.pool.apply_async(draw_frame, (self.sent,)))
            self.sent += 1
        if self.jobs and (wait or self.jobs[0].ready()):
            self.exporter.add(np.frombuffer(self.jobs.popleft().get(), np.uint8).reshape(self.shape))
            self.done += 1
        if self.done < self.total:
            return False
        self.exporter.finish()
        return True


def start_recorder(*values) -> Recorder:
    try:
        return Recorder(*values)
    except ImportError:
        raise SystemExit('Video kaydı için: py -m pip install "imageio[ffmpeg]"')
    except (OSError, RuntimeError) as err:
        raise SystemExit(f"Kayıt başlatılamadı: {err}")


def run_export(width: int, height: int, mode: str) -> None:
    print("Sahne hazırlanıyor. İlk kare 15-30 saniye sonra gelir, pencere açılmaz; kapatmayın.", flush=True)
    with open_pool(width, height) as pool:
        recorder = start_recorder(pool, width, height, mode)
        try:
            began, finished = 0.0, False
            while not finished:
                finished = recorder.step(wait=True)
                began = began or time.monotonic()
                left = (time.monotonic() - began) / recorder.done * (recorder.total - recorder.done)
                print(f"\rkare {recorder.done}/{recorder.total}, kalan yaklaşık {left:.0f} sn   ", end="", flush=True)
        except BaseException:
            recorder.exporter.cancel()
            raise
    print(f"\nKaydedildi: {recorder.path}")


def run_interactive(width: int, height: int) -> None:
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desk_w * 0.95 / width, desk_h * 0.88 / height)
    size = (round(width * fit), round(height * fit))
    window = pygame.display.set_mode(size)
    title = Path(__file__).name
    total = round((INTRO_SECONDS + LOOP_SECONDS) * FPS)
    frames: list[pygame.Surface] = []
    clock = pygame.time.Clock()
    index, paused, playing, note = 0, False, False, "Shift+S: kaydet"
    recorder: Recorder | None = None
    print("Kareler hazırlanıyor; hazır olunca video akıcı oynar. Shift+S: kaydet, SPACE: duraklat, R: başa dön, ESC: çık.")
    with open_pool(width, height) as pool:
        jobs = [pool.apply_async(draw_frame, (i, size)) for i in range(total)]
        began = 0.0
        try:
            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            return
                        if event.key == pygame.K_SPACE:
                            paused = not paused
                        elif event.key == pygame.K_r:
                            index = 0
                        elif event.key == pygame.K_s and recorder is None:
                            recorder = start_recorder(pool, width, height, "social" if event.mod & pygame.KMOD_SHIFT else "lossless")
                while len(frames) < total and jobs[len(frames)].ready():
                    frames.append(pygame.image.frombytes(jobs[len(frames)].get(), size, "RGB"))
                    began = began or time.monotonic()
                ready = len(frames)
                if not playing and ready > 1:
                    left = (time.monotonic() - began) / (ready - 1) * (total - ready)
                    playing = ready == total or (ready > total // 4 and left * 1.3 < ready / FPS)
                if recorder:
                    note = f"kaydediliyor %{100 * recorder.done // total}"
                    if recorder.step(wait=False):
                        note = f"kaydedildi: {recorder.path.name}"
                        print(f"Kaydedildi: {recorder.path}")
                        recorder = None
                state = note if ready == total else f"hazırlanıyor %{100 * ready // total}"
                pygame.display.set_caption(f"{title} - {state}")
                if frames:
                    shown = min(index, ready - 1) if playing else 0
                    window.blit(frames[shown], (0, 0))
                    if playing and not paused:
                        index = (shown + 1) % total
                if not playing:
                    window.fill(HUD_COLOR, (0, 0, size[0] * ready // total, 4))
                pygame.display.flip()
                clock.tick(FPS)
        finally:
            if recorder:
                recorder.exporter.cancel()
                print("Kayıt bitmeden pencere kapatıldı, video kaydedilmedi.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ay ışığında açan sakura buketinin ASCII sürümü")
    parser.add_argument("--scale", type=float, default=VIDEO_SCALE, help="tuval ölçeği (2 = 4K)")
    parser.add_argument("--export", choices=tuple(Exporter.MODES), help="tam döngüyü kaydet ve çık")
    args = parser.parse_args()
    if not 0.2 <= args.scale <= 4.0:
        parser.error("--scale 0.2 ile 4 arasında olmalı")
    width, height = (2 * round(v * args.scale / 2) for v in (WIDTH, HEIGHT))

    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    sys.dont_write_bytecode = True
    if args.export:
        run_export(width, height, args.export)
        return
    pygame.init()
    try:
        run_interactive(width, height)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
