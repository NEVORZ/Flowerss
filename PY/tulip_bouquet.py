from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 1080, 1920
VIDEO_SCALE = 4 / 3
FPS = 30
VIDEO_FOLDER = "video"
INTRO_SECONDS = 4.0
LOOP_SECONDS = 11.0
BACKGROUND = (5, 5, 5)
SEED = 7

PAPER_TIMES = (0.00, 0.42)
TULIP_TIMES = (0.14, 0.88)
SPRAY_TIMES = (0.26, 0.92)
RIBBON_TIMES = (0.62, 0.97)
BLOOM_TIMES = (0.52, 1.00)
ENTRY_DISTANCE = 8.5
ENTRY_FLIGHT = 0.52
ENTRY_DIP = 0.09

TULIPS = ((0.05, -1.05), (-1.00, -0.85), (0.98, -0.72), (-1.60, -0.15), (1.55, -0.15), (-0.52, -0.20),
          (0.55, -0.15), (-1.12, 0.62), (1.08, 0.66), (0.08, 0.62), (-0.45, 1.25), (0.62, 1.30))
TULIP_HEIGHT = 1.24
TULIP_WIDTH = 1.16
DEW_PER_PETAL = 3
LEAF_COUNT = 20
SPRAY_COUNT = 40
BLOSSOMS_PER_SPRAY = 11

TURN_ANGLE = 23.0
SWAY = 0.05
BREATH = 0.22
CAMERA_TILT = 20.0
CAMERA_DISTANCE = 17.0
VIEW_WIDTH = 5.7
CENTER_HEIGHT = -0.55

SUN_SHADOW = 0.30
SUN_DRIFT = 0.9
DUST_COUNT = 70
DUST_SIZE = 24
RAY_LIGHT = 0.30
GROW_GLOW = 0.95

PETAL_COUNT = 190
FALLING_PETALS = 30
PETAL_SIZE = (0.17, 0.30)
VORTEX_TURNS = 1.6
VORTEX_ARMS = 3
VORTEX_FLIGHT = 0.52

CHAR_SIZE = 9
LINE_HEIGHT = 0.95
BOLD = True
CELL_FILL = 0.56
BRIGHTNESS = 1.55
OUTLINE = 0.52
OCCLUSION = 0.62
TRANSLUCENCY = 0.42

PETAL_PINK, PETAL_DEEP, PETAL_PALE = (246, 112, 146), (206, 30, 86), (255, 230, 226)
PETAL_BASE = (244, 226, 170)
STEM_COLOR = (112, 150, 70)
LEAF_LIGHT, LEAF_DARK = (116, 160, 66), (22, 56, 26)
TWIG_COLOR = (116, 136, 60)
BLOSSOM_COLORS = ((255, 246, 224), (255, 246, 224), (236, 150, 168), (188, 196, 134))
PAPER_LIGHT, PAPER_DARK = (250, 228, 196), (150, 108, 76)
RIBBON_LIGHT, RIBBON_DARK = (255, 176, 180), (176, 78, 92)
SUN_COLOR, SHADE_COLOR = (255, 232, 198), (228, 184, 170)
DUST_COLOR = (255, 206, 130)
RAY_COLOR, GLOW_COLOR = (255, 176, 104), (255, 214, 140)
ANTHER_COLOR, PISTIL_COLOR = (92, 62, 40), (222, 218, 132)

HUD_SIZE = 25
HUD_MARGIN = 56
HUD_COLOR = (190, 190, 190)
HUD_DIM = (130, 130, 130)
FONT_NAMES = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"


EMPTY_M, TULIP_M, STEM_M, LEAF_M, BLOSSOM_M, PAPER_M, RIBBON_M, PETAL_M = range(8)
TOKENS = (
    (" ", " ", " "),
    ("(;)", "tulip()", "tulip{}bloom()"),
    ("|;", "stem|", "stem()"),
    (";,", "leaf;", "leaf()"),
    ("*", "*o", "@*"),
    (":;", "wrap=", "paper[]="),
    ("=-", "bow()", "ribbon[]"),
    ("~", "petal", "petal"),
)

TAU = math.tau
VISIBILITY_VIEWS = 20
INTRO_VIEWS = 30
KNOT = np.array([0.0, -2.30, 0.0])
KEY_LIGHT = np.array([-0.62, 0.55, 0.56]) / np.linalg.norm([-0.62, 0.55, 0.56])


def rgb(color) -> np.ndarray:
    return np.array(color, dtype=np.float32)


def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def smoothstep(lo, hi, x):
    x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


def flower_frame(axis: np.ndarray, spin: float) -> np.ndarray:
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[1]) > 0.9 else np.array([0.0, 1.0, 0.0])
    side = normalize(np.cross(ref, axis))
    other = np.cross(side, axis)
    c, s = math.cos(spin), math.sin(spin)
    return np.stack([c * side + s * other, axis, c * other - s * side])


def bezier(points, n: int) -> np.ndarray:
    p = np.asarray(points, float)
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1]
            + 3 * t ** 2 * (1 - t) * p[2] + t ** 3 * p[3])


def resample(path: np.ndarray, n: int) -> np.ndarray:
    old = np.linspace(0, 1, len(path))
    return np.stack([np.interp(np.linspace(0, 1, n), old, path[:, k]) for k in range(3)], axis=1)


def path_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def sheet_normals(grid: np.ndarray) -> np.ndarray:
    return normalize(np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1)))


def tube(path: np.ndarray, radius, spacing: float):
    n = max(3, int(path_length(path) / spacing))
    center = resample(path, n)
    profile = np.atleast_1d(radius)
    r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(profile)), profile)
    m = max(6, int(TAU * r.max() / spacing))
    tangent = normalize(np.gradient(center, axis=0))
    side = normalize(np.cross(tangent, [0.31, 0.22, 0.92]))
    up = np.cross(side, tangent)
    a = np.linspace(0, TAU, m, endpoint=False)[None, :, None]
    nrm = side[:, None] * np.cos(a) + up[:, None] * np.sin(a)
    return center[:, None] + nrm * r[:, None, None], nrm


def surface_grid(x, y, z) -> np.ndarray:
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def box_blur(field: np.ndarray, radius: int, axis: int) -> np.ndarray:
    widths = [(radius + 1, radius) if k == axis else (0, 0) for k in range(2)]
    total = np.cumsum(np.pad(field, widths, mode="edge"), axis=axis, dtype=np.float64)
    size, span = field.shape[axis], 2 * radius + 1
    return (np.take(total, np.arange(span, span + size), axis) - np.take(total, np.arange(size), axis)) / span


def dome_height(x: float, z: float) -> float:
    return 1.55 - 0.24 * x * x - 0.62 * z


class Bouquet:
    def __init__(self, spacing: float):
        self.spacing = spacing
        self.rng = np.random.default_rng(SEED)
        self.grain = np.random.default_rng(SEED + 2)
        self.parts: list[tuple[np.ndarray, ...]] = []
        self.kinds: list[int] = []
        self.delays: list[float] = []
        self.headings: list[np.ndarray] = []
        self._paper()
        self._ribbon()
        for k, (x, z) in enumerate(TULIPS):
            self._tulip(k, np.array([x, dome_height(x, z), z]))
        for k in range(LEAF_COUNT):
            self._leaf(k)
        for k in range(SPRAY_COUNT):
            self._spray(k)
        fields = (np.concatenate(f) for f in zip(*self.parts))
        self.offset, self.local, self.opening, self.nrm, self.nrm_open, self.color, self.material, self.item, self.arrive = fields
        self.kind, self.delay = np.array(self.kinds), np.array(self.delays)
        self.heading = np.array(self.headings)
        self.phase = self.rng.uniform(0, TAU, len(self.kind))
        self.bend = np.where(np.isin(self.material, (TULIP_M, STEM_M, LEAF_M, BLOSSOM_M)),
                             np.clip(self.offset[:, 1] / 4.0, 0, 1.3) ** 2, 0.0).astype(np.float32)

    def _item(self, kind: int, delay: float = 0.0, end=(0.0, 1.0, 0.0)) -> None:
        self.headings.append(normalize(np.array(end, float)))
        self.kinds.append(kind)
        self.delays.append(delay)

    def _add(self, offset, local, nrm, color, material, opened=None, nrm_open=None, arrive=0.0, keep=None):
        nrm = np.asarray(nrm, np.float32).reshape(-1, 3)
        n = len(nrm)
        full = [np.broadcast_to((np.zeros(3) + a).reshape(-1, 3).astype(np.float32), (n, 3)) for a in (offset, local, color)]
        opening = full[1] * 0 if opened is None else np.asarray(opened, np.float32).reshape(-1, 3) - full[1]
        nrm_open = nrm if nrm_open is None else np.asarray(nrm_open, np.float32).reshape(-1, 3)
        arrive = np.broadcast_to(np.asarray(arrive, np.float32).ravel(), n)
        part = (full[0], full[1], opening, nrm, nrm_open, full[2], np.full(n, material, np.int8),
                np.full(n, len(self.kinds) - 1), arrive)
        self.parts.append(part if keep is None else tuple(f[keep.ravel()] for f in part))

    def _paper(self) -> None:
        self._item(PAPER_M)
        for layer, (corners, turn) in enumerate(((5, 0.5), (7, 0.1))):
            a = np.linspace(-math.pi, math.pi, int(TAU * 2.6 / self.spacing), endpoint=False)[None]
            s = np.linspace(0, 1, int(5.8 / self.spacing))[:, None]
            side = np.abs(a) / math.pi
            wedge = np.abs(((a / TAU * corners + turn) % 1.0) * 2 - 1)
            limit = 0.35 + 0.50 * smoothstep(0.0, 0.55, side) + 0.10 * smoothstep(0.5, 1.0, side)
            q = s * (limit + 0.12 * wedge * smoothstep(0.05, 0.3, side) - 0.05 * layer)
            fold = np.sin(a * 9 + 1.4 * layer) + 0.5 * np.sin(a * 16 + 2.0)
            lip = smoothstep(0.80, 1.0, s) * (1.0 - smoothstep(0.35, 0.75, side))
            r = 0.30 + 2.35 * q ** 0.80 + 0.10 * layer * smoothstep(0.1, 0.5, q) + 0.14 * lip
            r = r + 0.055 * fold * smoothstep(0.0, 0.2, q) * (1 - 0.6 * q)
            y = 5.0 * q - 0.16 * lip ** 2
            grid = surface_grid(r * np.sin(a), y, r * np.cos(a))
            tone = 0.66 + 0.16 * fold * (1 - 0.6 * q) + 0.10 * s - 0.35 * np.exp(-(q / 0.07) ** 2)
            color = mix(rgb(PAPER_DARK), rgb(PAPER_LIGHT), np.clip(tone, 0, 1))
            color = mix(color, rgb((255, 244, 216)), 0.8 * smoothstep(0.975, 0.99, s))
            hidden = (layer == 1) & (side > 0.62) & (s < 0.80) & np.ones(y.shape, bool)
            self._add(grid, 0, sheet_normals(grid), color, PAPER_M, arrive=0.15 + 0.85 * q, keep=~hidden)
        a = np.linspace(0, TAU, int(TAU * 1.4 / self.spacing), endpoint=False)[None]
        s = np.linspace(0, 1, int(2.5 / self.spacing))[:, None]
        fold = np.sin(a * 7) + 0.5 * np.sin(a * 12 + 1.0)
        r = (0.30 + 0.72 * np.sin(math.pi / 2 * s ** 0.8)) * (1 + 0.10 * fold * (1 - 0.4 * s))
        grid = surface_grid(r * np.sin(a), -1.75 * s + 0.05 * fold * s, r * np.cos(a))
        color = mix(rgb(PAPER_DARK), rgb(PAPER_LIGHT), np.clip(0.55 + 0.26 * fold + 0.15 * s, 0, 1))
        self._add(grid, 0, sheet_normals(grid), color, PAPER_M, arrive=0.45 * s * np.ones_like(a),
                  keep=(np.cos(a) > -0.55) & (s >= 0))

    def _ribbon(self) -> None:
        self._item(RIBBON_M)
        a = np.linspace(0, TAU, int(TAU * 0.5 / self.spacing), endpoint=False)[None]
        h = np.linspace(-1, 1, max(6, int(0.30 / self.spacing)))[:, None]
        band = surface_grid(0.40 * np.sin(a), 0.13 * h * np.ones_like(a), 0.40 * np.cos(a))
        tone = 0.6 + 0.3 * np.cos(h * 7) * np.ones_like(a)
        self._add(0, band, sheet_normals(band), mix(rgb(RIBBON_DARK), rgb(RIBBON_LIGHT), tone), RIBBON_M,
                  arrive=0.30 * np.abs(((a - math.pi) % TAU) / math.pi - 1.0) * np.ones_like(h))
        front = np.array([0.0, 0.02, 0.46])
        for sign in (-1, 1):
            loop = bezier([(0, 0, 0), (sign * 1.25, 0.95, 0.20), (sign * 1.75, -0.70, 0.34), (0, 0, 0.10)], 80)
            tail = bezier([(0, 0, 0.05), (sign * 0.35, -0.50, 0.42), (sign * 0.50, -1.15, 0.75),
                           (sign * 1.05, -2.05, 0.80)], 60)
            for path, width in ((loop, 0.14), (tail, 0.15)):
                n = int(path_length(path) / self.spacing * 1.2)
                t = np.linspace(0, 1, n)
                center = resample(path, n)
                flat = normalize(np.cross(np.gradient(center, axis=0), [0.0, 0.0, 1.0]))
                across = normalize(0.8 * flat + [0.0, 0.0, 0.5])
                v = np.linspace(-1, 1, max(7, int(2 * width / self.spacing * 1.2)))
                w = width * (0.35 + 0.65 * smoothstep(0, 0.2, t))
                grid = front + center[:, None] + across[:, None] * (w[:, None] * v[None])[..., None]
                tone = np.clip(0.55 + 0.35 * np.sin(9 * t + sign)[:, None] + 0.25 * np.abs(v)[None] ** 4, 0, 1)
                self._add(0, grid, sheet_normals(grid), mix(rgb(RIBBON_DARK), rgb(RIBBON_LIGHT), tone), RIBBON_M,
                          arrive=(0.32 + 0.68 * t)[:, None] * np.ones_like(v))
        ball = normalize(self.grain.normal(0, 1, (900, 3)))
        self._add(0, front + (0, 0, 0.08) + ball * (0.15, 0.14, 0.10), ball, RIBBON_LIGHT, RIBBON_M, arrive=0.28)

    def _stem(self, end: np.ndarray, radius: float, color, material: int) -> np.ndarray:
        end = end - KNOT
        path = bezier([(0, 0, 0), end * (0.15, 0.35, 0.15), end * (0.75, 0.68, 0.75), end], 40)
        pos, nrm = tube(path, radius, self.spacing)
        self._add(pos, 0, nrm, color, material)
        return path

    def _tulip(self, k: int, base: np.ndarray) -> None:
        self._item(TULIP_M, k / (len(TULIPS) - 1), base - KNOT)
        rng = self.rng
        size, deep, loose = rng.uniform(0.88, 1.10), rng.uniform(0.0, 0.55), rng.uniform(0.35, 1.0)
        path = self._stem(base, 0.055, STEM_COLOR, STEM_M)
        axis = normalize(normalize(path[-1] - path[-6]) + rng.uniform(-0.20, 0.20, 3) + (0, 0, 0.12))
        frame = flower_frame(axis, rng.uniform(0, TAU))
        knots = np.array((0.0, 0.14, 0.42, 0.75, 1.0))
        closed = np.array((0.04, 0.25, 0.35, 0.27, 0.08))
        opened = closed + loose * (np.array((0.04, 0.29, 0.43, 0.41, 0.35)) - closed)
        s = np.linspace(0, 1, int(1.25 * TULIP_HEIGHT / self.spacing))[:, None]
        u = np.linspace(-1, 1, int(1.15 / self.spacing))[None]
        outline = np.sin(math.pi * (0.15 + 0.62 * s)) ** 0.65 * (1 - s ** 6) ** 0.55
        for petal in range(6):
            outer = petal % 2 == 0
            turn, tall, lean, wave = rng.uniform(-0.10, 0.10), rng.uniform(0.93, 1.06), rng.uniform(-0.03, 0.05), rng.uniform(0, TAU)
            angle = TAU * petal / 6 + turn + math.radians(62) * outline * u
            grids = []
            for profile, flare in ((closed, 0.0), (opened, loose)):
                r = np.polyval(np.polyfit(knots, profile, 4), s) * TULIP_WIDTH
                r = r * ((1.07 if outer else 0.90) + 0.060 * u - 0.07 * u ** 2)
                r = r + lean * flare * s ** 2 + 0.020 * np.exp(-(u / 0.10) ** 2) * np.sin(math.pi * s)
                r = r + 0.010 * np.cos(u * 11) * np.sin(math.pi * s)
                r = r + (0.012 * np.sin(5 * u + wave) * np.abs(u) + 0.05 * flare * (1 - u ** 2)) * s ** 5
                height = TULIP_HEIGHT * tall * s * (1.0 if outer else 1.04) - 0.035 * flare * s ** 6
                grids.append(surface_grid(r * np.cos(angle), height, r * np.sin(angle)) * size @ frame)
            border = 0.70 + 0.07 * np.sin(17 * s + wave) + 0.05 * np.sin(31 * s + 2 * wave * np.sign(u)) - 0.30 * smoothstep(0.55, 1.0, s)
            flame = smoothstep(border + 0.20, border - 0.22, np.abs(u))
            color = mix(rgb(PETAL_PALE), rgb(PETAL_PINK), flame * (0.55 + 0.45 * smoothstep(1.0, 0.6, s)))
            heart = np.exp(-(u / (0.48 - 0.22 * s)) ** 2) * smoothstep(0.98, 0.40, s)
            color = mix(color, rgb(PETAL_DEEP), np.clip(0.72 * heart + deep * 0.45 * flame, 0, 1))
            vein = (0.5 + 0.5 * np.cos(u * 14 * (1 - 0.2 * s) + 0.5 * np.sin(5 * s + wave))) ** 3
            color = mix(color, rgb(PETAL_DEEP), 0.30 * vein * flame)
            color = mix(color, rgb(PETAL_PALE), 0.35 * np.exp(-(u / 0.07) ** 2) * smoothstep(0.95, 0.5, s) * smoothstep(0.1, 0.3, s))
            color = mix(color, rgb(PETAL_BASE), 0.85 * smoothstep(0.22, 0.02, s) * np.ones_like(u))
            if not outer:
                color = color * (0.92 - 0.34 * smoothstep(0.35, 0.95, np.abs(u)) * smoothstep(0.98, 0.70, s))[..., None]
            for _ in range(DEW_PER_PETAL if outer else 0):
                ds = (s - rng.uniform(0.25, 0.85)) * TULIP_HEIGHT
                du = (u - rng.uniform(-0.7, 0.7)) * 0.42
                drop = rng.uniform(0.026, 0.040)
                color = color * (1.0 - 0.30 * np.exp(-((ds + 0.9 * drop) ** 2 + du ** 2) / drop ** 2))[..., None]
                color = mix(color, rgb((255, 255, 255)), 0.92 * np.exp(-(ds ** 2 + du ** 2) / (0.75 * drop) ** 2))
            self._add(path[-1], grids[0], sheet_normals(grids[0]), color, TULIP_M, grids[1], sheet_normals(grids[1]))
        for j in range(7):
            out = np.array([math.cos(TAU * j / 6), 0.0, math.sin(TAU * j / 6)]) * (0.0 if j == 6 else 0.13)
            tall = 0.46 if j == 6 else 0.50
            line = np.array([out * 0.4, out + (0, tall * 0.5, 0), out * 1.15 + (0, tall, 0)]) * size @ frame
            pos, nrm = tube(line, (0.05, 0.05, 0.07) if j == 6 else (0.014, 0.018, 0.036), self.spacing)
            tint = np.where(np.linspace(0, 1, len(pos))[:, None, None] > 0.45, rgb(ANTHER_COLOR), rgb(PISTIL_COLOR))
            tint = rgb(PISTIL_COLOR) if j == 6 else tint
            self._add(path[-1], pos, nrm, np.broadcast_to(tint, pos.shape), STEM_M)

    def _leaf(self, k: int) -> None:
        rng = self.rng
        azimuth = TAU * k * 0.618
        reach = rng.uniform(0.7, 1.75)
        x, z = reach * math.sin(azimuth), reach * math.cos(azimuth) * 0.8
        end = np.array([x, dome_height(x, z) - rng.uniform(0.0, 0.55), z]) - KNOT
        self._item(LEAF_M, k / LEAF_COUNT, end)
        path = resample(bezier([(0, 0, 0), end * (0.2, 0.35, 0.2), end * (0.6, 0.75, 0.6), end], 60),
                        int(5.0 / self.spacing))
        t = np.linspace(0, 1, len(path))[:, None]
        v = np.linspace(-1, 1, int(0.55 / self.spacing))[None]
        out = normalize(np.array([x, 0.0, z]) + 1e-6)
        side = normalize(np.cross([0.0, 1.0, 0.0], out) + rng.uniform(-0.5, 0.5) * out)
        width = rng.uniform(0.17, 0.25) * np.sin(math.pi * np.clip(t, 0.0, 1.0) ** 1.5) ** 0.8
        grid = path[:, None] + side * (width * v)[..., None] + out * (0.10 * v ** 2 * np.ones_like(t))[..., None]
        tone = np.clip(0.20 + 0.60 * t - 0.30 * np.exp(-(v / 0.16) ** 2) + 0.12 * np.cos(v * 16), 0, 1)
        self._add(grid, 0, sheet_normals(grid), mix(rgb(LEAF_DARK), rgb(LEAF_LIGHT), tone), LEAF_M)

    def _spray(self, k: int) -> None:
        rng = self.rng
        azimuth, reach = TAU * k * 0.618, 1.85 * math.sqrt((k + 0.5) / SPRAY_COUNT)
        x, z = reach * math.sin(azimuth), reach * math.cos(azimuth) * (0.55 if math.cos(azimuth) > 0 else 0.85)
        x *= 0.82 if z > 0 else 1.0
        lift = 0.75 + 0.35 * rng.random() if z < -0.3 else 0.30 * rng.random() + 0.42
        end = np.array([x, dome_height(x, z) + lift, z])
        self._item(BLOSSOM_M, k / SPRAY_COUNT, end - KNOT)
        path = self._stem(end, 0.014, TWIG_COLOR, STEM_M)
        color = rgb(BLOSSOM_COLORS[rng.integers(len(BLOSSOM_COLORS))])
        ball = normalize(self.grain.normal(0, 1, (max(30, int(0.10 / self.spacing ** 2)), 3)))
        for j in range(BLOSSOMS_PER_SPRAY):
            root = path[int(len(path) * rng.uniform(0.80, 0.99))]
            end = root + normalize(rng.normal(0, 1, 3) + (0, 0.9, 0)) * rng.uniform(0.16, 0.44)
            twig = root + (end - root) * np.linspace(0, 1, max(4, int(0.5 / self.spacing)))[:, None]
            self._add(twig, 0, np.broadcast_to([0.0, 0.5, 0.8], twig.shape), rgb(TWIG_COLOR) * 0.9, STEM_M)
            self._add(end, ball * rng.uniform(0.032, 0.054), ball, color * rng.uniform(0.85, 1.05), BLOSSOM_M)

    def state(self, t: float, phase: float) -> tuple[np.ndarray, ...]:
        spans = {PAPER_M: PAPER_TIMES, RIBBON_M: RIBBON_TIMES, TULIP_M: TULIP_TIMES,
                 LEAF_M: TULIP_TIMES, BLOSSOM_M: SPRAY_TIMES}
        begin, end = np.array([spans[k] for k in self.kind]).T
        plant = np.isin(self.kind, (TULIP_M, LEAF_M, BLOSSOM_M))
        length = np.where(plant, ENTRY_FLIGHT, 1.0) * (end - begin)
        begin = begin + self.delay * (end - begin - length)
        grow = np.clip((t - begin) / length, 0, 1)
        glide = np.where(plant, (1.0 - grow) ** 2.4, 0.0)
        dip = np.where(plant, ENTRY_DIP * np.sin(math.pi * np.clip((grow - 0.62) / 0.38, 0, 1)) ** 2, 0.0)
        entry = self.heading * (ENTRY_DISTANCE * glide - dip)[:, None]
        entry[:, 0] += 0.16 * glide * np.sin(5.0 * grow + self.phase)
        grow = np.where(plant, grow > 0, np.where(self.kind == PAPER_M, smoothstep(0, 1, grow), grow))
        late = BLOOM_TIMES[0] + 0.35 * self.delay * (BLOOM_TIMES[1] - BLOOM_TIMES[0])
        bloom = smoothstep(0, 1, (t - late) / (0.65 * (BLOOM_TIMES[1] - BLOOM_TIMES[0])))
        bloom = bloom * (1.0 - BREATH * (0.5 - 0.5 * np.cos(phase + self.phase * 0.3)))
        sway = SWAY * np.stack([np.sin(2 * phase + self.phase), 0 * self.phase, np.cos(phase + self.phase)], axis=1)
        return grow, bloom, (sway * (1.0 - glide)[:, None]).astype(np.float32), entry.astype(np.float32)

    def positions(self, t: float, phase: float, chosen: np.ndarray):
        grow, bloom, sway, entry = self.state(t, phase)
        grow_one = grow.astype(np.float32)[self.item]
        ids = chosen
        if t < 1:
            part = grow_one[ids]
            ids = ids[(part > 0.0) & (self.arrive[ids] <= 1.25 * part)]
        item, part = self.item[ids], grow_one[ids][:, None]
        offset = self.offset[ids]
        paper = self.material[ids] == PAPER_M
        rise = 1.0
        if t < 1:
            spread = (0.30 + 0.70 * part[:, 0]) * paper + ~paper
            rise = np.stack([spread, np.ones_like(spread), spread], axis=1)
        opened = bloom.astype(np.float32)[item][:, None]
        pos = KNOT.astype(np.float32) + offset * rise + (self.local[ids] + self.opening[ids] * opened)
        pos += sway[item] * self.bend[ids][:, None]
        if t < 1:
            pos += entry[item]
        fresh = np.zeros(len(ids), np.float32)
        if t < 1:
            edge = np.exp(-(1.25 * part[:, 0] - self.arrive[ids]) / 0.07) * smoothstep(1.0, 0.8, part[:, 0])
            inner = 0.75 * opened[:, 0] * (1.0 - opened[:, 0]) * (self.material[ids] == TULIP_M)
            fresh = GROW_GLOW * np.where(paper, edge, inner * smoothstep(1.0, 0.85, t))
        return ids, pos.astype(np.float32), opened, fresh, float(bloom[self.kind == TULIP_M].mean())


class Petals:
    ROWS, COLS = 13, 10

    def __init__(self):
        rng = np.random.default_rng(SEED + 3)
        n = PETAL_COUNT
        s, u = np.linspace(0, 1, self.ROWS)[:, None], np.linspace(-1, 1, self.COLS)[None]
        width = 0.40 * np.sin(math.pi * (0.10 + 0.82 * s)) ** 0.7
        grid = surface_grid(width * u, 0.16 * u ** 2 + 0.22 * (s - 0.5) ** 2, s - 0.5)
        self.shape = grid.reshape(-1, 3).astype(np.float32)
        self.normal = sheet_normals(grid).reshape(-1, 3).astype(np.float32)
        tone = mix(rgb(PETAL_BASE), rgb(PETAL_PINK), smoothstep(0.0, 0.35, s) * np.ones_like(u))
        tone = mix(tone, rgb(PETAL_PALE), 0.7 * np.abs(u) ** 2 * np.ones_like(s)).reshape(-1, 3)
        self.color = (tone[None] * rng.uniform(0.82, 1.05, (n, 1, 1))).reshape(-1, 3).astype(np.float32)
        self.size = rng.uniform(*PETAL_SIZE, n)
        self.axis = normalize(rng.normal(0, 1, (n, 3)))
        self.angle, self.drift = rng.uniform(0, TAU, (2, n))
        self.spin = rng.integers(2, 5, n)
        self.launch = np.linspace(0.0, 1.0 - VORTEX_FLIGHT, n)[rng.permutation(n)]
        self.around = TAU * (np.arange(n) % VORTEX_ARMS) / VORTEX_ARMS + rng.normal(0, 0.16, n)
        self.spread = rng.uniform(0.92, 1.14, n)
        self.start = (np.arange(n) * 0.618) % 1.0
        side = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        self.home = side * rng.uniform(0.2, 1.0, n) ** 0.6 * VIEW_WIDTH * 0.52
        self.depth = np.where(np.arange(n) % 4 == 0, 2.7, -3.2)

    def points(self, t: float, phase: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        count = PETAL_COUNT if t < 1 else FALLING_PETALS
        pick = np.arange(count)
        fall = (self.start[:count] + phase / TAU) % 1.0
        x = self.home[:count] + 0.40 * np.sin(phase + self.drift[:count]) + 0.14 * np.sin(3 * phase + self.drift[:count])
        pos = np.stack([x, 5.7 - 11.6 * fall, self.depth[:count]], axis=1)
        size = self.size[:count] * smoothstep(0.0, 0.03, fall) * smoothstep(1.0, 0.97, fall)
        angle = self.angle[:count] + self.spin[:count] * phase
        if t < 1:
            p = np.clip((t - self.launch) / VORTEX_FLIGHT, 0.0, 1.0)
            orbit = self.around + TAU * VORTEX_TURNS * p ** 0.85
            radius = self.spread * (1.30 + 2.30 * p ** 0.75)
            tilt, height, toward = math.radians(CAMERA_TILT), -5.4 + 11.6 * p ** 1.15, radius * np.cos(orbit)
            swirl = np.stack([radius * np.sin(orbit), height * math.cos(tilt) - toward * math.sin(tilt),
                              height * math.sin(tilt) + toward * math.cos(tilt)], axis=1)
            settle = smoothstep(0.50, 1.0, t) * (pick < FALLING_PETALS)
            pos = mix(swirl, pos, settle)
            size = size * settle + self.size * smoothstep(0.0, 0.08, p) * smoothstep(1.0, 0.94, p) * (1 - settle)
            size = size * np.where(pick < FALLING_PETALS, smoothstep(0.15, 0.9, np.abs(2 * settle - 1)), 1.0)
            angle = angle + 5.0 * p
        size = size * (1.0 - smoothstep(0.2, -0.5, pos[:, 0]) * smoothstep(-4.0, -4.7, pos[:, 1]))
        pick = np.flatnonzero(size > 0.01)
        axis, c, s = self.axis[pick], np.cos(angle[pick])[:, None, None], np.sin(angle[pick])[:, None, None]
        zero = np.zeros(len(pick))
        cross = np.array([[zero, -axis[:, 2], axis[:, 1]], [axis[:, 2], zero, -axis[:, 0]],
                          [-axis[:, 1], axis[:, 0], zero]]).transpose(2, 0, 1)
        spin = np.eye(3) * c + cross * s + axis[:, :, None] * axis[:, None, :] * (1 - c)
        world = (self.shape @ spin.transpose(0, 2, 1)) * size[pick][:, None, None] + pos[pick][:, None]
        normal = self.normal @ spin.transpose(0, 2, 1)
        ids = (pick[:, None] * len(self.shape) + np.arange(len(self.shape))).ravel()
        return ids, world.reshape(-1, 3).astype(np.float32), normal.reshape(-1, 3).astype(np.float32)


class Scene:
    def __init__(self, width: int, height: int, cell_w: int, cell_h: int):
        self.cell_w, self.cell_h = cell_w, cell_h
        self.cols, self.rows = math.ceil(width / cell_w), math.ceil(height / cell_h)
        self.cx, self.cy = width / 2, height / 2
        self.focal = width * CAMERA_DISTANCE / VIEW_WIDTH
        self.bouquet = Bouquet(0.97 * cell_w / self.focal * CAMERA_DISTANCE)
        self.petals = Petals()
        self.fixed = len(self.bouquet.item)
        self.color = np.concatenate([self.bouquet.color, self.petals.color])
        self.material = np.concatenate([self.bouquet.material, np.full(len(self.petals.color), PETAL_M, np.int8)])
        turns = np.linspace(0, TAU, VISIBILITY_VIEWS, endpoint=False)
        self.visible = self._find_visible([(1.0, phase) for phase in turns], 0.12)
        moments = np.linspace(0.04, 1.0, INTRO_VIEWS)
        self.forming = self._find_visible([(t, TAU * (t - 1.0) * INTRO_SECONDS / LOOP_SECONDS) for t in moments], 0.22)

    def _find_visible(self, moments: list[tuple[float, float]], slack: float) -> np.ndarray:
        seen = np.zeros(self.fixed, bool)
        for t, phase in moments:
            ids, pos, *_ = self.bouquet.positions(t, phase, np.arange(self.fixed))
            cell, depth, inside = self._cells(pos @ self.view(phase))
            near = self._nearest(cell[inside], depth[inside])
            seen[ids[inside & (depth <= near[cell] + slack)]] = True
        return np.flatnonzero(seen)

    def _cells(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y, depth = self.project(pos)
        col, row = np.floor(x / self.cell_w).astype(np.int64), np.floor(y / self.cell_h).astype(np.int64)
        inside = (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows)
        return np.where(inside, row * self.cols + col, 0), depth, inside

    def _nearest(self, cell: np.ndarray, depth: np.ndarray) -> np.ndarray:
        near = np.full(self.rows * self.cols, np.inf, np.float32)
        np.minimum.at(near, cell, depth)
        return near

    def view(self, phase: float) -> np.ndarray:
        yaw, tilt = math.radians(TURN_ANGLE) * math.sin(phase), math.radians(CAMERA_TILT)
        cy, sy, cx, sx = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
        pitch = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        return (pitch @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])).T.astype(np.float32)

    def project(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        depth = CAMERA_DISTANCE - pos[..., 2]
        scale = self.focal / depth
        return self.cx + scale * pos[..., 0], self.cy - scale * (pos[..., 1] - CENTER_HEIGHT), depth

    def render(self, phase: float, t: float):
        bouquet, turn = self.bouquet, self.view(phase)
        ids, pos, opened, fresh, bloom = bouquet.positions(t, phase, self.visible if t >= 1 else self.forming)
        loose_ids, loose_pos, loose_nrm = self.petals.points(t, phase)
        solid = len(ids)
        pos = np.concatenate([pos @ turn, loose_pos])
        ids = np.concatenate([ids, self.fixed + loose_ids])
        fresh = np.concatenate([fresh, np.full(len(loose_ids), 0.14 * (1.0 - smoothstep(0.6, 1.0, t)))])
        cell, depth, inside = self._cells(pos)
        total = self.rows * self.cols
        near = self._nearest(cell[inside], depth[inside])
        front = np.flatnonzero(inside & (depth <= near[cell] + 0.045))
        edge = np.searchsorted(front, solid)
        held, loose = front[:edge], front[edge:] - solid
        ids, pos, cell, depth, fresh = ids[front], pos[front], cell[front], depth[front], fresh[front]
        own = ids[:edge]
        nrm = (bouquet.nrm[own] + (bouquet.nrm_open[own] - bouquet.nrm[own]) * opened[held]) @ turn
        shade = self._shade(ids, pos, normalize(np.concatenate([nrm, loose_nrm[loose]])), phase)
        shade = shade + rgb(GLOW_COLOR) * fresh[:, None]
        count = np.maximum(np.bincount(cell, minlength=total), 1)
        color = np.stack([np.bincount(cell, shade[:, k], minlength=total) / count for k in range(3)], axis=1)
        material = np.zeros(total, np.int64)
        first = depth == near[cell]
        material[cell[first]] = self.material[ids[first]]
        shape = (self.rows, self.cols)
        near = near.reshape(shape)
        color = color.reshape(*shape, 3) * self._contact(near, material.reshape(shape) == PETAL_M)[..., None] * BRIGHTNESS
        color *= 0.55 + 0.45 * smoothstep(0.0, 0.7, t)
        color *= 255.0 / np.maximum(color.max(axis=2, keepdims=True), 255.0)
        return np.clip(color, 0, 255), material.reshape(shape), bloom

    def _shade(self, ids: np.ndarray, pos: np.ndarray, nrm: np.ndarray, phase: float) -> np.ndarray:
        view = normalize(np.array([0.0, 0.0, CAMERA_DISTANCE], np.float32) - pos)
        facing = np.einsum("ij,ij->i", nrm, view)
        nrm = nrm * np.where(facing < 0, -1.0, 1.0)[:, None]
        diffuse = np.maximum((nrm @ KEY_LIGHT + 0.30) / 1.30, 0.0)
        mirror = np.maximum(np.einsum("ij,ij->i", nrm, normalize(KEY_LIGHT + view)), 0.0)
        material = self.material[ids]
        shine = np.array([0, 0.10, 0.08, 0.12, 0.05, 0.08, 0.40, 0.10])[material]
        ambient = np.array([0, 0.50, 0.42, 0.36, 0.66, 0.42, 0.50, 0.60])[material]
        across = pos[:, 0] * 0.80 + pos[:, 1] * 0.60 - pos[:, 2] * 0.25 + SUN_DRIFT * math.sin(phase)
        sun = smoothstep(-0.35, 0.35, np.sin(across * 1.55 + 0.9) + 0.45)
        through = np.maximum(-(nrm @ KEY_LIGHT), 0.0) * np.isin(material, (TULIP_M, PETAL_M, LEAF_M))
        light = (ambient + (1.12 - ambient) * diffuse + TRANSLUCENCY * through) * (1.0 - SUN_SHADOW * (1.0 - sun))
        color = self.color[ids] * light[:, None] * mix(rgb(SHADE_COLOR), rgb(SUN_COLOR), sun) / 255.0
        return color + (255.0 * shine * sun * mirror ** 20)[:, None]

    def _contact(self, near: np.ndarray, loose: np.ndarray) -> np.ndarray:
        filled = np.where(np.isfinite(near) & ~loose, near, 99.0)
        padded = np.pad(filled, 1, constant_values=99.0)
        closest = np.minimum.reduce([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]])
        depth = np.minimum(filled, CAMERA_DISTANCE + 3.0)
        radius = max(2, round(0.16 / VIEW_WIDTH * self.cols))
        around = box_blur(box_blur(depth, radius, 1), max(1, round(radius * self.cell_w / self.cell_h)), 0)
        soft = 1.0 - OCCLUSION * smoothstep(0.02, 0.85, depth - around)
        return np.where(loose, 1.0, soft * (1.0 - OUTLINE * smoothstep(0.06, 0.35, filled - closest)))


def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    return pygame.font.Font(pygame.font.match_font(FONT_NAMES, bold=bold), size)


class Painter:
    def __init__(self, width: int, height: int):
        self.k = width / WIDTH
        self.size = (width, height)
        self.canvas = pygame.Surface(self.size, 0, 32)
        size = max(8, round(CHAR_SIZE * self.k))
        font = load_font(size, BOLD)
        self.cell_w = font.size("0")[0]
        self.cell_h = max(1, round(size * LINE_HEIGHT))
        self.hud_font = load_font(max(11, round(HUD_SIZE * self.k)))
        self.scene = Scene(width, height, self.cell_w, self.cell_h)
        self.grid_size = (self.scene.cols * self.cell_w, self.scene.rows * self.cell_h)
        self.mask = pygame.Surface(self.grid_size, 0, 32)
        self._build_atlas(font)
        rng = np.random.default_rng(SEED + 1)
        self.grain = rng.random((108, 192, 1))
        x, y = np.meshgrid(np.linspace(0, 1, 108), np.linspace(0, HEIGHT / WIDTH, 192), indexing="ij")
        self.ray_map = (np.arctan2(y + 0.20, x + 0.25), smoothstep(2.0, 0.25, np.hypot(x + 0.25, y + 0.20)),
                        np.exp(-((x - 0.5) ** 2 / 0.16 + (y - 0.72) ** 2 / 0.30)))
        self.dust = rng.random((DUST_COUNT, 4))
        self.dust_speed = rng.integers(1, 3, DUST_COUNT)
        dust_font = load_font(max(8, round(DUST_SIZE * self.k)))
        self.dust_glyphs = [dust_font.render(ch, True, DUST_COLOR).convert_alpha() for ch in ".+*"]

    def _build_atlas(self, font: pygame.font.Font) -> None:
        chars = sorted(set("".join(t for group in TOKENS for t in group)))
        self.blank = chars.index(" ")
        self.atlas = np.zeros((len(chars), self.cell_w, self.cell_h), np.uint32)
        for i, ch in enumerate(chars):
            cell = pygame.Surface((self.cell_w, self.cell_h), 0, 32)
            glyph = font.render(ch, True, (255, 255, 255))
            cell.blit(glyph, (0, (self.cell_h - glyph.get_height()) // 2))
            ink = pygame.surfarray.array3d(cell)[:, :, 0] / 255.0
            gray = np.rint(255 * (CELL_FILL + (1 - CELL_FILL) * ink)).astype(np.uint32)
            self.atlas[i] = gray * 0x010101
        flat = [t for group in TOKENS for t in group]
        self.token_len = np.array([len(t) for t in flat])
        self.tokens = np.zeros((len(flat), max(self.token_len)), np.int64)
        for i, text in enumerate(flat):
            self.tokens[i, :len(text)] = [chars.index(c) for c in text]

    def draw(self, seconds: float) -> pygame.Surface:
        phase = TAU * (seconds - INTRO_SECONDS) / LOOP_SECONDS
        t = seconds / INTRO_SECONDS if INTRO_SECONDS > 0 else 1.0
        color, material, bloom = self.scene.render(phase, min(t, 1.0))
        rows, cols = np.indices(material.shape)
        light = color @ np.array([0.30, 0.59, 0.11])
        token = material * 3 + (light > 52).astype(int) + (light > 118)
        char = self.tokens[token, (cols + 5 * rows) % self.token_len[token]]
        char[light < 6] = self.blank

        pixels = self.atlas[char.T].transpose(0, 2, 1, 3).reshape(self.grid_size)
        pygame.surfarray.blit_array(self.mask, pixels)
        tint = pygame.surfarray.make_surface(color.astype(np.uint8).transpose(1, 0, 2))
        tint = pygame.transform.scale(tint, self.grid_size).convert(self.mask)
        self.mask.blit(tint, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        self._draw_rays(phase, min(t, 1.0))
        self.canvas.blit(self.mask, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        self._draw_dust(phase, min(t, 1.0), material)
        self._draw_hud(bloom, int((char != self.blank).sum()))
        return self.canvas

    def _draw_rays(self, phase: float, t: float) -> None:
        angle, fade, halo = self.ray_map
        shafts = 0.5 + 0.28 * np.sin(angle * 23 + 0.9 * np.sin(phase)) + 0.22 * np.sin(angle * 41 - 1.3 * np.sin(phase + 1.0))
        beams = np.clip(shafts, 0, 1) ** 2 * fade
        glow = RAY_LIGHT * float(smoothstep(0.15, 0.95, t)) * (0.75 * beams + 0.55 * halo)
        color = np.maximum(glow[..., None] * rgb(RAY_COLOR), rgb(BACKGROUND)) + self.grain
        small = pygame.surfarray.make_surface(np.clip(color, 0, 255).astype(np.uint8)).convert(self.canvas)
        pygame.transform.smoothscale(small, self.size, self.canvas)

    def _draw_dust(self, phase: float, t: float, material: np.ndarray) -> None:
        turn = phase / TAU
        for (x, y, offset, glow), speed in zip(self.dust, self.dust_speed):
            at = (y - speed * turn) % 1.0
            px = (x + 0.02 * math.sin(phase + TAU * offset)) * self.size[0]
            py = at * self.size[1]
            row, col = int(py // self.cell_h), int(px // self.cell_w)
            if not (0 <= row < material.shape[0] and 0 <= col < material.shape[1]) or material[row, col]:
                continue
            shine = (0.5 + 0.5 * math.sin(3 * phase + TAU * glow)) ** 2 * math.sin(math.pi * at)
            glyph = self.dust_glyphs[int(glow * 3)]
            glyph.set_alpha(int(255 * shine * smoothstep(0.3, 1.0, t)))
            self.canvas.blit(glyph, glyph.get_rect(center=(round(px), round(py))))

    def _draw_hud(self, bloom: float, letters: int) -> None:
        font, margin = self.hud_font, round(HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        lines = ((USERNAME, HUD_COLOR),
                 (f"tulips {len(TULIPS)}   bloom {bloom:4.0%}", HUD_DIM),
                 (f"letters {letters:,}", HUD_DIM))
        top = self.size[1] - margin - line * len(lines)
        for i, (s, color) in enumerate(lines):
            self.canvas.blit(font.render(s, True, color), (margin, top + i * line))


class Exporter:
    MODES = {
        "lossless": ("libx264rgb", "rgb24", ["-qp", "0", "-preset", "veryfast"]),
        "social": ("libx264", "yuv420p",
                   ["-crf", "20", "-preset", "medium", "-movflags", "+faststart"]),
    }

    def __init__(self, mode: str):
        import imageio.v2 as imageio
        codec, pixfmt, params = self.MODES[mode]
        self.total = round((INTRO_SECONDS + LOOP_SECONDS) * FPS)
        self.index = 0
        script = Path(__file__).resolve()
        suffix = "" if mode == "social" else f"_{mode}"
        folder = script.parents[1] / VIDEO_FOLDER
        folder.mkdir(exist_ok=True)
        self.path = folder / f"{script.stem}{suffix}.mp4"
        self.temp = self.path.with_suffix(".part.mp4")
        self.writer = imageio.get_writer(str(self.temp), fps=FPS, codec=codec, quality=None,
                                         pixelformat=pixfmt, macro_block_size=2,
                                         ffmpeg_params=params)

    def step(self, painter: Painter) -> bool:
        canvas = painter.draw(self.index / FPS)
        self.writer.append_data(pygame.surfarray.array3d(canvas).swapaxes(0, 1).copy())
        self.index += 1
        if self.index < self.total:
            return False
        self.writer.close()
        self.temp.replace(self.path)
        return True

    def cancel(self) -> None:
        self.writer.close()
        self.temp.unlink(missing_ok=True)


def start_export(mode: str) -> Exporter | None:
    try:
        return Exporter(mode)
    except ImportError:
        print('Video kaydı için: py -m pip install "imageio[ffmpeg]"')
    except (OSError, RuntimeError) as err:
        print(f"Kayıt başlatılamadı: {err}")
    return None


def open_window(width: int, height: int) -> pygame.Surface:
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desk_w * 0.95 / width, desk_h * 0.88 / height)
    return pygame.display.set_mode((round(width * fit), round(height * fit)), pygame.RESIZABLE)


def fit_size(window: pygame.Surface, width: int, height: int) -> tuple[int, int]:
    w, h = window.get_size()
    fit = min(w / width, h / height)
    return max(160, round(width * fit)), max(284, round(height * fit))


def present(window: pygame.Surface, canvas: pygame.Surface, size: tuple[int, int]) -> None:
    if canvas.get_size() != size:
        canvas = pygame.transform.smoothscale(canvas, size)
    w, h = window.get_size()
    window.fill(BACKGROUND)
    window.blit(canvas, ((w - size[0]) // 2, (h - size[1]) // 2))
    pygame.display.flip()


def run_interactive(width: int, height: int) -> None:
    window = open_window(width, height)
    title = Path(__file__).name
    pygame.display.set_caption(title)
    painter = Painter(*fit_size(window, width, height))
    export_painter: Painter | None = None
    clock = pygame.time.Clock()
    seconds, paused = 0.0, False
    exporter: Exporter | None = None
    clock.tick()

    while True:
        for event in pygame.event.get():
            escape = event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            if event.type == pygame.QUIT or (escape and exporter is None):
                if exporter:
                    exporter.cancel()
                return
            if event.type != pygame.KEYDOWN:
                continue
            if escape:
                exporter.cancel()
                exporter = None
                pygame.display.set_caption(f"{title} - kayıt iptal edildi")
            elif exporter is None:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    seconds = 0.0
                elif event.key == pygame.K_s:
                    exporter = start_export("social" if event.mod & pygame.KMOD_SHIFT else "lossless")
                    if exporter is None:
                        pygame.display.set_caption(f"{title} - kayıt başlatılamadı (terminale bakın)")

        size = fit_size(window, width, height)
        if exporter:
            export_painter = export_painter or Painter(width, height)
            done = exporter.step(export_painter)
            pygame.display.set_caption(f"{title} - kayıt {exporter.index}/{exporter.total}")
            if done:
                print(f"Kaydedildi: {exporter.path}")
                pygame.display.set_caption(f"{title} - kaydedildi: {exporter.path.name}")
                exporter = None
            present(window, export_painter.canvas, size)
            clock.tick()
            continue

        dt = min(clock.tick(FPS) / 1000.0, 0.1)
        if not paused:
            seconds += dt
        if painter.size != size:
            painter = Painter(*size)
        canvas = painter.draw(seconds)
        present(window, canvas, size)


def run_export(width: int, height: int, mode: str) -> None:
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    exporter = start_export(mode)
    if exporter is None:
        raise SystemExit(1)
    try:
        painter = Painter(width, height)
        while not exporter.step(painter):
            print(f"\rkare {exporter.index}/{exporter.total}", end="", flush=True)
    except BaseException:
        exporter.cancel()
        raise
    print(f"\nKaydedildi: {exporter.path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gün batımında pembe lale buketi")
    parser.add_argument("--scale", type=float, default=VIDEO_SCALE, help="tuval ölçeği (2 = 4K)")
    parser.add_argument("--export", choices=tuple(Exporter.MODES), help="tam döngüyü kaydet ve çık")
    args = parser.parse_args()
    if not 0.2 <= args.scale <= 4.0:
        parser.error("--scale 0.2 ile 4 arasında olmalı")
    width, height = (2 * round(v * args.scale / 2) for v in (WIDTH, HEIGHT))

    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.init()
    try:
        if args.export:
            run_export(width, height, args.export)
        else:
            run_interactive(width, height)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
