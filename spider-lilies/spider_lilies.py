"""Red spider lilies in the rain, drawn with nothing but letters.

Every petal, stone, blade of grass and raindrop says "i love you",
in 18 languages. No 3D software: this file is the whole thing.

    pip install numpy numba pillow imageio-ffmpeg

    python spider_lilies.py                 the film, 1080 x 1920, 15 s
    python spider_lilies.py --draft         the same, small and quick
    python spider_lilies.py --still 12.5    one moment, as a PNG

Inspired by a reel by @pythvisuals. The code here is its own.
"""
import argparse
import io
import keyword
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import tokenize
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont

# ---- change these ----
RED = (1.00, 0.017, 0.022)
GOLD = (1.00, 0.40, 0.07)
STEM = (0.080, 0.215, 0.022)
ROOT = (0.48, 0.085, 0.018)
GRASS = (0.011, 0.130, 0.038)
EARTH = (0.046, 0.024, 0.023)
STONE = (0.085, 0.108, 0.172)
VEIL = (0.019, 0.016, 0.043)
RAIN = (0.50, 0.66, 0.95)
HOT = (1.00, 0.13, 0.035)          # the colour of a letter just written

SECONDS, FPS = 15.0, 30
RAIN_PER_SECOND = 3.6
SEED = 7

LOVE = [
    "i love you", "te amo", "je t'aime", "ich liebe dich", "ti amo",
    "eu te amo", "я люблю тебя", "я кохаю тебе", "σ'αγαπώ",
    "seni seviyorum", "kocham cię", "ik hou van jou", "jag älskar dig",
    "aku cinta kamu", "anh yêu em", "愛してる", "사랑해", "我爱你",
]

# root x z, head x y z, size, when it starts to grow
FLOWERS = [
    ((0.20, 0.10), (0.12, 2.62, 0.30), 1.00, -2.35),
    ((-0.32, 0.00), (-1.00, 3.50, -0.20), 1.02, 1.55),
    ((0.50, -0.05), (1.42, 3.28, -0.35), 1.00, 2.50),
    ((-0.66, 0.25), (-2.18, 1.95, 0.25), 0.98, 3.20),
    ((0.78, 0.15), (2.02, 1.62, 0.40), 0.94, 4.00),
    ((0.06, -0.50), (0.34, 4.05, -0.90), 0.96, 4.90),
    ((1.80, -1.50), (2.72, 2.62, -1.40), 0.90, 5.50),
    ((-1.50, -1.60), (-2.36, 2.98, -1.60), 0.86, 6.00),
]

# time, looking at x y z, from how far, turned by, raised by (degrees)
CAMERA = [
    (0.0, 0.26, 2.84, 0.30, 1.20, -18, -3),
    (1.0, 0.20, 2.76, 0.30, 1.62, -12, 0),
    (2.0, 0.12, 2.26, 0.20, 3.00, -6, 5),
    (3.2, 0.05, 1.62, 0.10, 4.70, -3, 8),
    (5.0, 0.00, 1.20, 0.00, 6.60, 1, 9),
    (7.0, 0.00, 0.82, 0.00, 8.60, 4, 9),
    (9.2, 0.00, 0.42, 0.00, 10.9, 4, 8.5),
    (12.0, 0.00, 0.36, 0.00, 11.3, 1, 8.5),
    (15.0, 0.00, 0.34, 0.00, 11.5, -3, 8.5),
]


# ---- letters ----
TALL, WIDE = 64, 44                # one letter cell, in atlas dots
ASPECT = WIDE / TALL
LATIN = ["DejaVuSansMono-Bold.ttf", "consolab.ttf", "Menlo.ttc",
         "LiberationMono-Bold.ttf", "courbd.ttf"]
ASIAN = ["wqy-zenhei.ttc", "NotoSansCJK-Bold.ttc", "malgunbd.ttf",
         "AppleSDGothicNeo.ttc", "msyhbd.ttc", "YuGothB.ttc",
         "Arial Unicode.ttf", "ipag.ttf"]
FOLDERS = ["/usr/share/fonts", "/usr/local/share/fonts",
           "/System/Library/Fonts", "/Library/Fonts", "C:/Windows/Fonts",
           str(Path.home() / ".fonts"), str(Path.home() / "Library/Fonts")]


def find_fonts(names, size):
    """Those of these fonts that this computer has, in this order."""
    have = {}
    for folder in FOLDERS:
        for at, _, files in os.walk(folder):
            for name in files:
                have.setdefault(name, os.path.join(at, name))
    return [ImageFont.truetype(have[n], size) for n in names if n in have]


def draws(font, letter):
    """Whether the font has this letter, or only an empty box for it."""
    box = font.getmask("\U0010fffe")
    mask = font.getmask(letter)
    return mask.size != box.size or bytes(mask) != bytes(box)


class Letters:
    """All the letters as pictures, and one long tape of sentences."""

    def __init__(self):
        latin, asian = find_fonts(LATIN, 60), find_fonts(ASIAN, 43)
        if not latin:
            raise SystemExit(f"None of these fonts found: {LATIN}")
        chosen = {" ": latin[0]}
        for letter in sorted(set("".join(LOVE)) - {" "}):
            fonts = asian if ord(letter) > 0x2000 else latin
            fits = [f for f in fonts if draws(f, letter)]
            if fits:
                chosen[letter] = fits[0]
        said = [s for s in LOVE if all(c in chosen for c in s)]
        if len(said) < len(LOVE):
            print("no font for:", set(LOVE) - set(said))

        self.number = {c: i for i, c in enumerate(chosen)}
        sheet = np.zeros((4, len(chosen), TALL, WIDE), np.float32)
        for letter, i in self.number.items():
            cell = Image.new("L", (WIDE, TALL))
            pen, font = ImageDraw.Draw(cell), chosen[letter]
            if font in latin:
                pen.text((WIDE / 2, 49), letter, 255, font, anchor="ms")
            else:
                pen.text((WIDE / 2, TALL / 2), letter, 255, font,
                         anchor="mm")
            for level in range(4):     # smaller and smaller copies
                size = (WIDE >> level, TALL >> level)
                small = cell.resize(size, Image.Resampling.BOX)
                sheet[level, i, :size[1], :size[0]] = np.asarray(small)
        self.sheet = sheet / 255

        rng = np.random.default_rng(SEED)
        self.phrases = [[self.number[c] for c in s] for s in said]
        tape, gain = [], []
        for _ in range(40):
            for k in rng.permutation(len(self.phrases)):
                line = self.phrases[k] + [0]
                tape += line
                gain += [rng.choice([0.55, 0.8, 1.0, 1.5])] * len(line)
        self.tape, self.gain = np.array(tape), np.array(gain)

    def write(self, rng, shape):
        """Fill rows with text. Shape is (..., along, across)."""
        *many, along, across = shape
        start = rng.integers(len(self.tape), size=(*many, 1, across))
        at = (start + np.arange(along)[:, None]) % len(self.tape)
        return self.tape[at], self.gain[at]


# ---- small maths ----
def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def rgb(c):
    return np.array(c, np.float64)


def wobble(x, seed, steps=(1.0, 2.3, 4.1)):
    """A smooth random line that stays between about -1 and 1."""
    return sum(np.sin(x * k * 1.7 + seed * (i + 1.3) * 2.1) / (i + 1)
               for i, k in enumerate(steps)) / 1.8


def back_shore(x):
    return -3.1 + 0.060 * x * x + 0.55 * wobble(x * 0.8, 3.1)


def near_shore(x):
    return (8.1 - 1.5 * np.minimum(np.abs(x + 0.1), 1.7) ** 1.15
            + 0.12 * wobble(x * 2.4, 8.7))


def weave(grid):
    """A grid of points becomes cells: middle, half across, half up."""
    a, b = grid[..., :-1, :-1, :], grid[..., 1:, :-1, :]
    c, d = grid[..., :-1, 1:, :], grid[..., 1:, 1:, :]
    return (a + b + c + d) / 4, (b - a + d - c) / 4, (c - a + d - b) / 4


LIGHT = unit(np.array([-0.35, 0.75, 0.62]))


def lit(U, V, low=0.34):
    """How much light a cell catches, from either side."""
    return low + (1 - low) * np.abs(unit(np.cross(U, V)) @ LIGHT)


class Page:
    """Collects cells until they are painted."""

    def __init__(self, t):
        self.t, self.parts = t, []

    def add(self, grid, text, color, born=None, paper=0.15, shade=True,
            heat=1.0):
        glyph, gain = text
        P, U, V = weave(grid)
        light = lit(U, V) if shade else np.ones(glyph.shape)
        color = np.broadcast_to(color, P.shape) * light[..., None]
        ink = color * (gain * 2.9)[..., None]
        back = color * paper
        if born is not None:       # new letters are hot and small
            age = self.t - np.broadcast_to(born, glyph.shape)
            hot = np.exp(-np.maximum(age, 0) / 0.55)[..., None]
            ink = ink * (1 - hot) + rgb(HOT) * 2.3 * heat * hot
            back = back * (1 - hot) + rgb(HOT) * 0.09 * heat * hot
            pop = ease(age / 0.16)[..., None]
            keep = age > 0
            P, U, V = P[keep], (U * pop)[keep], (V * pop)[keep]
            ink, back, glyph = ink[keep], back[keep], glyph[keep]
        self.parts.append([np.reshape(a, (-1, 3)).astype(np.float32)
                           for a in (P, U, V, ink, back)]
                          + [np.ravel(glyph).astype(np.int32)])

    def cells(self):
        return [np.concatenate(a) for a in zip(*self.parts)]


def ribbon(line, half, eye):
    """A flat strip along each line that always faces the eye."""
    along = np.gradient(line, axis=-2)
    side = unit(np.cross(along, line - eye)) * half[..., None]
    return np.stack([line + side, line - side], axis=-2)


# ---- the flower ----
class Flower:
    FLORETS, PETALS, THREADS = 6, 6, 7
    ROWS = 4

    def __init__(self, letters, number):
        root, head, size, start = FLOWERS[number]
        rng = np.random.default_rng(SEED * 100 + number)
        self.size, self.start = size, start
        self.sway = rng.uniform(0, 6.28, 2)
        self.stalk(letters, rng, np.array([root[0], 0, root[1]]),
                   np.array(head))

        n = self.FLORETS * self.PETALS
        around = np.arange(self.FLORETS) * 2 * np.pi / self.FLORETS
        around += rng.normal(0, 0.12, self.FLORETS)
        self.tilt = np.radians(rng.uniform(52, 80, self.FLORETS))
        self.out = (np.cos(around), np.sin(around))

        spread = np.arange(self.PETALS) * np.pi / 3
        self.spin = spread + rng.uniform(0, 1, (self.FLORETS, 1))
        self.long = rng.uniform(0.70, 0.94, n) * size
        self.curl = rng.uniform(0.80, 1.18, n)
        self.wave = rng.uniform(0, 6.28, n)
        self.late = rng.uniform(0, 0.45, n)
        self.bend = rng.uniform(-0.28, 0.28, n)
        self.twist = rng.uniform(-1.3, 1.3, n)
        self.tint = rng.uniform(0.55, 1.15, n)
        row = 0.104 * size / self.ROWS
        self.cols = int(0.82 * size / (row * ASPECT))
        self.text = letters.write(rng, (n, self.cols, self.ROWS))
        self.rough = rng.uniform(0, 0.28, self.text[0].shape)

        n = self.FLORETS * self.THREADS
        self.t_spin = rng.uniform(0, 6.28, n)
        self.t_open = rng.uniform(0.10, 0.42, n)
        self.t_lift = rng.uniform(0.55, 1.05, n)
        self.t_long = rng.uniform(0.90, 1.16, n) * size
        self.t_cols = int(1.03 * size / (0.023 * ASPECT))
        self.t_text = letters.write(rng, (n, self.t_cols, 1))

    def stalk(self, letters, rng, root, head):
        knee = root + (head - root) * [0.18, 0.55, 0.3]
        s = np.linspace(0, 1, 400)[:, None]
        line = ((1 - s) ** 2 * root + 2 * s * (1 - s) * knee
                + s ** 2 * head)
        gone = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0),
                                                 axis=1))]
        rows, radius = 10, 0.047
        cols = int(gone[-1] / (2 * np.pi * radius / rows * ASPECT))
        even = np.linspace(0, gone[-1], cols + 1)
        self.line = np.stack([np.interp(even, gone, line[:, i])
                              for i in range(3)], axis=1)
        self.s = np.linspace(0, 1, cols + 1)
        self.radius = radius * (1.12 - 0.3 * self.s)
        self.s_text = letters.write(rng, (cols, rows))
        mid = (self.s[1:] + self.s[:-1]) / 2
        foot = ease(1 - mid / 0.17)[:, None]
        neck = ease((mid - 0.90) / 0.10)[:, None]
        color = rgb(STEM) * (1 - foot) + rgb(ROOT) * foot
        color = color * (1 - neck) + rgb((0.42, 0.06, 0.03)) * neck
        self.s_color = np.repeat(color[:, None], rows, axis=1)
        self.s_born = (self.start + 1.7 * mid[:, None] ** 0.8
                       + rng.uniform(0, 0.22, (cols, rows)))

    def draw(self, page, eye):
        t = page.t
        if t < self.start:
            return
        bend = np.sin(t * np.array([0.9, 0.7]) + self.sway) * [0.05, 0.03]
        line = self.line.copy()
        line[:, 0] += bend[0] * self.s ** 2
        line[:, 2] += bend[1] * self.s ** 2

        along = unit(np.gradient(line, axis=0))
        side = unit(np.cross(along, [0.0, 0.0, 1.0]))
        other = np.cross(side, along)
        a = np.linspace(0, -2 * np.pi, self.s_text[0].shape[1] + 1)
        ring = (side[:, None] * np.cos(a)[:, None]
                + other[:, None] * np.sin(a)[:, None])
        page.add(line[:, None] + ring * self.radius[:, None, None],
                 self.s_text, self.s_color, self.s_born, paper=0.09)

        opening = t - self.start - 1.45
        if opening > 0:
            up = unit(along[-1] * 0.55 + [0.0, 0.75, 0.0])
            east = unit(np.cross(up, [0.0, 0.0, 1.0]))
            self.bloom(page, eye, line[-1], up, east, opening)

    def bloom(self, page, eye, head, up, east, age):
        north = np.cross(east, up)
        whole = ease(age / 2.1)
        out = self.out[0][:, None] * east + self.out[1][:, None] * north
        tilt = (self.tilt * (0.22 + 0.78 * whole))[:, None]
        axis = np.cos(tilt) * up + np.sin(tilt) * out
        e1 = np.cos(tilt) * out - np.sin(tilt) * up
        e2 = np.cross(axis, e1)
        self.petals(page, head, axis, e1, e2, age)
        self.threads(page, eye, head, up, axis, e1, e2, age)

    def petals(self, page, head, axis, e1, e2, age):
        k = self.PETALS
        axis = np.repeat(axis, k, axis=0)[:, None]
        spin = self.spin[..., None]
        away = (np.cos(spin) * e1[:, None]
                + np.sin(spin) * e2[:, None]).reshape(-1, 1, 3)
        away = away + 0.75 * np.repeat(e1, k, axis=0)[:, None]
        away = unit(away - axis * np.sum(away * axis, -1, keepdims=True))
        flat = np.cross(axis, away)

        s = np.linspace(0, 1, self.cols + 1)
        x = np.linspace(-1, 1, self.ROWS + 1)
        open_ = ease((age - self.late) / 1.9)[:, None]
        angle = 0.05 + open_ * self.curl[:, None] * (
            0.10 + 2.15 * s ** 1.25 + 1.5 * s ** 7)
        cos, sin = np.cos(angle)[..., None], np.sin(angle)[..., None]
        step = (self.long / self.cols)[:, None, None]
        spine = np.cumsum((cos * axis + sin * away) * step, axis=1)
        spine += flat * (self.bend * self.long)[:, None, None] * (
            open_ * s ** 2)[..., None]
        turn = (self.twist[:, None] * s * open_)[..., None]
        face = cos * away - sin * axis
        flat, face = (np.cos(turn) * flat + np.sin(turn) * face,
                      np.cos(turn) * face - np.sin(turn) * flat)

        wide = (0.30 + 0.70 * np.sin(np.pi * s ** 0.75) ** 0.8)
        wide = 0.049 * self.size * wide * (0.45 + 0.55 * open_)
        curly = np.sin(s * 24 + self.wave[:, None]) * s ** 0.7 * open_
        edge = (curly[..., None] * (0.55 * x + 0.25)
                + 0.45 * (x * x - 0.4)) * wide[..., None]
        grid = (head + spine[:, :, None]
                + flat[:, :, None] * (wide[..., None] * x)[..., None]
                + face[:, :, None] * edge[..., None])

        mid = (s[1:] + s[:-1]) / 2
        deep = (0.22 + 0.78 * ease(mid / 0.55))[None, :, None, None]
        color = rgb(RED) * deep * self.tint[:, None, None, None]
        born = (page.t - age + self.late[:, None, None] * 0.6
                + mid[:, None] * 0.75 + self.rough)
        page.add(grid, self.text, color, born, paper=0.13)

    def threads(self, page, eye, head, up, axis, e1, e2, age):
        """The long thin stamens, each with a grain of gold."""
        k = self.THREADS
        axis, e1, e2 = (np.repeat(a, k, axis=0) for a in (axis, e1, e2))
        spin = self.t_spin[:, None]
        open_ = ease((age - 0.25) / 2.1)
        lean = np.tan(self.t_open * open_)[:, None]
        way = unit(axis + lean * (np.cos(spin) * e1 + np.sin(spin) * e2))
        s = np.linspace(0, 1, self.t_cols + 1)[None, :, None]
        lift = (self.t_lift * open_)[:, None, None]
        heading = unit(way[:, None] + up * lift * s ** 1.3)
        reach = self.t_long * (0.45 + 0.55 * open_)
        line = head + np.cumsum(heading, axis=1) * (
            reach / self.t_cols)[:, None, None]

        gold = np.arange(self.t_cols + 1) >= self.t_cols - 3
        half = np.where(gold, 0.0120, 0.0078) * self.size
        half = np.broadcast_to(half, line.shape[:2])
        color = np.where(gold[1:, None, None], rgb(GOLD) * 1.1,
                         rgb(RED) * 0.85)
        mid = np.arange(self.t_cols)[:, None] / self.t_cols
        born = page.t - age + 0.15 + mid * 0.9
        page.add(ribbon(line, half, eye), self.t_text, color, born,
                 paper=0.30, shade=False)


# ---- the pond ----
class Pond:
    """Everything that is not a flower."""

    def __init__(self, letters):
        self.letters = letters
        self.rng = np.random.default_rng(SEED)
        self.still = []            # everything that never moves
        self.ground()
        self.stones()
        self.veil()
        self.grass()
        self.rain()
        self.stars = self.rng.uniform([-6, 2.6, -8, 0], [6, 8, -5, 6.28],
                                      (15, 4))

    def keep(self, grid, color, born, heat=0.25, paper=0.13):
        shape = [n - 1 for n in grid.shape[:-1]]
        text = self.letters.write(self.rng, shape)
        self.still.append((grid, text, color, born, heat, paper))

    def ground(self):
        x, d = np.meshgrid(np.arange(-8, 8, 0.062),
                           np.arange(0, 5.5, 0.092), indexing="ij")
        rise = 0.50 * (1 - np.exp(-d / 0.9)) + 0.05 * d
        bumps = wobble(x * 0.8, 1.0) + wobble(d * 1.1 + x * 0.5, 5.0)
        y = rise * (1 + 0.28 * bumps) - 0.03
        grid = np.stack([x, y, back_shore(x) - d], axis=-1)
        x, d = x[1:, 1:], d[1:, 1:]
        moss = ease(0.5 + 0.9 * wobble(x * 1.3 + d, 2.2))[..., None]
        color = rgb(EARTH) * (1 - moss * 0.6) + rgb(GRASS) * moss * 0.22
        color = color * np.exp(-d / 2.6)[..., None]
        born = 1.2 + d * 0.3 + self.rng.uniform(0, 0.5, x.shape)
        self.keep(grid, color, born)

        x, z = np.meshgrid(np.arange(-3.2, 3.2, 0.056),
                           np.arange(9.0, 5.4, -0.056 / ASPECT),
                           indexing="ij")
        d = z - near_shore(x)
        y = 0.12 * ease(d / 1.2) + 0.012 * wobble(x * 3 + z * 2, 4)
        grid = np.stack([x, y, z], axis=-1)
        born = np.where(d[1:, 1:] > 0, -9, 1e9)
        self.keep(grid, rgb((0.046, 0.044, 0.034)), born, paper=0.02)

    def stone(self, x, y, z, r, cell, born):
        rows = max(5, int(r * 1.5 / cell))
        cols = int(2 * np.pi * r / (cell * ASPECT))
        a = np.linspace(0, 2 * np.pi, cols + 1)[:, None]
        h = np.linspace(-0.15, np.pi / 2 - 0.05, rows + 1)[None]
        lump = 1 + 0.07 * np.sin(a * 2 + x * 9) + 0.04 * np.sin(a * 3 + z)
        flat = self.rng.uniform(0.52, 0.72)
        grid = np.stack(np.broadcast_arrays(
            x + r * np.cos(h) * np.sin(a) * lump, y + r * np.sin(h) * flat,
            z + r * np.cos(h) * np.cos(a) * lump * 0.9), axis=-1)
        top = ease((np.sin(h[:, 1:]) + 0.35) / 1.1)[..., None]
        tone = self.rng.uniform(0.7, 1.2)
        color = np.broadcast_to(rgb(STONE) * tone * (0.25 + top),
                                (cols, rows, 3))
        self.keep(grid, color, born)

    def stones(self):
        rng, x = self.rng, -6.0
        while x < 6.0:
            r = 0.09 + 0.30 * rng.random() ** 1.8
            self.stone(x, 0, back_shore(x) + rng.uniform(-0.1, 0.12), r,
                       0.040, 1.6 + rng.uniform(0, 1.2))
            x += r * rng.uniform(0.9, 2.2)
        for x, d, r in [(-1.62, 0.10, 0.34), (-1.02, 0.02, 0.25),
                        (-1.30, 0.52, 0.17), (-0.72, 0.10, 0.13),
                        (-0.50, 0.00, 0.17), (1.52, 0.00, 0.33),
                        (1.02, 0.10, 0.20), (0.74, 0.02, 0.11),
                        (2.30, 0.10, 0.40), (-2.4, 0.1, 0.4)]:
            self.stone(x, 0.05, near_shore(x) + d, r, 0.058, -9)

    def veil(self):
        """Faint curtains of words, far behind."""
        x, y = np.meshgrid(np.arange(-8, 8, 0.085),
                           np.arange(9, 0.4, -0.085 / ASPECT),
                           indexing="ij")
        fold = wobble(x * 1.1, 6.0) * 0.8
        grid = np.stack([x, y, -7.5 + fold], axis=-1)
        x, y = x[1:, 1:], y[1:, 1:]
        drape = wobble(x * 1.5 + 0.35 * np.sin(y * 0.9), 2.0)
        ends = 1.6 + 1.5 * (1 + wobble(x * 1.9, 9.0))
        show = ease((drape - 0.05) / 0.6) * ease((y - ends) / 1.6)
        color = rgb(VEIL) * show[..., None]
        born = np.where(show > 0.03, 3.0 + (9 - y) * 0.35, 1e9)
        self.keep(grid, color, born, heat=0.03)

    def grass(self):
        rng, line, color, born = self.rng, [], [], []
        s = np.linspace(0, 1, 25)[:, None]
        for x in [-5.4, -4.9, -3.7, -3.3, -2.5, -1.5, -1.2, 0.7, 1.3, 1.6,
                  2.9, 3.2, 3.9, 5.1]:
            z = back_shore(x) - rng.uniform(0.0, 0.7)
            size, start = rng.uniform(0.55, 1.25), rng.uniform(2.3, 4.0)
            for _ in range(rng.integers(13, 21)):
                a, far = rng.uniform(0, 6.28), rng.uniform(0.25, 1.05)
                tall = size * rng.uniform(0.6, 1.1)
                way = np.array([np.cos(a), 0, np.sin(a) * 0.6]) * far
                up = np.array([0, tall, 0])
                line.append([x, 0.12, z] + way * tall * s ** 1.7
                            + up * (s - 0.42 * far * s ** 3))
                color.append(rgb(GRASS) * rng.uniform(0.5, 1.4))
                born.append(start + rng.uniform(0, 0.5) + 0.8 * s[1:])
        self.blades = np.array(line)
        self.b_color = np.array(color)[:, None, None]
        self.b_born = np.array(born)
        self.b_text = self.letters.write(rng, (len(line), 24, 1))

    def rain(self):
        rng, self.drops = self.rng, []
        for _ in range(int(RAIN_PER_SECOND * (SECONDS + 1))):
            while True:
                x, z = rng.uniform(-3.8, 3.8), rng.uniform(-2.6, 5.4)
                if back_shore(x) + 0.5 < z < near_shore(x) - 0.5:
                    break
            words = self.letters.phrases
            word = words[rng.integers(len(words))] + [0]
            again = max(2, round(26 / len(word)))
            self.drops.append((rng.uniform(0.9, SECONDS + 1), x, z,
                               np.array(word * again), rng.uniform(0, 6.28),
                               rng.uniform(0.7, 1.25)))

        for _ in range(int(9 * SECONDS)):      # far rain, leaves no ring
            word = words[rng.integers(len(words))] + [0]
            self.drops.append((rng.uniform(1.5, SECONDS + 1),
                               rng.uniform(-4, 4), rng.uniform(-6, 3),
                               np.array(word * 4), 0, 0))

    def draw(self, page, eye):
        for grid, text, color, born, heat, paper in self.still:
            if page.t > np.min(born):
                page.add(grid, text, color, born, paper, heat=heat)
        if page.t > self.b_born.min():
            line = self.blades.copy()
            s = np.linspace(0, 1, line.shape[1]) ** 2
            line[..., 0] += 0.03 * s * np.sin(
                page.t * 1.3 + line[:, :1, 0] * 2)
            half = np.broadcast_to(0.021 * (1.15 - s), line.shape[:2])
            page.add(ribbon(line, half, eye), self.b_text, self.b_color,
                     self.b_born, paper=0.22, shade=False, heat=0.5)

    def falling(self, page, eye):
        """Rain on its way down, then rings of words on the water."""
        for hit, x, z, word, turn, size in self.drops:
            age = page.t - hit
            if -0.75 < age < 0.12:
                n = 11
                y = -age * 7.5 + np.arange(n + 1) * 0.085
                line = np.stack([np.full(n + 1, x), y,
                                 np.full(n + 1, z)], axis=-1)
                fade = np.exp(-np.arange(n) / 4.5) * (y[1:] > 0)
                fade *= 1.0 if size else 0.35
                page.add(ribbon(line, np.full(n + 1, 0.021), eye),
                         (word[:n, None], fade[:, None]),
                         rgb(RAIN) * 0.50, paper=0, shade=False)
            for late, bright in ((0, 1.0), (0.45, 0.25)):
                old = age - late
                if size and 0 < old < 2.6:
                    self.ring(page, x, z, word, turn + late * 2, size, old,
                              bright)

    def ring(self, page, x, z, word, turn, size, old, bright):
        r = size * (0.10 + 0.62 * (1 - math.exp(-old / 1.15)))
        a = turn + np.linspace(0, 2 * np.pi, len(word) + 1)
        high = min(0.050, 2 * np.pi * r / len(word) / ASPECT * 0.5)
        edge = np.array([r + high, r - high])
        grid = np.stack([x + np.sin(a)[:, None] * edge,
                         np.full((len(a), 2), 0.004),
                         z + np.cos(a)[:, None] * edge], axis=-1)
        fade = ease(old / 0.12) * ease((2.6 - old) / 1.9) * bright
        page.add(grid, (word[:, None], np.full((len(word), 1), fade)),
                 rgb(RAIN) * 0.27, paper=0, shade=False)

    def waves(self, t):
        """Rings still moving: x, z, radius, strength."""
        live = [(x, z, size * (0.10 + 0.62 * (1 - math.exp(
            -(t - hit) / 1.15))), ease((2.6 - t + hit) / 2.6))
            for hit, x, z, _, _, size in self.drops
            if size and 0 < t - hit < 2.6]
        return np.array(live or [(99, 99, 1, 0)], np.float64)


# ---- the camera ----
class Camera:
    def __init__(self, t, width, height):
        keys = np.array(CAMERA, float)
        x, y, z, far, turn, high = smooth(keys[:, 0], keys[:, 1:], t)
        turn = math.radians(turn + 0.5 * math.sin(t * 0.8))
        high = math.radians(high)
        target = np.array([x, y, z])
        self.eye = target + far * np.array(
            [math.sin(turn) * math.cos(high), math.sin(high),
             math.cos(turn) * math.cos(high)])
        ahead = unit(target - self.eye)
        right = unit(np.cross(ahead, [0.0, 1.0, 0.0]))
        self.far = far
        self.axes = np.stack([right, np.cross(right, ahead), ahead])
        self.width, self.height = width, height
        self.zoom = 1.30 * height

    def project(self, p):
        x, y, z = self.axes @ (p - self.eye)
        return (self.width / 2 + self.zoom * x / z,
                self.height / 2 - self.zoom * y / z, z)


def smooth(times, values, t):
    """A curve through all the values that never overshoots."""
    h = np.diff(times)[:, None]
    slope = np.diff(values, axis=0) / h
    a, b = slope[:-1], slope[1:]
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        inner = np.where(a * b > 0, (w1 + w2) / (w1 / a + w2 / b), 0)
    m = np.concatenate([slope[:1] * 0.5, inner, slope[-1:] * 0.5])
    i = int(np.clip(np.searchsorted(times, t) - 1, 0, len(h) - 1))
    u, w = (t - times[i]) / h[i, 0], h[i]
    return (values[i] * (1 + 2 * u) * (1 - u) ** 2
            + m[i] * w * u * (1 - u) ** 2
            + values[i + 1] * u * u * (3 - 2 * u)
            + m[i + 1] * w * u * u * (u - 1))


# ---- painting ----
@njit(cache=True, fastmath=True)
def paint(img, deep, eye, axes, zoom, P, U, V, ink, back, glyph, sheet,
          mirror, glow, mist):
    """Put every letter on the picture, the nearest one in front."""
    high, wide = deep.shape
    sign = -1.0 if mirror else 1.0
    for i in range(len(P)):
        if mirror and P[i, 1] < 0:
            continue
        px = P[i, 0] - eye[0]
        py = P[i, 1] * sign - eye[1]
        pz = P[i, 2] - eye[2]
        z = axes[2, 0] * px + axes[2, 1] * py + axes[2, 2] * pz
        if z < 0.15:
            continue
        x = axes[0, 0] * px + axes[0, 1] * py + axes[0, 2] * pz
        y = axes[1, 0] * px + axes[1, 1] * py + axes[1, 2] * pz
        k = zoom / z
        sx, sy = wide * 0.5 + k * x, high * 0.5 - k * y

        u0, u1, u2 = U[i, 0], U[i, 1] * sign, U[i, 2]
        v0, v1, v2 = V[i, 0], V[i, 1] * sign, V[i, 2]
        uz = axes[2, 0] * u0 + axes[2, 1] * u1 + axes[2, 2] * u2
        vz = axes[2, 0] * v0 + axes[2, 1] * v1 + axes[2, 2] * v2
        ux = axes[0, 0] * u0 + axes[0, 1] * u1 + axes[0, 2] * u2
        vx = axes[0, 0] * v0 + axes[0, 1] * v1 + axes[0, 2] * v2
        uy = axes[1, 0] * u0 + axes[1, 1] * u1 + axes[1, 2] * u2
        vy = axes[1, 0] * v0 + axes[1, 1] * v1 + axes[1, 2] * v2
        ax, ay = k * (ux - x * uz / z), -k * (uy - y * uz / z)
        bx, by = k * (vx - x * vz / z), -k * (vy - y * vz / z)

        size = math.sqrt(bx * bx + by * by)
        if size < 0.75:            # too thin to see: widen it, but dim it
            if size < 1e-4:
                continue
            dim = max(size / 0.75, 0.25)
            bx, by = bx * 0.75 / size, by * 0.75 / size
            size = 0.75
        else:
            dim = 1.0
        dim /= 1 + 0.17 * max(z - mist, 0)     # farther is darker
        det = ax * by - ay * bx
        if abs(det) < 0.02:
            continue
        flip = -1.0 if det * sign > 0 else 1.0    # never mirror writing
        ex = (abs(ax) + abs(bx)) * 1.03
        ey = (abs(ay) + abs(by)) * 1.03
        x0, x1 = max(0, int(sx - ex)), min(wide - 1, int(sx + ex) + 1)
        y0, y1 = max(0, int(sy - ey)), min(high - 1, int(sy + ey) + 1)
        if x0 > x1 or y0 > y1:
            continue

        level = 0
        while level < 3 and size * 2 * (1 << level) < TALL * 0.75:
            level += 1
        gh, gw = TALL >> level, WIDE >> level
        g = glyph[i]
        for yy in range(y0, y1 + 1):
            dy = yy + 0.5 - sy
            for xx in range(x0, x1 + 1):
                dx = xx + 0.5 - sx
                u = (dx * by - dy * bx) / det
                v = (dy * ax - dx * ay) / det
                if abs(u) > 1.03 or abs(v) > 1.03:
                    continue
                d = z + u * uz + v * vz
                if d >= deep[yy, xx]:
                    continue
                fx = (u + 1) * 0.5 * gw - 0.5
                fy = (1 - v * flip) * 0.5 * gh - 0.5
                fx = min(max(fx, 0.0), gw - 1.001)
                fy = min(max(fy, 0.0), gh - 1.001)
                ix, iy = int(fx), int(fy)
                fx -= ix
                fy -= iy
                c = ((sheet[level, g, iy, ix] * (1 - fx)
                      + sheet[level, g, iy, ix + 1] * fx) * (1 - fy)
                     + (sheet[level, g, iy + 1, ix] * (1 - fx)
                        + sheet[level, g, iy + 1, ix + 1] * fx) * fy)
                if glow:
                    for n in range(3):
                        img[yy, xx, n] += ink[i, n] * c * dim
                else:
                    deep[yy, xx] = d
                    for n in range(3):
                        img[yy, xx, n] = (back[i, n] * (1 - c)
                                          + ink[i, n] * c) * dim


@njit(cache=True, fastmath=True)
def shrink(img, deep, by):
    """Average by x by dots into one, and how much of it is solid."""
    h, w = deep.shape[0] // by, deep.shape[1] // by
    out = np.zeros((h, w, 3), np.float32)
    solid = np.zeros((h, w), np.float32)
    share = 1.0 / (by * by)
    for y in range(h * by):
        for x in range(w * by):
            for n in range(3):
                out[y // by, x // by, n] += img[y, x, n] * share
            if deep[y, x] < 1e8:
                solid[y // by, x // by] += share
    return out, solid


@njit(cache=True, fastmath=True)
def water(img, solid, under, eye, axes, zoom, waves, shores, t):
    """Lay the upside-down picture on the pond, bent by the ripples."""
    h, w = solid.shape
    for yy in range(h):
        b = (h * 0.5 - yy - 0.5) / zoom
        for xx in range(w):
            if solid[yy, xx] > 0.999:
                continue
            a = (xx + 0.5 - w * 0.5) / zoom
            ry = axes[0, 1] * a + axes[1, 1] * b + axes[2, 1]
            if ry > -1e-4:
                continue
            far = -eye[1] / ry
            x = eye[0] + far * (axes[0, 0] * a + axes[1, 0] * b
                                + axes[2, 0])
            z = eye[2] + far * (axes[0, 2] * a + axes[1, 2] * b
                                + axes[2, 2])
            at = min(max((x + 9) / 18 * (shores.shape[1] - 1), 0),
                     shores.shape[1] - 1)
            if z < shores[0, int(at)] - 0.3 or z > shores[1, int(at)] + 0.3:
                continue
            tx = 0.0025 * math.sin(x * 5 + z * 3 + t * 1.7)
            ty = 0.005 * math.sin(z * 7 - t * 2.1 + x * 2)
            shine = 0.0
            for i in range(len(waves)):
                dx, dz = x - waves[i, 0], z - waves[i, 1]
                r = math.sqrt(dx * dx + dz * dz) + 1e-6
                q = (r - waves[i, 2]) / 0.10
                if abs(q) < 3.5:
                    s = (math.exp(-q * q * 0.5) * math.sin(q * 3.2)
                         * waves[i, 3])
                    tx += 0.022 * s * dx / r
                    ty += 0.022 * s * dz / r
                    shine += max(s, 0.0)
            fx = min(max(xx + tx * zoom * 0.5, 0.0), w - 1.001)
            fy = min(max(yy + ty * zoom * 0.5, 0.0), h - 1.001)
            ix, iy = int(fx), int(fy)
            fx -= ix
            fy -= iy
            part = (1 - solid[yy, xx])
            for n in range(3):
                c = ((under[iy, ix, n] * (1 - fx)
                      + under[iy, ix + 1, n] * fx) * (1 - fy)
                     + (under[iy + 1, ix, n] * (1 - fx)
                        + under[iy + 1, ix + 1, n] * fx) * fy)
                tone = 0.0002 + 0.0002 * n
                img[yy, xx, n] += part * (c * 0.45 + tone * (1 + 12 * shine))


@njit(cache=True, fastmath=True)
def blur(img, sigma):
    """A soft copy, once along each side."""
    reach = int(sigma * 3) + 1
    w = np.exp(-np.arange(-reach, reach + 1) ** 2 / (2 * sigma * sigma))
    w /= w.sum()
    h, wide, _ = img.shape
    half, out = np.zeros_like(img), np.zeros_like(img)
    for y in range(h):
        for x in range(wide):
            for j in range(-reach, reach + 1):
                q = min(max(x + j, 0), wide - 1)
                for n in range(3):
                    half[y, x, n] += img[y, q, n] * w[j + reach]
    for y in range(h):
        for j in range(-reach, reach + 1):
            q = min(max(y + j, 0), h - 1)
            for x in range(wide):
                for n in range(3):
                    out[y, x, n] += half[q, x, n] * w[j + reach]
    return out


def enlarge(img, size):
    """Smoothly back to (height, width)."""
    return np.stack([np.asarray(Image.fromarray(img[..., n]).resize(
        size[::-1], Image.Resampling.BICUBIC)) for n in range(3)], axis=-1)


def halo(img):
    """Light leaks out of bright letters."""
    none = np.zeros(img.shape[:2], np.float32)
    near, _ = shrink(img, none, 4)
    wide, _ = shrink(near, none[:near.shape[0], :near.shape[1]], 4)
    k = img.shape[0] / 1280
    return (img + 0.20 * enlarge(blur(near, 1.8 * k), img.shape[:2])
            + 0.17 * enlarge(blur(wide, 2.8 * k), img.shape[:2]))


def twinkle(img, cam, stars, t):
    """A few four-pointed stars in the dark."""
    k = img.shape[0] / 1280
    r = int(26 * k)
    y, x = np.mgrid[-r:r + 1, -r:r + 1] / k
    for sx, sy, sz, phase in stars:
        on = ease((t - 6 - phase * 0.3) / 1.0)
        on *= max(0, math.sin(t * 1.5 + phase * 5)) ** 3
        px, py, z = cam.project(np.array([sx, sy, sz]))
        px, py = int(px), int(py)
        if on < 0.01 or z < 0 or not (
                r < px < img.shape[1] - r - 1
                and r < py < img.shape[0] - r - 1):
            continue
        long = 7.0 * (0.5 + 0.5 * on)
        star = (np.exp(-np.abs(x) / long - np.abs(y) * 1.1)
                + np.exp(-np.abs(y) / long - np.abs(x) * 1.1)
                + np.exp(-(x * x + y * y) / 3))
        img[py - r:py + r + 1, px - r:px + r + 1] += (
            star[..., None] * on * rgb((0.8, 0.9, 1.0)) * 0.8)


# ---- the code under the picture ----
class Listing:
    """This very file, scrolling by."""

    LINES_SHOWN = 15
    STOP = "    def petals(self, page, head, axis, e1, e2, age):"

    def __init__(self, width, height):
        self.w, self.h = width, height
        self.step = height / (self.LINES_SHOWN + 2.5)
        font = find_fonts(LATIN[:1] + LATIN[3:], int(self.step * 0.60))[0]
        self.font, self.char = font, font.getlength("m")
        self.asian = (find_fonts(ASIAN, int(self.char * 1.05)) or [font])[0]
        source = Path(__file__).read_text(encoding="utf-8")
        lines = source.splitlines()
        self.total = len(lines)
        self.end = lines.index(self.STOP) - 1
        self.strip = Image.new(
            "RGB", (width, int(self.step * (self.total + 1))))
        pen = ImageDraw.Draw(self.strip)
        self.left = width * 0.088
        for i, line in enumerate(lines):
            y = (i + 0.5) * self.step
            pen.text((self.left - self.char * 1.6, y), str(i + 1),
                     (74, 52, 58), font, anchor="rm")
            self.letters(pen, line, 0, y, (196, 184, 188))
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            color = self.tone(token)
            if color:
                self.recolor(pen, lines, token, color)
        self.strip = np.asarray(self.strip, np.float32)

    def letters(self, pen, text, col, y, color):
        for j, c in enumerate(text):
            if c != " ":
                font = self.font if ord(c) < 0x2000 else self.asian
                pen.text((self.left + (col + j) * self.char, y), c, color,
                         font, anchor="lm")

    @staticmethod
    def tone(token):
        if token.type == tokenize.COMMENT:
            return 122, 96, 104
        if token.type == tokenize.STRING:
            return 255, 158, 128
        if token.type == tokenize.NUMBER:
            return 255, 206, 150
        if token.type == tokenize.NAME and keyword.iskeyword(token.string):
            return 255, 52, 62
        return None

    def recolor(self, pen, lines, token, color):
        (row, col), (last, end) = token.start, token.end
        for r in range(row, last + 1):
            a = col if r == row else 0
            b = end if r == last else len(lines[r - 1])
            y = (r - 0.5) * self.step
            x = self.left + self.char * a
            pen.rectangle((x, y - self.step / 2 + 1,
                           self.left + self.char * b, y + self.step / 2),
                          (0, 0, 0))
            self.letters(pen, lines[r - 1][a:b], a, y, color)

    def place(self, t):
        """How far down the page we are. It stops at the petals."""
        keys = np.array([(0, 0), (0.05, 0), (0.24, 47), (0.88, self.end - 22),
                         (0.97, self.end), (1.0, self.end)])
        return smooth(keys[:, 0], keys[:, 1:], t / SECONDS)[0] * self.step

    def draw(self, t):
        top, room = int(self.h * 0.13), int(self.h * 0.85)
        fast = abs(self.place(t + 0.5 / FPS) - self.place(t)) * 1.1
        fast = min(fast, self.step * 0.35)
        shots = int(fast / 1.5) + 1
        out = np.zeros((self.h, self.w, 3), np.float32)
        for j in range(shots):
            y = self.place(t) + fast * (j / shots - 0.5)
            y0 = int(max(0, y))
            piece = self.strip[y0:y0 + room]
            out[top:top + len(piece)] += piece / shots
        y = (np.arange(self.h) - top) / room
        out *= (ease(y / 0.13) * ease((1 - y) / 0.16))[:, None, None]
        out *= 1 + 0.5 * min(1, fast / self.step)
        page = Image.fromarray(np.uint8(np.clip(out, 0, 255)))
        pen = ImageDraw.Draw(page)
        pen.text((self.w * 0.033, self.h * 0.055), Path(__file__).name,
                 (235, 228, 230), self.font, anchor="lm")
        pen.line((0, 0, self.w, 0), (92, 16, 24), max(1, self.h // 320))
        return np.asarray(page)


# ---- one picture ----
class Film:
    def __init__(self, width, extra):
        self.w = width
        self.h = width * 32 // 27      # the stage, above the code
        self.extra = extra             # draw this much larger, then shrink
        self.letters = Letters()
        self.pond = Pond(self.letters)
        self.flowers = [Flower(self.letters, i) for i in range(len(FLOWERS))]
        self.listing = Listing(width, width * 16 // 9 - self.h)
        x = np.linspace(-9, 9, 600)
        self.shores = np.stack([back_shore(x), near_shore(x)])
        y, x = np.mgrid[-1:1:self.h * 1j, -1:1:self.w * 1j]
        self.frame_edge = (1 - 0.32 * ease((np.hypot(x, y) - 0.55) / 0.9)
                           )[..., None].astype(np.float32)

    def layer(self, cam, cells, mirror=False, onto=None):
        size = (self.h * self.extra, self.w * self.extra)
        img, deep = onto or (np.zeros((*size, 3), np.float32),
                             np.full(size, 1e9, np.float32))
        P, U, V, ink, back, glyph = cells
        paint(img, deep, cam.eye, cam.axes, cam.zoom * self.extra, P, U, V,
              ink, back, glyph, self.letters.sheet, mirror,
              onto is not None, cam.far)
        return img, deep

    def stage(self, t):
        cam = Camera(t, self.w, self.h)
        page = Page(t)
        self.pond.draw(page, cam.eye)
        for flower in self.flowers:
            flower.draw(page, cam.eye)
        cells = page.cells()
        under, _ = shrink(*self.layer(cam, cells, mirror=True), self.extra)
        solid = self.layer(cam, cells)
        wet = Page(t)
        self.pond.falling(wet, cam.eye)
        if wet.parts:
            self.layer(cam, wet.cells(), onto=solid)
        img, cover = shrink(*solid, self.extra)
        water(img, cover, under, cam.eye, cam.axes, cam.zoom,
              self.pond.waves(t), self.shores, t)
        img = halo(img)
        twinkle(img, cam, self.pond.stars, t)
        img = 1 - np.exp(-1.3 * np.maximum(img * self.frame_edge - 0.0012, 0))
        grain = np.random.default_rng(int(t * 1000)).normal(
            0, 0.004, (*img.shape[:2], 1))
        return np.uint8(np.clip(img ** (1 / 2.2) + grain, 0, 1) * 255)

    def picture(self, n):
        t = n / FPS
        return np.vstack([self.stage(t), self.listing.draw(t)])


# ---- the film ----
film = None


def prepare(*options):
    global film
    film = Film(*options)


def picture(n):
    return film.picture(n).tobytes()


def ffmpeg():
    found = shutil.which("ffmpeg")
    if not found:
        import imageio_ffmpeg
        found = imageio_ffmpeg.get_ffmpeg_exe()
    return found


def main():
    ask = argparse.ArgumentParser(description="Red spider lilies in letters")
    ask.add_argument("out", nargs="?", default="spider_lilies.mp4")
    ask.add_argument("--draft", action="store_true", help="small and quick")
    ask.add_argument("--still", type=float, help="only this second, as PNG")
    ask.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ask.parse_args()
    width, extra = (540, 1) if a.draft else (1080, 2)
    prepare(width, extra)

    if a.still is not None:
        name = Path(a.out).with_suffix(".png")
        Image.fromarray(film.picture(round(a.still * FPS))).save(name)
        return print(name)

    film.picture(0)                # compile once, before the others start
    total = int(SECONDS * FPS)
    pipe = subprocess.Popen(
        [ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-s", f"{width}x{width * 16 // 9}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20",
         "-preset", "medium", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    with mp.get_context("spawn").Pool(a.jobs, prepare,
                                      (width, extra)) as pool:
        for n, data in enumerate(pool.imap(picture, range(total)), 1):
            pipe.stdin.write(data)
            if n % FPS == 0:
                print(f"{n // FPS} of {SECONDS:.0f} seconds", flush=True)
    pipe.stdin.close()
    if pipe.wait():
        raise SystemExit("ffmpeg failed")
    print(a.out)


if __name__ == "__main__":
    main()
