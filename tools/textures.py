#!/usr/bin/env python3
"""Pixel textures for the paper: small seamless tiles, ordered-dithered into a few close
tones, drawn on the page at two screen pixels to a texel (image-rendering: pixelated).

  paper.png    cream laid paper, by day
  vellum.png   indigo-dyed vellum, by night (gold and silver ink go on it)
  desk-*.png   what the sheet lies on

usage: python3 tools/textures.py      (needs numpy, pillow)
"""
import os
import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "static", "tex")
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16.0


def noise(n, seed, beta):
    """seamless noise with a 1/f^beta spectrum, zero mean, unit spread"""
    rng = np.random.default_rng(seed)
    kx, ky = np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None, :]
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0
    spec = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / k ** beta
    spec[0, 0] = 0.0
    f = np.real(np.fft.ifft2(spec))
    return (f - f.mean()) / f.std()


def hexes(*cs):
    return np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in cs], np.uint8)


def tile(n, seed, tones, mottle=1.7, grain=0.6, mix=0.35, spread=0.5, specks=None, fibres=None):
    """tones: colours dark..light; the middle ones carry most of the sheet"""
    v = (1 - mix) * noise(n, seed, mottle) + mix * noise(n, seed + 1, grain)
    v = 0.5 + spread * v / 3.0                                   # mostly within the middle tones
    L = len(tones)
    jj, ii = np.mgrid[0:n, 0:n]
    p = np.clip(v, 0, 1) * (L - 1)
    lo = np.floor(p).astype(int)
    idx = np.clip(lo + (p - lo > BAYER[jj % 4, ii % 4]), 0, L - 1)
    img = tones[idx]
    rng = np.random.default_rng(seed + 7)
    if specks is not None:                                        # flecks in the fibre / follicles in the skin
        colour, count = specks
        ys, xs = rng.integers(0, n, count), rng.integers(0, n, count)
        img[ys, xs] = colour
    if fibres is not None:                                        # short fibres, a few pixels long
        colour, count = fibres
        for _ in range(count):
            y, x = rng.integers(0, n, 2)
            dx, dy = rng.choice([(1, 0), (1, 1), (0, 1), (1, -1)])
            for s in range(rng.integers(2, 5)):
                img[(y + dy * s) % n, (x + dx * s) % n] = colour
    return img


def save(img, name):
    os.makedirs(OUT, exist_ok=True)
    Image.fromarray(img).quantize(colors=8, dither=Image.Dither.NONE).save(os.path.join(OUT, name), optimize=True)


def main():
    save(tile(128, 11, hexes("#efe5cd", "#f3eAd5", "#f6eedb", "#f8f2e2"), specks=(hexes("#e3d5b6")[0], 40),
              fibres=(hexes("#ebdfc4")[0], 26)), "paper.png")
    save(tile(128, 23, hexes("#11172e", "#141a33", "#161d38", "#19213f"), spread=0.55, specks=(hexes("#0e1328")[0], 46),
              fibres=(hexes("#1d2547")[0], 18)), "vellum.png")
    save(tile(64, 5, hexes("#ddcfae", "#e2d5b6", "#e6dabd"), spread=0.45), "desk-day.png")
    save(tile(64, 6, hexes("#07080c", "#0a0b11", "#0c0e15"), spread=0.45), "desk-night.png")


if __name__ == "__main__":
    main()
