#!/usr/bin/env python3
"""The plates again, engraved, and still ANSI.

The same scenes as tools/plates.py, drawn at the page's own resolution (640 pixels across) and
cut as lines by tools/engrave.py: hatching that follows each surface, outlines, and a wash of
colour stippled under the ink, all in the sixteen colours of the palette. By night they are
scratchboard, silver lines on the vellum. Written to static/eng/<name>-day.ans.gz and
<name>-night.ans.gz: 640 columns of half blocks, one pixel of the page to each half, gzipped.
The plates page switches between these and the coarser ANSI.

  pip install numpy numba pillow
  python3 tools/engravings.py                          # all of them
  python3 tools/engravings.py vase --preview /tmp/e    # one, plus a day | night preview
"""
import math
import os
import sys
import time

import numpy as np
from numba import njit

import plates as P
from engrave import engrave, save_ans, preview_slots, nearest
from ansi import PALETTE, NIGHT
from render import make_renderer, project, Buffers

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "static", "eng")
W = 640
ENGRAVINGS = {}


def engraving(fn):
    ENGRAVINGS[fn.__name__] = fn
    return fn


GREEN = dict(tone=0.04, contrast=0.9, gamma=1.2, period=4, cross=0.6)
FIELDS = ("mat", "depth", "n", "light", "sun", "pos", "tone_add", "oid", "h1", "h2", "ink", "noline")


def rendered(name, fn):
    """fn() -> Buffers, kept in $ENGRAVE_CACHE (if set), so the cutting can be tuned without rendering again"""
    cache = os.environ.get("ENGRAVE_CACHE")
    path = cache and os.path.join(cache, name + ".npz")
    if path and os.path.exists(path):
        z = np.load(path)
        b = Buffers(z["mat"].shape[1], z["mat"].shape[0])
        for k in z.files:
            setattr(b, k, z[k])
        return b
    b = fn()
    if path:
        os.makedirs(cache, exist_ok=True)
        np.savez_compressed(path, **{k: getattr(b, k) for k in FIELDS})
    return b


# ═════════════════════════════════════════════════════════════════════════════════════════
#  the flowers (2D): the scenes are drawn with their veins, spirals and stamens in ink
# ═════════════════════════════════════════════════════════════════════════════════════════
@engraving
def bouquet():
    b = P.bouquet_sheet(engraving=True).done()
    mats = {
        P.STEM: dict(GREEN, ansi=(10, 10), tint=(104, 126, 66), alpha=0.34, tint_night=(120, 150, 80), alpha_night=0.3),
        P.LEAF: dict(GREEN, ansi=(10, 10), tint=(92, 122, 62), alpha=0.36, tint_night=(110, 146, 76), alpha_night=0.3),
        P.SEPAL: dict(GREEN, ansi=(10, 10), tint=(96, 124, 64), alpha=0.36, tint_night=(110, 146, 76), alpha_night=0.3),
        P.THORN: dict(GREEN, ansi=(8, 3), tint=(140, 96, 66), alpha=0.3),
        P.ROSE: dict(ansi=(9, 9), tone=-0.1, contrast=0.85, gamma=1.45, period=5, cross=0.66, tint=(200, 70, 96), alpha=0.42,
                     tint_night=(214, 96, 120), alpha_night=0.38),
        P.BUD: dict(ansi=(9, 9), tone=-0.06, gamma=1.4, period=4, tint=(196, 66, 92), alpha=0.45, tint_night=(214, 96, 120), alpha_night=0.38),
        P.LILY: dict(ansi=(11, 15), tone=-0.1, gamma=1.4, period=4, cross=0.7, tint=(238, 226, 176), alpha=0.22,
                     tint_night=(240, 230, 190), alpha_night=0.12),
        P.ANTHER: dict(ansi=(3, 3), tone=0.25, contrast=0.6, period=3, tint=(178, 94, 40), alpha=0.75, tint_night=(206, 120, 60), alpha_night=0.6),
        P.FMN: dict(ansi=(12, 12), tone=-0.04, contrast=0.85, period=3, tint=(92, 128, 204), alpha=0.5, tint_night=(120, 150, 220), alpha_night=0.45),
        P.CENTRE: dict(ansi=(11, 11), contrast=0.6, period=3, tint=(228, 186, 70), alpha=0.65, tint_night=(230, 190, 90), alpha_night=0.5),
        P.RIBBON: dict(ansi=(12, 12), tone=-0.02, contrast=0.9, gamma=1.2, period=4, cross=0.62, tint=(68, 96, 160), alpha=0.42,
                       tint_night=(100, 130, 200), alpha_night=0.38),
    }
    return engrave(b, mats, crease=-2.0, depth_jump=1e9)


@engraving
def vase():
    b = P.vase_sheet(engraving=True).done()
    mats = {
        P.V_STEM: dict(GREEN, ansi=(10, 10), tint=(104, 126, 66), alpha=0.34, tint_night=(120, 150, 80), alpha_night=0.3),
        P.V_LEAF: dict(GREEN, ansi=(10, 10), tint=(92, 122, 62), alpha=0.36, tint_night=(110, 146, 76), alpha_night=0.3),
        P.V_SEPAL: dict(GREEN, ansi=(10, 10), tint=(96, 124, 64), alpha=0.36, tint_night=(110, 146, 76), alpha_night=0.3),
        P.V_IRIS: dict(ansi=(13, 13), tone=-0.08, gamma=1.3, period=4, cross=0.66, tint=(156, 124, 204), alpha=0.42,
                       tint_night=(176, 146, 224), alpha_night=0.38),
        P.V_FALL: dict(ansi=(5, 5), tone=0.0, gamma=1.2, period=4, cross=0.6, tint=(98, 72, 162), alpha=0.5,
                       tint_night=(132, 104, 204), alpha_night=0.42),
        P.V_BEARD: dict(ansi=(11, 11), tone=0.2, contrast=0.6, period=3, tint=(226, 180, 60), alpha=0.7, tint_night=(230, 190, 90), alpha_night=0.55),
        P.V_TULIP: dict(ansi=(9, 9), tone=-0.1, contrast=0.85, gamma=1.4, period=5, cross=0.66, tint=(206, 70, 82), alpha=0.44,
                        tint_night=(220, 100, 112), alpha_night=0.38),
        P.V_TULIP2: dict(ansi=(11, 11), tone=-0.12, gamma=1.4, period=5, cross=0.7, tint=(228, 186, 70), alpha=0.5,
                         tint_night=(230, 190, 90), alpha_night=0.4),
        P.V_DAFF: dict(ansi=(11, 11), tone=-0.12, gamma=1.4, period=4, cross=0.7, tint=(236, 200, 84), alpha=0.45,
                       tint_night=(236, 206, 110), alpha_night=0.38),
        P.V_TRUMPET: dict(ansi=(3, 3), tone=-0.02, period=3, tint=(214, 120, 50), alpha=0.55, tint_night=(220, 140, 70), alpha_night=0.45),
        P.V_VASE: dict(ansi=(14, 14), tone=-0.12, contrast=0.9, gamma=1.3, period=5, cross=0.62, tint=(104, 160, 128), alpha=0.45,
                       tint_night=(118, 176, 142), alpha_night=0.36),
        P.V_BAND: dict(ansi=(3, 3), tone=0.05, period=4, cross=0.6, tint=(150, 112, 38), alpha=0.5, tint_night=(176, 136, 56), alpha_night=0.4),
        P.V_MOUTH: dict(tone=0.9, contrast=0.2, period=3, night=False),
        P.V_SHADOW: dict(tone=0.32, contrast=0.0, period=4, outline=False, night=False),
    }
    return engrave(b, mats, crease=-2.0, depth_jump=1e9)


# ═════════════════════════════════════════════════════════════════════════════════════════
#  the machines (3D): rendered again at full size, with hatch coordinates for each surface
# ═════════════════════════════════════════════════════════════════════════════════════════
@njit(fastmath=True)
def clockwork_hatch(mat, x, y, z, nx, ny, nz):
    if abs(ny) < 0.5:                                  # a side: lines run round it
        return y, 0.7071 * (x + z)
    if mat == 3 or mat == 8 or mat == 9:               # a wheel: circles round its arbor, spokes across
        best, cx, cz = 1e9, 0.0, 0.0
        for k in range(P.CW_GEARS.shape[0]):
            g = P.CW_GEARS[k]
            r = math.sqrt((x - g[0]) ** 2 + (z - g[1]) ** 2)
            if r <= g[4] + 1.3 * g[6] and y > g[2] - 0.1 and -g[3] < best:
                best, cx, cz = -g[3], g[0], g[1]
        if mat == 8:
            cx, cz = P.CWBAL[0], P.CWBAL[1]
        lx, lz = x - cx, z - cz
        return math.sqrt(lx * lx + lz * lz), math.atan2(lz, lx) * 2.2
    if mat == 6:                                       # bridges
        return 0.8 * x + 0.6 * z, -0.6 * x + 0.8 * z
    if mat == 2:                                       # the plate
        return 0.5 * x + 0.866 * z, -0.866 * x + 0.5 * z
    return 0.7071 * (x - z), 0.7071 * (x + z)


@engraving
def clockwork():
    L = np.array([[-0.55, 0.72, -0.42, 0.62, 14.0], [0.6, 0.6, 0.5, 0.22, 0.0]])
    L[:, :3] /= np.linalg.norm(L[:, :3], axis=1, keepdims=True)
    b = rendered("clockwork", lambda: make_renderer(P.clockwork_scene, clockwork_hatch)(
        W, 600, (-0.3, 30.0, 7.6, -0.3, 0.0, 0.7), 40.0, L, tmax=90.0, ao_scale=0.6, ambient=0.34))
    silver = dict(tint=(196, 196, 186), alpha=0.22, tint_night=(176, 180, 200), alpha_night=0.18, ansi=(7, 7))
    mats = {
        1: dict(tone=-0.35, contrast=1.4, period=4, outline=False, night=False),           # the table: only shadows
        2: dict(tone=-0.12, contrast=0.9, gamma=1.2, period=5, cross=0.6, night_scale=0.62, **silver),   # the plate
        3: dict(tone=-0.1, contrast=0.85, gamma=1.3, period=4, cross=0.66, tint=(214, 170, 72), alpha=0.45,
                tint_night=(226, 186, 92), alpha_night=0.38, ansi=(11, 11)),                  # brass wheels
        4: dict(tone=-0.05, contrast=0.9, period=3, tint=(150, 156, 172), alpha=0.3, ansi=(7, 7)),   # steel
        5: dict(tone=0.05, contrast=0.7, period=3, tint=(196, 40, 64), alpha=0.75, tint_night=(224, 72, 96), alpha_night=0.6,
                ansi=(1, 9)),                                                                  # rubies
        6: dict(tone=-0.15, contrast=0.9, gamma=1.3, period=4, cross=0.62, **silver),       # bridges
        7: dict(tone=0.0, contrast=0.8, period=3, tint=(60, 82, 176), alpha=0.6, tint_night=(104, 132, 224), alpha_night=0.5,
                ansi=(12, 12)),                                                                # blued screws
        8: dict(tone=-0.1, contrast=0.85, period=4, tint=(222, 182, 82), alpha=0.5, tint_night=(230, 192, 100), alpha_night=0.42,
                ansi=(11, 11)),                                                                # the balance
        9: dict(tone=0.0, contrast=0.85, gamma=1.2, period=4, cross=0.6, tint=(190, 150, 62), alpha=0.45,
                tint_night=(206, 168, 80), alpha_night=0.38, ansi=(3, 3)),                    # the lower wheels, in shade
    }
    return engrave(b, mats, crease=0.3, depth_jump=0.02, use_oid=False)


@njit(fastmath=True)
def orrery_hatch(mat, x, y, z, nx, ny, nz):
    r, a = math.sqrt(x * x + z * z), math.atan2(z, x)
    if mat == 2 or ((mat == 3 or mat == 4 or mat == 15) and ny > 0.6):    # flat rings and tops: circles
        return r, a * 3.0
    if abs(ny) < 0.6 and (mat == 3 or mat == 4 or mat == 5 or mat == 15):  # sides and posts: lines round them
        return y, a * 3.0
    if mat == 5:                                                            # the arms, seen from above
        return a * 4.0, r
    if mat >= 6 and mat != 13:                                              # spheres: lines of latitude
        return y, x + z
    return x - z, x + z


def dots(cut, buf, pts, every=5, ink_night=True):
    """a dotted line through the air, where nothing stands in front"""
    H, W_ = buf.mat.shape
    seen = set()
    for x0, y0 in pts:
        i, j = int(math.floor(x0)), int(math.floor(y0))
        if (i, j) in seen or not (0 <= i < W_ and 0 <= j < H):
            continue
        seen.add((i, j))
        if (len(seen) % every == 0) and buf.mat[j, i] == 0:
            cut.ink_d[j, i] = True
            cut.ink_n[j, i] = ink_night


@engraving
def orrery():
    cam, fov = (0.0, 13.0, 24.0, 0.0, 0.9, 0.0), 31.0
    L = np.array([[-0.5, 0.78, 0.42, 0.75, 16.0], [0.6, 0.4, 0.7, 0.2, 0.0]])
    L[:, :3] /= np.linalg.norm(L[:, :3], axis=1, keepdims=True)
    H = 448
    b = rendered("orrery", lambda: make_renderer(P.orrery_scene, orrery_hatch)(W, H, cam, fov, L, tmax=80.0, ao_scale=0.5, ambient=0.36))
    P.orrery_paint(b)
    brass = dict(tone=-0.08, contrast=0.9, gamma=1.25, period=4, cross=0.64, tint=(214, 170, 72), alpha=0.42,
                 tint_night=(226, 186, 92), alpha_night=0.36, ansi=(11, 11))
    planet = dict(tone=-0.05, contrast=0.95, gamma=1.2, period=3)
    mats = {
        2: dict(tone=-0.1, contrast=0.8, period=4, tint=(222, 210, 180), alpha=0.3, tint_night=(200, 196, 216), alpha_night=0.2,
                ansi=(7, 7)),
        3: brass,
        4: dict(brass, tone=-0.14, tint=(228, 190, 86)),
        5: dict(tone=-0.05, contrast=0.9, period=3, tint=(150, 156, 172), alpha=0.25, ansi=(7, 7)),
        6: dict(tone=-0.2, contrast=0.7, gamma=1.4, period=4, tint=(238, 190, 70), alpha=0.6, tint_night=(244, 204, 96), alpha_night=0.55,
                ansi=(11, 11)),
        7: dict(planet, tint=(170, 166, 160), alpha=0.35, ansi=(7, 7)),          # mercury
        8: dict(planet, tint=(226, 190, 110), alpha=0.5, ansi=(11, 11)),         # venus
        9: dict(planet, tint=(70, 110, 190), alpha=0.55, tint_night=(100, 140, 220), alpha_night=0.5, ansi=(12, 12)),   # the seas
        16: dict(planet, tint=(92, 140, 70), alpha=0.55, tint_night=(120, 168, 90), alpha_night=0.5, ansi=(10, 10)),    # the land
        10: dict(planet, tint=(196, 84, 60), alpha=0.55, tint_night=(220, 110, 84), alpha_night=0.5, ansi=(9, 9)),      # mars
        11: dict(planet, tint=(214, 170, 120), alpha=0.5, ansi=(3, 11)),         # jupiter
        12: dict(planet, tint=(222, 196, 120), alpha=0.5, ansi=(11, 11)),        # saturn
        13: dict(tone=-0.05, contrast=0.8, period=3, tint=(200, 190, 160), alpha=0.35, ansi=(7, 7)),
        14: dict(planet, tint=(176, 176, 176), alpha=0.3, ansi=(7, 7)),
        15: dict(tone=0.08, contrast=0.9, gamma=1.1, period=4, cross=0.58, tint=(130, 54, 40), alpha=0.5,
                 tint_night=(160, 80, 60), alpha_night=0.45, ansi=(1, 1)),       # turned mahogany
    }
    cut = engrave(b, mats, crease=0.3, depth_jump=0.02, use_oid=False)
    # the orbits, dotted through the air; the ruling of the zodiac
    t = np.linspace(0, 2 * math.pi, 3000)
    for R, a, ps, pm in P.OR_PLANETS:
        dots(cut, b, project(cam, fov, W, H, np.column_stack([R * np.cos(t), np.full_like(t, P.OR_PY), R * np.sin(t)])), 4)
    for k in range(36):
        tk = math.radians(k * 10.0)
        r0 = P.OR_RING[0] if k % 3 == 0 else P.OR_RING[1] - 0.3
        s_ = np.linspace(r0, P.OR_RING[1], 40)
        for x0, y0 in project(cam, fov, W, H, np.column_stack([s_ * math.cos(tk), np.full_like(s_, 0.01), s_ * math.sin(tk)])):
            i, j = int(x0), int(y0)
            if 0 <= i < W and 0 <= j < H and b.mat[j, i] == 2:
                cut.ink_d[j, i] = cut.ink_n[j, i] = True
    return cut


@njit(fastmath=True)
def nave_hatch(mat, x, y, z, nx, ny, nz):
    if mat == 1:                                       # the floor: lines running away down the nave
        return x, 0.4 * z
    if mat == 4:                                       # the vault: lines across, following its curve
        return z, x
    if mat == 3:                                       # the piers: lines up them
        return x - 0.3 * z, y
    if abs(ny) > 0.6:                                  # ceilings, ledges, abaci: lines across
        return z, x
    if abs(nx) > 0.6:                                  # walls along the nave: courses
        return y, z
    return y, x


GLASS_NOT = (0, 6, 7, 8, 15)                       # palette slots that are not glass


GLASS_RGB = {"blue": (44, 72, 156), "ruby": (172, 36, 52), "gold": (214, 168, 60), "green": (56, 118, 82),
             "violet": (110, 64, 140), "sky": (88, 128, 196)}


def glass(cut, sel, cell, seed, colour, came=0.8):
    """stained glass in `sel`: Voronoi pieces of about `cell` px, coloured by colour(hash, mask) -> (n, 3)
    rgb, each a little lighter or darker; the leads between them are ink by day, dark by night"""
    H, W_ = sel.shape
    cid, edge = P._voronoi(H, W_, cell, seed)
    hsh = P.cell_hash(cid // 1000, cid % 1000)
    rgb = colour(hsh, sel).astype(np.float64)
    k = (0.85 + 0.3 * ((hsh[sel] // 100) % 10) / 9.0)[:, None]
    rgb = np.clip(rgb * k, 0, 255)
    lead = sel & (edge < came)
    cut.tint_d[sel] = rgb
    cut.a_d[sel] = 0.6
    cut.tint_n[sel] = np.minimum(rgb * 1.3 + 25, 255)
    cut.a_n[sel] = 0.72
    # in the palette each piece is solid, its nearest colour of glass
    cut.slot_d[sel] = nearest(rgb, PALETTE, GLASS_NOT)
    cut.slot_n[sel] = nearest(cut.tint_n[sel], NIGHT, GLASS_NOT)
    cut.solid |= sel
    cut.ink_d[sel] = False
    cut.ink_n[sel] = False
    cut.ink_d[lead] = True
    cut.a_n[lead] = 0.0
    cut.slot_n[lead] = -1
    return lead


@engraving
def nave():
    cam, fov = (0.0, 1.75, -1.0, 0.0, 9.5, 40.0), 72.0
    L = np.array([[0.45, 0.8, -0.3, 1.1, 120.0], [0.0, 0.3, -1.0, 0.3, 0.0], [0.0, -1.0, 0.0, 0.16, 0.0]])
    L[:, :3] /= np.linalg.norm(L[:, :3], axis=1, keepdims=True)
    H = 720
    b = rendered("nave", lambda: make_renderer(P.nave_scene, nave_hatch)(
        W, H, cam, fov, L, tmax=130.0, ao_scale=1.4, steps=320, relax=0.8, ambient=0.45))
    beams = P.nave_light(b, cam, fov, L)
    b.tone_add[b.mat == 1] *= 0.6                                                       # a quieter chequer
    b.tone_add -= 0.55 * (1.0 - np.exp(-beams * 0.3)) * ((b.mat < 30) | (b.mat > 34))    # the sunbeams lighten the air
    stone = dict(tone=-0.12, contrast=0.9, gamma=1.3, period=4, cross=0.62, solid=1.1,
                 tint=(200, 186, 156), alpha=0.16, tint_night=(170, 160, 150), alpha_night=0.1, ansi=(7, 7))
    mats = {1: dict(stone, tone=-0.24, night_from=0.6), 2: stone, 3: stone, 4: stone, 5: dict(stone, tone=-0.06)}
    for k, c in enumerate(("blue", "ruby", "gold", "green", "violet")):     # sunlit stone takes the glass's colour
        mats[30 + k] = dict(stone, tone=-0.15, tint=GLASS_RGB[c], alpha=0.42, tint_night=GLASS_RGB[c], alpha_night=0.5,
                            ansi=((12, 12), (9, 9), (11, 11), (10, 10), (13, 13))[k])
    cut = engrave(b, mats, crease=0.3, depth_jump=0.06, use_oid=False)
    names = ["blue", "ruby", "gold", "green", "violet"]
    pal = np.array([GLASS_RGB[n] for n in names], np.float64)

    def colour(hsh, sel):
        p = hsh[sel] % 100
        return pal[np.select([p < 58, p < 74, p < 86, p < 94], [0, 1, 2, 3], 4)]
    glass(cut, b.mat == 0, 12.8, 7, colour)
    return cut


@engraving
def rosewindow():
    H = W
    b = Buffers(W, H)
    jj, ii = np.mgrid[0:H, 0:W].astype(np.float64)
    c0 = W / 2.0
    X, Y = ii + 0.5 - c0, jj + 0.5 - c0
    r = np.hypot(X, Y)
    th = np.arctan2(Y, X)
    best = np.full((H, W), 1e9)          # distance outside the nearest stone bar (negative inside)
    along = np.zeros((H, W))             # signed offset from that bar's centre line
    halfw = np.ones((H, W))

    def bar(d, w):
        nonlocal best
        e = np.abs(d) - w
        m = e < best
        best = np.where(m, e, best)
        along[m] = d[m]
        halfw[m] = w

    def fold(n, offset=0.0):
        a = (th + offset) % (2 * math.pi / n) - math.pi / n
        return r * np.cos(a), r * np.sin(a)

    # the same window as the ANSI plate (tools/plates.py), at the page's resolution
    for rr, w in ((292, 8.0), (229, 6.5), (104, 6.5), (38, 4.5)):
        bar(r - rr, w)
    u, v = fold(24)
    bar(np.hypot(u - 258.0, v) - 18.0, 3.6)
    u, v = fold(12, math.pi / 12)
    seg = np.where((u > 104) & (u < 229), v, np.hypot(np.where(u < 104, u - 104, u - 229), v))
    bar(seg, 5.5)
    u, v = fold(12)
    spring, span = 168.0, 2 * 168.0 * math.sin(math.pi / 12) * 0.92
    Rk = span * 0.95
    for s_ in (-1.0, 1.0):
        cv = s_ * (Rk - span / 2)
        d = np.hypot(u - spring, v + cv) - Rk
        d = np.where((u > spring) & (u < 229) & (s_ * v >= -1.0), d, 1e9)
        bar(d, 4.4)
    u, v = fold(8)
    bar(np.hypot(u - 66.0, v) - 30.0, 4.4)
    stone = (best < 0) & (r < 300)
    boss = r < 17
    stone |= boss
    prof = np.sqrt(np.clip(1.0 - (along / halfw) ** 2, 0, 1)) * halfw
    prof[boss] = np.sqrt(np.clip(1 - (r[boss] / 17.0) ** 2, 0, 1)) * 10
    gy, gx = np.gradient(prof)
    l = np.sqrt(gx * gx + gy * gy + 1.0)
    nx, ny, nz = -gx / l, -gy / l, 1.0 / l
    Ld = np.array([-0.5, -0.62, 0.6]); Ld /= np.linalg.norm(Ld)
    lit = 0.35 + 0.65 * np.clip(nx * Ld[0] + ny * Ld[1] + nz * Ld[2], 0, 1)
    reveal = (r >= 300) & (r < 318)
    wall = r >= 318
    b.mat[stone] = 1
    b.mat[reveal] = 3
    b.mat[wall] = 2
    b.light[stone] = lit[stone]
    b.light[reveal] = 0.5 + 0.45 * np.clip(-(X[reveal] * Ld[0] + Y[reveal] * Ld[1]) / r[reveal], -1, 1)
    b.n[..., 0], b.n[..., 1], b.n[..., 2] = nx, ny, nz
    b.depth[:] = 1.0
    # hatching: along each moulding, round the reveal, in courses on the wall
    b.h1[stone], b.h2[stone] = along[stone], (r * th)[stone]
    b.h1[boss], b.h2[boss] = r[boss], (r * th)[boss]
    b.h1[reveal], b.h2[reveal] = r[reveal], (r * th)[reveal]
    b.h1[wall], b.h2[wall] = jj[wall], (ii + jj)[wall]
    # the wall: courses of ashlar, each block its own tone; joints and the carved corner roundels in ink
    course, block = 28, 64
    row = (jj // course).astype(int)
    col = ((ii + (row % 2) * (block // 2)) // block).astype(int)
    rng = np.random.default_rng(5)
    b.light[wall] = (0.62 + rng.normal(0, 0.06, (row.max() + 1, col.max() + 1))[row, col])[wall]
    joint = wall & ((jj % course < 1) | ((ii + (row % 2) * (block // 2)) % block < 1))
    ring_ink = np.zeros((H, W), bool)
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        ccx, ccy = c0 + sx * 262, c0 + sy * 262
        rc = np.hypot(ii + 0.5 - ccx, jj + 0.5 - ccy)
        joint &= rc > 46
        b.light[wall & (rc < 42)] -= 0.12
        ring_ink |= np.abs(rc - 42) < 0.75
        for k in range(4):                              # a blind quatrefoil carved in it
            a = math.pi / 4 + k * math.pi / 2
            rq = np.hypot(ii + 0.5 - (ccx + 16 * math.cos(a)), jj + 0.5 - (ccy + 16 * math.sin(a)))
            ring_ink |= np.abs(rq - 14.4) < 0.7
    b.ink = joint | (ring_ink & wall)
    mats = {
        1: dict(tone=-0.02, contrast=0.9, gamma=1.2, period=4, cross=2.0, tint=(196, 182, 150), alpha=0.22,
                tint_night=(170, 154, 124), alpha_night=0.16, ansi=(7, 7)),
        2: dict(tone=-0.12, gamma=1.0, period=5, cross=0.7, tint=(200, 186, 156), alpha=0.16, tint_night=(160, 146, 116),
                alpha_night=0.06, night=False, ansi=(7, 7)),
        3: dict(tone=-0.08, contrast=0.8, gamma=1.3, period=4, cross=0.75, tint=(190, 176, 146), alpha=0.2,
                tint_night=(160, 146, 116), alpha_night=0.14, ansi=(7, 7)),
    }
    cut = engrave(b, mats, crease=-2.0, depth_jump=1e9, use_oid=False)
    # the glass: a colour for each zone, a few pieces in others
    a24 = th % (2 * math.pi / 24) - math.pi / 24
    in_roundel = np.hypot(r * np.cos(a24) - 258.0, r * np.sin(a24)) < 18.0
    zone = np.select([r < 38, r < 104, r < 229, in_roundel], [0, 1, 2, 3], 4)
    field = {0: "gold", 1: "ruby", 2: "blue", 3: "ruby", 4: "sky"}
    accents = {0: ["gold"], 1: ["blue", "gold"], 2: ["gold", "green", "ruby", "violet"], 3: ["ruby"], 4: ["sky"]}

    def colour(hsh, sel):
        out = np.zeros(hsh.shape + (3,))
        for zk in range(5):
            m = sel & (zone == zk)
            pick = (hsh % 100) < 22
            acc = np.array([GLASS_RGB[n] for n in accents[zk]], np.float64)
            out[m] = np.where(pick[m][:, None], acc[(hsh[m] // 100) % len(acc)], np.array(GLASS_RGB[field[zk]], np.float64))
        return out[sel]
    glass(cut, b.mat == 0, 16.8, 9, colour, came=1.0)
    return cut


TITLES = {"clockwork": "a clockwork movement", "rosewindow": "the rose window", "bouquet": "a bouquet",
          "orrery": "an orrery", "nave": "the nave", "vase": "a vase of spring flowers"}


def main():
    args = sys.argv[1:]
    prev = None
    if "--preview" in args:
        i = args.index("--preview")
        prev = args[i + 1]
        del args[i:i + 2]
        os.makedirs(prev, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    for name in args or list(ENGRAVINGS):
        t0 = time.time()
        cut = ENGRAVINGS[name]()
        sizes = save_ans(cut, os.path.join(OUT, name), TITLES.get(name, name) + ", engraved")
        if prev:
            preview_slots(cut, os.path.join(prev, name + ".png"))
        H, W_ = cut.ink_d.shape
        print(f"{name}: {W_}x{(H + 1) // 2} cells, {sum(sizes) / 1024:.0f} KB, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
