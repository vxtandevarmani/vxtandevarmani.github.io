#!/usr/bin/env python3
"""The plates: ANSI art for the blog, drawn in code.

Each scene is built as geometry (a raymarched 3D scene, or 2D shapes for flowers and tracery),
lit, then turned into 16-colour CP437 pixel art by tools/ansi.py: two pixels to a character,
160 columns wide, written to static/ans/<name>.ans with a SAUCE record.

usage: python3 tools/plates.py                 # every plate
       python3 tools/plates.py clockwork nave  # just these
       python3 tools/plates.py --preview DIR   # also PNG previews, day and night palettes
needs: pip install numpy numba pillow
"""
import math, os, sys
import numpy as np
from numba import njit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render import *  # noqa
from ansi import ansify, downsample, lighten, to_ans, preview

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "static", "ans")
W = 640                      # 2D scenes are drawn at 4x the art and shrunk
COLS = 160                   # the art: 160 columns, 4px a cell on the page
PLATES = {}


def plate(fn):
    PLATES[fn.__name__] = fn
    return fn


def rendered(name, fn):
    """fn() -> Buffers, kept in $PLATES_CACHE (if set) so the ANSI can be tuned without rendering again"""
    cache = os.environ.get("PLATES_CACHE")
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
        np.savez_compressed(path, **{k: getattr(b, k) for k in ("mat", "depth", "n", "light", "sun", "pos", "tone_add", "oid")})
    return b


# ═════════════════════════════════════════════════════════════════════════════════════════
#  a clockwork movement
# ═════════════════════════════════════════════════════════════════════════════════════════
def _layout():
    def step(p, deg, d):
        return (p[0] + d * math.cos(math.radians(deg)), p[1] + d * math.sin(math.radians(deg)))
    m = 0.24                                  # module: one tooth pitch is pi * m (big enough for 160 columns)
    B = (-4.9, 0.0)                           # barrel
    C = step(B, 0, 4.0 + 0.9)                 # centre wheel; its pinion meshes the barrel
    T = step(C, -40, 3.0 + 0.7)               # third
    F = step(T, 60, 2.4 + 0.6)                # fourth
    E = step(F, 100, 2.0 + 0.5)               # escape
    P = step(E, 150, 1.95)                    # pallet fork pivot
    BAL = step(P, 110, 2.6)                   # balance
    K = step(B, 125, 2.2 + 0.8)               # crown wheel, meshes the ratchet
    LO, HI = (0.9, 1.1), (1.75, 1.95)         # two levels for wheels and pinions
    g = []                                    # cx cz y0 y1 R n m phase spokes r_hub r_in spoke_w mat

    def pair(a, b, Ra, Rb, ya, yb, sa, sb, ma=3, mb=4):
        phi = math.atan2(b[1] - a[1], b[0] - a[0])
        na, nb = round(2 * Ra / m), round(2 * Rb / m)
        g.append([a[0], a[1], ya[0], ya[1], Ra, na, m, phi, sa, 0.45, Ra - 0.45, 0.32, ma])
        g.append([b[0], b[1], yb[0], yb[1], Rb, nb, m, phi + math.pi + math.pi / nb, sb, 0.0, 0.0, 0.0, mb])

    pair(B, C, 4.0, 0.9, (0.25, 1.15), (0.25, 1.15), 0, 0, 9)     # barrel teeth -> centre pinion
    pair(C, T, 3.0, 0.7, HI, HI, 4, 0)                             # centre wheel -> third pinion
    pair(T, F, 2.4, 0.6, LO, LO, 5, 0, 9)                          # third wheel -> fourth pinion (lower: darker)
    pair(F, E, 2.0, 0.5, HI, HI, 5, 0)                             # fourth wheel -> escape pinion
    pair(B, K, 2.2, 0.8, (1.38, 1.6), (1.38, 1.6), 0, 6, 4, 4)     # ratchet -> crown wheel (steel)
    return dict(m=m, B=B, C=C, T=T, F=F, E=E, P=P, BAL=BAL, K=K, gears=np.array(g, np.float64))


CW = _layout()
CW_GEARS = CW["gears"]
CW_PTS = np.array([CW[k] for k in ("B", "C", "T", "F", "E", "P", "BAL", "K")], np.float64)
CWB, CWC, CWT, CWF, CWE, CWP, CWBAL, CWK = [tuple(p) for p in CW_PTS]
# the train bridge runs from a pillar near the top edge through the centre, third, fourth and
# escape arbors to a pillar on the right
CW_BRIDGE = np.array([(-1.6, -4.6), CWC, CWT, CWF, CWE, (6.4, 5.1)], np.float64)
CW_COCK = np.array([(8.1, 4.4), CWBAL], np.float64)
CW_BARREL_BRIDGE = np.array([(-8.9, -3.6), CWB, (-8.9, 3.6)], np.float64)
CW_SCREWS = np.array([(9.25 * math.cos(a), 9.25 * math.sin(a), 0.6 * a) for a in np.linspace(0.3, 2 * math.pi + 0.3, 11)[:-1]]
                     + [(-1.6, -4.6, 0.4), (6.4, 5.1, 1.1), (8.1, 4.4, 2.2), (-8.9, -3.6, 0.9), (-8.9, 3.6, 2.7)], np.float64)


@njit(fastmath=True)
def cw_gear(x, y, z, k):
    g = CW_GEARS[k]
    cx, cz, y0, y1, R, n, m, ph, spokes = g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8]
    lx, lz = x - cx, z - cz
    ym, hy = 0.5 * (y0 + y1), 0.5 * (y1 - y0)
    r = length2(lx, lz)
    bound = max(r - (R + 1.2 * m), abs(y - ym) - hy)
    if bound > 0.3:
        return bound
    d2 = sd_gear2(lx, lz, R, n, m, ph)
    if spokes > 0:
        d2 = max(d2, -sd_spokes2(lx, lz, g[9], g[10], int(spokes), g[11], ph * 0.37))
    d = extrude(d2, y - ym, hy)
    return d - 0.01


@njit(fastmath=True)
def cw_polyline(x, z, pts):
    d = 1e9
    for i in range(pts.shape[0] - 1):
        d = min(d, sd_segment2(x, z, pts[i, 0], pts[i, 1], pts[i + 1, 0], pts[i + 1, 1]))
    return d


@njit(fastmath=True)
def cw_screw(x, y, z, sx, sz, rot, ytop):
    lx, lz = x - sx, z - sz
    head = extrude(length2(lx, lz) - 0.3, y - (ytop + 0.11), 0.11) - 0.02
    if head > 0.4:
        return head
    c, s = math.cos(rot), math.sin(rot)
    u, v = c * lx + s * lz, -s * lx + c * lz
    slot = sd_box3(u, y - (ytop + 0.24), v, 0.34, 0.08, 0.045)
    return max(head, -slot)


@njit(fastmath=True)
def cw_jewel(x, y, z, jx, jz, ytop):
    lx, lz = x - jx, z - jz
    r = length2(lx, lz)
    d = extrude(r - 0.34, y - (ytop + 0.06), 0.06) - 0.02
    return max(d, -(extrude(r - 0.07, y - (ytop + 0.12), 0.07)))


@njit(fastmath=True)
def clockwork_scene(x, y, z):
    # ground the movement rests on (only its shadow shows)
    best, mat = y + 0.62, 1
    # main plate
    r = length2(x, z)
    d = extrude(r - 10.0, y + 0.3, 0.3) - 0.04
    if d < best:
        best, mat = d, 2
    if y > 3.8 or r > 12.5:                              # nothing up here: a safe lower bound
        return min(best, max(y - 3.7, r - 12.2)), mat
    # wheels and pinions
    for k in range(CW_GEARS.shape[0]):
        d = cw_gear(x, y, z, k)
        if d < best:
            best, mat = d, int(CW_GEARS[k, 12])
    # barrel drum and its cover under the ratchet
    bx, bz = x - CWB[0], z - CWB[1]
    rb = length2(bx, bz)
    d = extrude(rb - 3.72, y - 0.8, 0.58) - 0.02
    if d < best:
        best, mat = d, 9
    # arbors
    for k in range(5):                                   # barrel, centre, third, fourth, escape
        px, pz = CW_PTS[k, 0], CW_PTS[k, 1]
        d = extrude(length2(x - px, z - pz) - 0.13, y - 1.15, 1.15)
        if d < best:
            best, mat = d, 4
    # escape wheel: fifteen club teeth
    ex, ez = x - CWE[0], z - CWE[1]
    re = length2(ex, ez)
    if re < 2.0 and abs(y - 1.0) < 0.3:
        a = math.atan2(ez, ex) * 15.0 / (2.0 * math.pi) + 0.3
        f = a - math.floor(a)
        edge = 1.1 + 0.6 * (1.0 - f) ** 1.4
        d2 = max(re - edge, -sd_spokes2(ex, ez, 0.3, 0.86, 4, 0.22, 0.5))
        d = extrude(d2 * 0.6, y - 1.0, 0.08)
        if d < best:
            best, mat = d, 9
    # pallet fork: lever toward the balance, two arms with ruby pallets at the escape wheel
    pdx, pdz = CWE[0] - CWP[0], CWE[1] - CWP[1]
    pl = length2(pdx, pdz)
    pdx, pdz = pdx / pl, pdz / pl
    qx, qz = -pdz, pdx
    a1x, a1z = CWP[0] + pdx * 0.9 + qx * 0.8, CWP[1] + pdz * 0.9 + qz * 0.8
    a2x, a2z = CWP[0] + pdx * 0.9 - qx * 0.8, CWP[1] + pdz * 0.9 - qz * 0.8
    lvx, lvz = CWP[0] + (CWBAL[0] - CWP[0]) * 0.62, CWP[1] + (CWBAL[1] - CWP[1]) * 0.62
    d2 = min(sd_segment2(x, z, CWP[0], CWP[1], lvx, lvz) - 0.15,
             min(sd_segment2(x, z, CWP[0], CWP[1], a1x, a1z), sd_segment2(x, z, CWP[0], CWP[1], a2x, a2z)) - 0.13)
    d = extrude(d2, y - 0.98, 0.06)
    if d < best:
        best, mat = d, 4
    for sgn in (-1.0, 1.0):
        jx, jz = CWP[0] + pdx * 1.15 + qx * 0.8 * sgn, CWP[1] + pdz * 1.15 + qz * 0.8 * sgn
        d = sd_box3(x - jx, y - 0.98, z - jz, 0.14, 0.08, 0.14)
        if d < best:
            best, mat = d, 5
    # balance wheel: rim, three arms, timing screws; hairspring underneath
    lx, lz = x - CWBAL[0], z - CWBAL[1]
    rl = length2(lx, lz)
    if rl < 3.0 and y > 2.0 and y < 3.6:
        rim = max(abs(rl - 2.27) - 0.13, -1.0)
        arms = max(-sd_spokes2(lx, lz, 0.0, 2.2, 3, 0.2, 0.4), rl - 2.25)
        d = extrude(min(min(rim, arms), rl - 0.32), y - 2.72, 0.12) - 0.01
        if d < best:
            best, mat = d, 8
        u, v = rep_angle(lx, lz, 16, 0.2)
        d = sd_segment3(u, y, v, 2.36, 2.72, 0.0, 2.62, 2.72, 0.0) - 0.085
        if d < best:
            best, mat = d, 7
        # hairspring: archimedean spiral, 5 turns
        a = math.atan2(lz, lx)
        b = (1.65 - 0.35) / (5.0 * 2.0 * math.pi)
        kk = math.floor((rl - 0.35 - b * a) / (2.0 * math.pi * b) + 0.5)
        kk = max(0.0, min(4.0, kk))
        rs = 0.35 + b * (a + 2.0 * math.pi * kk)
        d2 = abs(rl - rs) - 0.05
        d2 = max(d2, max(rl - 1.7, 0.3 - rl))
        d = extrude(d2, y - 2.4, 0.05)
        if d < best:
            best, mat = d, 7
        d = extrude(rl - 0.12, y - 2.9, 0.55)                 # balance staff
        if d < best:
            best, mat = d, 4
    # bridges: train bridge, barrel bridge, balance cock (with a wide end)
    d = extrude(cw_polyline(x, z, CW_BRIDGE) - 0.4, y - 2.3, 0.13) - 0.03
    if d < best:
        best, mat = d, 6
    d = extrude(cw_polyline(x, z, CW_BARREL_BRIDGE) - 0.5, y - 2.05, 0.13) - 0.03
    if d < best:
        best, mat = d, 6
    dc = min(cw_polyline(x, z, CW_COCK) - 0.45, length2(lx, lz) - 0.9)
    d = extrude(dc, y - 3.22, 0.12) - 0.03
    if d < best:
        best, mat = d, 6
    # pillars under the bridge ends
    for k in range(CW_SCREWS.shape[0] - 5, CW_SCREWS.shape[0]):
        sx, sz = CW_SCREWS[k, 0], CW_SCREWS[k, 1]
        top = 2.17 if k == CW_SCREWS.shape[0] - 5 or k == CW_SCREWS.shape[0] - 4 else (3.1 if k == CW_SCREWS.shape[0] - 3 else 1.92)
        d = extrude(length2(x - sx, z - sz) - 0.42, y - top * 0.5, top * 0.5)
        if d < best:
            best, mat = d, 6
    # jewels on the bridges
    for k in (1, 2, 3, 4):
        d = cw_jewel(x, y, z, CW_PTS[k, 0], CW_PTS[k, 1], 2.43)
        if d < best:
            best, mat = d, 5
    d = cw_jewel(x, y, z, CWBAL[0], CWBAL[1], 3.34)
    if d < best:
        best, mat = d, 5
    d = cw_jewel(x, y, z, CWB[0], CWB[1], 2.18)
    if d < best:
        best, mat = d, 5
    # screws: round the plate, and on the bridge ends
    n = CW_SCREWS.shape[0]
    for k in range(n):
        sx, sz, rot = CW_SCREWS[k, 0], CW_SCREWS[k, 1], CW_SCREWS[k, 2]
        top = 0.0 if k < n - 5 else (2.43 if k < n - 3 else (3.34 if k == n - 3 else 2.18))
        d = cw_screw(x, y, z, sx, sz, rot, top)
        if d < best:
            best, mat = d, 7
    # winding stem and crown, out through the plate edge
    kx, kz = CWK[0], CWK[1]
    kl = length2(kx, kz)
    ux, uz = kx / kl, kz / kl
    s0x, s0z = kx + ux * 0.8, kz + uz * 0.8
    s1x, s1z = ux * 10.7, uz * 10.7
    d = sd_segment3(x, y, z, s0x, 0.55, s0z, s1x, 0.55, s1z) - 0.2
    if d < best:
        best, mat = d, 4
    cr = (x - ux * 11.25) * ux + (z - uz * 11.25) * uz            # along the stem
    cq = -(x * uz - z * ux)                                       # across
    rr = length2(cq, y - 0.55)
    ang = math.atan2(y - 0.55, cq)
    knurl = 0.62 + 0.05 * math.cos(ang * 18.0)
    d = extrude(rr - knurl, cr, 0.5) * 0.8 - 0.03
    if d < best:
        best, mat = d, 3
    return best, mat


@plate
def clockwork():
    """a watch movement: barrel, train of wheels, escapement, balance, bridges, jewels, screws"""
    f, h = 3, 150
    L = np.array([[-0.55, 0.72, -0.42, 0.62, 14.0], [0.6, 0.6, 0.5, 0.22, 0.0]])
    L[:, :3] /= np.linalg.norm(L[:, :3], axis=1, keepdims=True)
    buf = rendered("clockwork", lambda: make_renderer(clockwork_scene)(
        COLS * f, h * f, (-0.3, 30.0, 7.6, -0.3, 0.0, 0.7), 40.0, L, tmax=90.0, ao_scale=0.6, ambient=0.34))
    o = downsample(buf, f)
    mats = {
        1: dict(ramp=[0, -1, -1, -1], lift=-0.3, gain=1.5, edge=0),        # the table: only shadows show
        2: dict(ramp=[0, 8, 7, 7], inner=0),                             # the plate, german silver
        3: dict(ramp=[8, 3, 11, 11, 15], gain=0.86, inner=0),            # brass wheels, the upper ones
        4: dict(ramp=[8, 7, 15], gain=0.7, inner=0),                     # steel
        5: dict(ramp=[1, 9, 9, 15], gain=0.8, bevel=(15, 1)),            # rubies, with a glint
        6: dict(ramp=[8, 7, 15, 15], gain=0.9, bevel=(15, 8)),           # bridges, polished bright, bevelled
        7: dict(ramp=[4, 12, 14]),                                       # blued screws and hairspring
        8: dict(ramp=[3, 11, 11, 15], inner=0),                          # balance wheel, gold
        9: dict(ramp=[0, 8, 3, 3, 11], gain=0.9, inner=0),               # the lower wheels, in their shade
    }
    return ansify(o, mats, depth_jump=0.02, crease=0.3, side="far"), "a clockwork movement"


# ═════════════════════════════════════════════════════════════════════════════════════════
#  a tourbillon: the escapement and balance carried in a rotating cage, under a fixed bridge
# ═════════════════════════════════════════════════════════════════════════════════════════
TB_TH = math.radians(55.0)                 # the cage's angle in this still: caught mid-rotation
TB_RC = 3.35                               # the cage: three posts stand on this circle
TB_YL = 0.5                                # the lower cage wheel
TB_YU = 2.62                               # the upper cage bar
TB_YB = 3.08                               # the balance rides on top of the cage
TB_ESC = 1.55                              # the escape wheel, offset along one cage arm
TB_ESCX, TB_ESCZ = TB_ESC * math.cos(TB_TH), TB_ESC * math.sin(TB_TH)
TB_PP = 0.82                               # the pallet-fork pivot, nearer the centre on the arm
TB_PPX, TB_PPZ = TB_PP * math.cos(TB_TH), TB_PP * math.sin(TB_TH)
TB_BA = math.radians(-7.0)                 # the fixed upper bridge comes in from this edge
TB_BAX, TB_BAZ = math.cos(TB_BA), math.sin(TB_BA)
# blued screws: a ring framing the cage, one on each cage post, one on the fixed bridge
TB_SCREWS = np.array(
    [(4.1 * math.cos(a), 4.1 * math.sin(a), 0.6 * a) for a in np.linspace(0.4, 2 * math.pi + 0.4, 9)[:-1]]
    + [(TB_RC * math.cos(TB_TH + k * 2 * math.pi / 3), TB_RC * math.sin(TB_TH + k * 2 * math.pi / 3), 0.5 * k)
       for k in range(3)]
    + [(3.0 * TB_BAX, 3.0 * TB_BAZ, 2.3)], np.float64)


@njit(fastmath=True)
def tourbillon_scene(x, y, z):
    best, mat = y + 0.62, 1                                  # the table: only its shadow shows
    r = length2(x, z)
    d = extrude(r - 4.5, y + 0.3, 0.3) - 0.04               # the round main plate, german silver
    if d < best:
        best, mat = d, 2
    if y > 4.0 or r > 6.2:
        return min(best, max(y - 3.9, r - 5.9)), mat
    # a fixed wheel at the centre, which the escape pinion rolls around as the cage turns
    d = extrude(sd_gear2(x, z, 1.15, round(2 * 1.15 / 0.2), 0.2, 0.0), y - 0.52, 0.2) - 0.02
    if d < best:
        best, mat = d, 3
    d = extrude(r - 0.4, y - 0.95, 0.9)                     # the fixed centre arbor
    if d < best:
        best, mat = d, 4
    # the rotating cage: a lower wheel, three posts, an upper three-armed bar
    d = extrude(abs(r - TB_RC) - 0.16, y - TB_YL, 0.12) - 0.02
    if d < best:
        best, mat = d, 6
    for k in range(3):
        a = TB_TH + k * 2.0 * math.pi / 3.0
        px, pz = TB_RC * math.cos(a), TB_RC * math.sin(a)
        seg = sd_segment2(x, z, 0.0, 0.0, px, pz)
        d = extrude(seg - 0.15, y - TB_YL, 0.1) - 0.02      # lower arm
        if d < best:
            best, mat = d, 6
        d = extrude(seg - 0.14, y - TB_YU, 0.09) - 0.02     # upper arm
        if d < best:
            best, mat = d, 6
        d = extrude(length2(x - px, z - pz) - 0.14, y - 0.5 * (TB_YL + TB_YU), 0.5 * (TB_YU - TB_YL))
        if d < best:                                        # the post
            best, mat = d, 4
    d = extrude(r - 0.5, y - 0.5 * (TB_YL + TB_YU), 0.5 * (TB_YU - TB_YL) + 0.2)   # the cage's centre column
    if d < best:
        best, mat = d, 4
    d = extrude(r - 0.62, y - TB_YU, 0.12) - 0.02           # upper centre boss
    if d < best:
        best, mat = d, 6
    # the escape wheel (fifteen club teeth) and its pinion, carried in the cage
    ex, ez = x - TB_ESCX, z - TB_ESCZ
    re = length2(ex, ez)
    if re < 1.4 and y > 0.4 and y < 1.2:
        aa = math.atan2(ez, ex) * 15.0 / (2.0 * math.pi) + 0.3
        ff = aa - math.floor(aa)
        edge = 0.66 + 0.42 * (1.0 - ff) ** 1.4
        d2 = max(re - edge, -sd_spokes2(ex, ez, 0.2, 0.56, 4, 0.16, 0.5))
        d = extrude(d2 * 0.6, y - 0.82, 0.07)
        if d < best:
            best, mat = d, 9
    d = extrude(re - 0.12, y - 0.95, 0.45)
    if d < best:
        best, mat = d, 4
    # the pallet fork: a lever toward the centre, two arms with ruby pallets at the escape wheel
    pdx, pdz = TB_ESCX - TB_PPX, TB_ESCZ - TB_PPZ
    pl = length2(pdx, pdz)
    pdx, pdz = pdx / pl, pdz / pl
    qx, qz = -pdz, pdx
    a1x, a1z = TB_PPX + pdx * 0.52 + qx * 0.5, TB_PPZ + pdz * 0.52 + qz * 0.5
    a2x, a2z = TB_PPX + pdx * 0.52 - qx * 0.5, TB_PPZ + pdz * 0.52 - qz * 0.5
    lvx, lvz = TB_PPX - pdx * 1.0, TB_PPZ - pdz * 1.0
    d2 = min(sd_segment2(x, z, TB_PPX, TB_PPZ, lvx, lvz) - 0.1,
             min(sd_segment2(x, z, TB_PPX, TB_PPZ, a1x, a1z), sd_segment2(x, z, TB_PPX, TB_PPZ, a2x, a2z)) - 0.09)
    d = extrude(d2, y - 0.82, 0.05)
    if d < best:
        best, mat = d, 4
    for sgn in (-1.0, 1.0):
        jx, jz = TB_PPX + pdx * 0.72 + qx * 0.5 * sgn, TB_PPZ + pdz * 0.72 + qz * 0.5 * sgn
        d = sd_box3(x - jx, y - 0.82, z - jz, 0.1, 0.06, 0.1)
        if d < best:
            best, mat = d, 5
    # the balance wheel on top of the cage: rim, three arms, timing screws, hairspring, staff
    rl = r
    if rl < 2.9 and y > 2.65 and y < 3.5:
        rim = max(abs(rl - 2.08) - 0.12, -1.0)
        arms = max(-sd_spokes2(x, z, 0.0, 2.02, 3, 0.2, TB_TH + 0.6), rl - 2.06)
        d = extrude(min(min(rim, arms), rl - 0.3), y - TB_YB, 0.11) - 0.01
        if d < best:
            best, mat = d, 8
        u, v = rep_angle(x, z, 16, 0.2)
        d = sd_segment3(u, y, v, 2.16, TB_YB, 0.0, 2.4, TB_YB, 0.0) - 0.08
        if d < best:
            best, mat = d, 7
        aa = math.atan2(z, x)
        b = (1.55 - 0.32) / (5.0 * 2.0 * math.pi)
        kk = math.floor((rl - 0.32 - b * aa) / (2.0 * math.pi * b) + 0.5)
        kk = max(0.0, min(4.0, kk))
        rs = 0.32 + b * (aa + 2.0 * math.pi * kk)
        d2 = abs(rl - rs) - 0.045
        d2 = max(d2, max(rl - 1.6, 0.3 - rl))
        d = extrude(d2, y - (TB_YB - 0.3), 0.045)
        if d < best:
            best, mat = d, 7
    d = extrude(rl - 0.11, y - TB_YB, 0.55)                 # the balance staff
    if d < best:
        best, mat = d, 4
    # the fixed upper bridge over the balance, carrying the top pivot in a jewelled boss
    seg = sd_segment2(x, z, 4.3 * TB_BAX, 4.3 * TB_BAZ, 0.0, 0.0)
    d = extrude(seg - 0.42, y - 3.46, 0.12) - 0.03
    d = min(d, extrude(r - 0.78, y - 3.46, 0.14) - 0.03)
    if d < best:
        best, mat = d, 6
    d = extrude(length2(x - 4.2 * TB_BAX, z - 4.2 * TB_BAZ) - 0.42, y - 1.73, 1.73)   # its pillar
    if d < best:
        best, mat = d, 6
    d = cw_jewel(x, y, z, 0.0, 0.0, 3.57)                   # the top pivot jewel
    if d < best:
        best, mat = d, 5
    for k in range(TB_SCREWS.shape[0]):                     # blued screws
        sx, sz, rot = TB_SCREWS[k, 0], TB_SCREWS[k, 1], TB_SCREWS[k, 2]
        top = 0.0 if k < 8 else (TB_YU if k < 11 else 3.46)
        d = cw_screw(x, y, z, sx, sz, rot, top)
        if d < best:
            best, mat = d, 7
    return best, mat


@plate
def tourbillon():
    """a tourbillon: the escapement and balance in a rotating cage, under a fixed bridge"""
    f, h = 3, 150
    L = np.array([[-0.55, 0.72, -0.42, 0.62, 14.0], [0.6, 0.6, 0.5, 0.22, 0.0]])
    L[:, :3] /= np.linalg.norm(L[:, :3], axis=1, keepdims=True)
    buf = rendered("tourbillon", lambda: make_renderer(tourbillon_scene)(
        COLS * f, h * f, (0.0, 30.0, 7.6, 0.0, 0.0, 0.0), 21.5, L, tmax=90.0, ao_scale=0.6, ambient=0.34))
    o = downsample(buf, f)
    mats = {
        1: dict(ramp=[0, -1, -1, -1], lift=-0.3, gain=1.5, edge=0),
        2: dict(ramp=[0, 8, 7, 7], inner=0),
        3: dict(ramp=[8, 3, 11, 11, 15], gain=0.86, inner=0),
        4: dict(ramp=[8, 7, 15], gain=0.7, inner=0),
        5: dict(ramp=[1, 9, 9, 15], gain=0.8, bevel=(15, 1)),
        6: dict(ramp=[8, 7, 15, 15], gain=0.9, bevel=(15, 8)),
        7: dict(ramp=[4, 12, 14]),
        8: dict(ramp=[3, 11, 11, 15], inner=0),
        9: dict(ramp=[0, 8, 3, 3, 11], gain=0.9, inner=0),
    }
    return ansify(o, mats, depth_jump=0.02, crease=0.3, side="far"), "a tourbillon"


# ═════════════════════════════════════════════════════════════════════════════════════════
#  an orrery: the sun and six planets on arms, driven by a stack of wheels on a turned stand
# ═════════════════════════════════════════════════════════════════════════════════════════
OR_DRUM = 3.0                  # the brass drum the works stand on: a great wheel
OR_RING = (3.35, 4.25)         # the zodiac ring under it
OR_PY = 3.3                    # the planets ride at this height; the sun higher
OR_SUN = (0.0, 4.6, 0.0, 1.15)
# orbit radius, angle (deg), size, material; Mercury out to Saturn (sizes much exaggerated)
OR_PLANETS = np.array([[2.25, 205.0, 0.38, 7], [3.15, 52.0, 0.54, 8], [4.05, 322.0, 0.56, 9],
                       [4.95, 142.0, 0.46, 10], [6.05, 230.0, 1.0, 11], [7.15, 14.0, 0.78, 12]], np.float64)
# wheels on the drum: radius, bottom, top, module, crossings
OR_TIERS = np.array([[2.3, 0.5, 0.78, 0.26, 6], [1.15, 0.78, 1.05, 0.2, 0]], np.float64)
OR_ARM_Y = np.array([2.6, 2.42, 2.24, 2.06, 1.88, 1.7])
# the sun's flames point every way
_v = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1)] + \
     [(a, b, c) for a in (-1, 1) for b in (-0.4, 1) for c in (-1, 1)]
OR_FLAMES = np.array([np.array(v, np.float64) / np.linalg.norm(v) for v in _v])


@njit(fastmath=True)
def orrery_scene(x, y, z):
    r = length2(x, z)
    best, mat = 1e9, 0
    if y > 7.0 or y < -3.6 or r > 9.5:
        return max(max(y - 6.9, -3.5 - y), r - 9.4), 0
    # the stand: three curved legs and a finial under the drum
    if y < 0.1 and r < 5.8:
        for k in range(3):
            a = math.radians(30.0 + 120.0 * k)
            ca, sa = math.cos(a), math.sin(a)
            d = sd_segment3(x, y, z, 0.9 * ca, -0.2, 0.9 * sa, 3.2 * ca, -1.1, 3.2 * sa) - 0.2
            d = min(d, sd_segment3(x, y, z, 3.2 * ca, -1.1, 3.2 * sa, 4.6 * ca, -2.2, 4.6 * sa) - 0.17)
            d = min(d, sd_segment3(x, y, z, 4.6 * ca, -2.2, 4.6 * sa, 5.0 * ca, -3.05, 5.0 * sa) - 0.15)
            d = min(d, length3(x - 5.05 * ca, y + 3.12, z - 5.05 * sa) - 0.25)
            if d < best:
                best, mat = d, 15
        d = length3(x, (y + 0.9) * 0.6, z) - 0.42
        if d < best:
            best, mat = d, 15
    # the drum: a great wheel with big teeth, on the zodiac ring
    d = extrude(sd_gear2(x, z, OR_DRUM, 20, 0.3, 0.0), y - 0.25, 0.25) - 0.02
    if d < best:
        best, mat = d, 3
    d = extrude(abs(r - 0.5 * (OR_RING[0] + OR_RING[1])) - 0.5 * (OR_RING[1] - OR_RING[0]), y + 0.04, 0.05) - 0.01
    if d < best:
        best, mat = d, 2
    # on the drum: a crossed wheel, gilt, and a smaller brass one
    for t in range(OR_TIERS.shape[0]):
        R, y0, y1, m, cr = OR_TIERS[t, 0], OR_TIERS[t, 1], OR_TIERS[t, 2], OR_TIERS[t, 3], OR_TIERS[t, 4]
        n = int(2.0 * R / m + 0.5)
        if cr > 0:                                    # a plain rim, crossed out in spokes
            d2 = max(r - R, -sd_spokes2(x, z, 0.55, R - 0.38, int(cr), 0.3, 0.2))
        else:
            d2 = sd_gear2(x, z, R, n, m, 0.3 * t)
        d = extrude(d2, y - 0.5 * (y0 + y1), 0.5 * (y1 - y0) - 0.02) - 0.02
        if d < best:
            best, mat = d, (4 if t == 0 else 3)
    # the spindle up to the sun, with a collar for each arm; the sun, with flames all round
    top = OR_TIERS[0, 1]
    d = extrude(r - 0.18, y - 0.5 * (top + OR_SUN[1]), 0.5 * (OR_SUN[1] - top))
    for k in range(6):
        d = min(d, extrude(r - 0.3, y - OR_ARM_Y[k], 0.06) - 0.01)
    if d < best:
        best, mat = d, 5
    sx, sy, sz = x - OR_SUN[0], y - OR_SUN[1], z - OR_SUN[2]
    sr = length3(sx, sy, sz)
    d = sr - OR_SUN[3]
    if d < best:
        best, mat = d, 6
    if sr < OR_SUN[3] + 1.0:
        for k in range(OR_FLAMES.shape[0]):
            fx, fy, fz = OR_FLAMES[k, 0], OR_FLAMES[k, 1], OR_FLAMES[k, 2]
            d = sd_segment3(sx, sy, sz, fx, fy, fz, fx * 1.95, fy * 1.95, fz * 1.95) - 0.16
            if d < best:
                best, mat = d, 6
    # arms, posts and planets
    for k in range(OR_PLANETS.shape[0]):
        R, a, ps, pm = OR_PLANETS[k, 0], math.radians(OR_PLANETS[k, 1]), OR_PLANETS[k, 2], OR_PLANETS[k, 3]
        ya = OR_ARM_Y[k]
        px, pz = R * math.cos(a), R * math.sin(a)
        d = sd_segment3(x, y, z, 0.0, ya, 0.0, px, ya, pz) - 0.085
        d = min(d, sd_segment3(x, y, z, px, ya, pz, px, OR_PY, pz) - 0.07)
        if d < best:
            best, mat = d, 5
        d = length3(x - px, y - OR_PY, z - pz) - ps
        if d < best:
            best, mat = d, int(pm)
        if k == 2:                                   # the earth's moon, on a little arm
            mx, mz = px + 0.95 * math.cos(a + 1.2), pz + 0.95 * math.sin(a + 1.2)
            d = sd_segment3(x, y, z, px, OR_PY + 0.35, pz, mx, OR_PY + 0.35, mz) - 0.05
            d = min(d, sd_segment3(x, y, z, px, OR_PY, pz, px, OR_PY + 0.35, pz) - 0.05)
            if d < best:
                best, mat = d, 5
            d = length3(x - mx, y - (OR_PY + 0.35), z - mz) - 0.2
            if d < best:
                best, mat = d, 14
        if k == 5:                                   # saturn's ring, tilted
            lx, ly, lz = x - px, y - OR_PY, z - pz
            ca, sa = math.cos(0.45), math.sin(0.45)
            ry, rz = ca * ly - sa * lz, sa * ly + ca * lz
            rr = length2(lx, rz)
            d = extrude(abs(rr - 1.2) - 0.3, ry, 0.03)
            if d < best:
                best, mat = d, 13
        if k == 4:                                   # jupiter's moons, on wires
            for mk in range(2):
                ang = a + (0.95 if mk == 0 else -1.0)
                mx, mz = px + 1.55 * math.cos(ang), pz + 1.55 * math.sin(ang)
                d = sd_segment3(x, y, z, px, OR_PY - 0.25, pz, mx, OR_PY - 0.25, mz) - 0.04
                if d < best:
                    best, mat = d, 5
                d = length3(x - mx, y - (OR_PY - 0.25), z - mz) - 0.16
                if d < best:
                    best, mat = d, 14
    return best, mat


def orrery_paint(buf):
    """the zodiac's houses, jupiter's bands and the earth's land, painted on after rendering"""
    x, y, z = buf.pos[..., 0], buf.pos[..., 1], buf.pos[..., 2]
    th = np.arctan2(z, x)
    # the zodiac ring: twelve houses, alternately light and dark
    ring = buf.mat == 2
    buf.tone_add[ring & (np.floor(th / (math.pi / 6)) % 2 == 0)] += 0.16
    # jupiter's bands and the earth's land
    for k, (R, a, ps, pm) in enumerate(OR_PLANETS):
        a = math.radians(a)
        cx, cz = R * math.cos(a), R * math.sin(a)
        sel = buf.mat == int(pm)
        lat = (y - OR_PY) / ps
        if k == 4:
            buf.tone_add[sel & (np.abs(np.sin(lat * 4.6)) > 0.6)] += 0.3
        if k == 2:
            lon = np.arctan2(z - cz, x - cx)
            land = (np.sin(lon * 3.0 + 1.0) + np.sin(lat * 4.0) * 0.8) > 0.6
            buf.mat[sel & land] = 16


@plate
def orrery():
    """an orrery: the sun, six planets and their moons on arms, a stack of wheels, a stand"""
    f, h = 3, 112
    cam, fov = (0.0, 13.0, 24.0, 0.0, 0.9, 0.0), 31.0
    L = np.array([[-0.5, 0.78, 0.42, 0.75, 16.0], [0.6, 0.4, 0.7, 0.2, 0.0]])
    L[:, :3] /= np.linalg.norm(L[:, :3], axis=1, keepdims=True)
    buf = rendered("orrery", lambda: make_renderer(orrery_scene)(
        COLS * f, h * f, cam, fov, L, tmax=80.0, ao_scale=0.5, ambient=0.36))
    orrery_paint(buf)
    o = downsample(buf, f, cover=0.5)
    # the orbits, dotted through the air; the ruling of the zodiac
    marks, dots = [], []
    t = np.linspace(0, 2 * math.pi, 900)
    for R, a, ps, pm in OR_PLANETS:
        pts = project(cam, fov, COLS, h, np.column_stack([R * np.cos(t), np.full_like(t, OR_PY), R * np.sin(t)]))
        dots.append(pts)
    for k in range(36):
        tk = math.radians(k * 10.0)
        r0 = OR_RING[0] if k % 3 == 0 else OR_RING[1] - 0.3
        pts = np.array([[r0 * math.cos(tk), 0.01, r0 * math.sin(tk)], [OR_RING[1] * math.cos(tk), 0.01, OR_RING[1] * math.sin(tk)]])
        marks.append((project(cam, fov, COLS, h, pts), 8, None))
    mats = {
        2: dict(ramp=[8, 7, 15, 15], gain=0.95, edge=0),               # the zodiac ring, painted
        3: dict(ramp=[0, 8, 3, 11, 15], gain=0.9, inner=8),            # brass
        4: dict(ramp=[8, 3, 11, 11, 15], gain=0.9, inner=8),           # gilt
        5: dict(ramp=[0, 8, 7, 15], edge=8),                           # steel arms and posts
        6: dict(ramp=[3, 11, 11, 15], gain=1.15, edge=3, inner=3),     # the sun
        7: dict(ramp=[8, 7, 7]),                                       # mercury
        8: dict(ramp=[3, 11, 11, 15]),                                 # venus
        9: dict(ramp=[0, 4, 12, 14]),                                  # the earth's seas
        16: dict(ramp=[2, 2, 10, 10]),                                 # and its land
        10: dict(ramp=[1, 1, 9, 9]),                                   # mars
        11: dict(ramp=[8, 3, 11, 15]),                                 # jupiter
        12: dict(ramp=[3, 11, 11, 15]),                                # saturn
        13: dict(ramp=[8, 7, 15], edge=8),                             # its ring
        14: dict(ramp=[8, 7, 15]),                                     # moons
        15: dict(ramp=[0, 1, 1, 9], inner=0),                          # turned mahogany
    }
    out = ansify(o, mats, depth_jump=0.02, crease=0.3, marks=marks, marks_on=o.mat == 2)
    # the orbits: every other pixel of each ellipse, where nothing stands in front
    for pts in dots:
        seen = set()
        for x0, y0 in pts:
            i, j = int(math.floor(x0)), int(math.floor(y0))
            if (i, j) in seen or not (0 <= i < COLS and 0 <= j < h):
                continue
            seen.add((i, j))
            if (i + j) % 2 == 0 and out[j, i] < 0:
                out[j, i] = 7
    return out, "an orrery"


# ═════════════════════════════════════════════════════════════════════════════════════════
#  the nave: a gothic interior in perspective
# ═════════════════════════════════════════════════════════════════════════════════════════
NV_W = 5.5          # half width, pier centre to the middle of the nave
NV_BAY = 6.0
NV_N = 9            # bays
NV_T = 0.45         # half wall thickness
NV_END = NV_N * NV_BAY + 0.5
NV_AISLE = 6.5      # aisle width beyond the arcade
NV_VAULT = 21.0     # springing of the vault


@njit(inline="always", fastmath=True)
def arch_h(u, span, y0, k):
    """height of a pointed arch (two arcs of radius k*span) at offset u from its centre"""
    R = k * span
    au = abs(u)
    if au >= 0.5 * span:
        return y0
    q = au + R - 0.5 * span
    return y0 + math.sqrt(max(R * R - q * q, 0.0))


@njit(inline="always", fastmath=True)
def arch_open(u, y, span, y0, k, ybot):
    """2D distance-ish to a pointed opening: negative inside"""
    top = y - arch_h(u, span, y0, k)
    if abs(u) < 0.5 * span and y > y0:
        R = k * span
        q = abs(u) + R - 0.5 * span
        top = (length2(q, y - y0) - R)                         # true distance to the arc
    return max(max(abs(u) - 0.5 * span, top), ybot - y)


@njit(fastmath=True)
def nave_tracery(u, y, span, y0, k, bar):
    """window tracery: a mullion, two lancets and a roundel, as 2D distance to stone"""
    half = 0.5 * span
    d = abs(u) - bar                                          # mullion
    top = arch_h(0.0, span, y0, k)
    d = max(d, y - (y0 + 0.35 * (top - y0)))
    for s in (-1.0, 1.0):                                     # the two lancet heads
        cu = s * 0.25 * span
        R = k * half
        q = abs(u - cu) + R - 0.25 * span
        if y > y0 and abs(u - cu) < 0.25 * span + bar:
            d = min(d, abs(length2(q, y - y0) - R) - bar)
    rc = y0 + 0.62 * (top - y0)                               # the roundel over them
    rr = 0.21 * span
    d = min(d, abs(length2(u, y - rc) - rr) - bar)
    u2, v2 = rep_angle(u, y - rc, 4, 0.785)                   # quatrefoil cusps inside it
    d = min(d, abs(length2(u2 - 0.55 * rr, v2) - 0.42 * rr) - 0.7 * bar)
    return d


@njit(fastmath=True)
def nave_scene(x, y, z):
    ax = abs(x)
    best, mat = y, 1                                            # the floor
    if ax > NV_W + NV_AISLE + 1.5 or z > NV_END + 2.0 or y > 33.0:   # outside: a safe bound
        return min(best, max(ax - (NV_W + NV_AISLE + 1.2), max(z - (NV_END + 1.5), y - 32.5))), mat
    zb = z - NV_BAY * math.floor(z / NV_BAY)
    zl = zb - 0.5 * NV_BAY                                      # centred in the bay
    zp = z - NV_BAY * math.floor(z / NV_BAY + 0.5)              # centred on the nearest pier
    inside = z > 0.0 and z < NV_N * NV_BAY
    # ── the arcade wall, in the plane of the piers, with arcade, triforium and clerestory
    wall = max(abs(ax - NV_W) - NV_T, y - 32.0)
    dw = wall
    if wall < 2.0 and inside:
        arc = arch_open(zl, y, NV_BAY - 1.0, 7.3, 0.6, -1.0)          # wide enough that no wall shows beside the piers
        tz = zl - (NV_BAY / 3.0) * math.floor(zl / (NV_BAY / 3.0) + 0.5)
        tri = max(arch_open(tz, y, 1.3, 12.6, 0.6, 11.7), (NV_W - NV_T + 0.42) - ax)   # blind arcade
        cle = arch_open(zl, y, 3.5, 16.0, 0.62, 14.6)
        dw = max(wall, -min(min(arc, cle), tri))
        tr = nave_tracery(zl, y, 3.5, 16.0, 0.62, 0.11)
        dw = min(dw, max(max(tr, cle - 0.02), abs(ax - NV_W) - 0.12))
    if dw < best:
        best, mat = dw, 2
    # ── piers: core, four shafts, base, capital, abacus; the nave-side shaft runs up to the vault
    px, pz = ax - NV_W, zp
    rp = length2(px, pz)
    if rp > 2.4 or z < -0.5 or z > NV_N * NV_BAY + 0.5:
        best = min(best, rp - 1.85)
    else:
        core = rp - 0.72
        sh = min(min(length2(px - 0.78, pz), length2(px + 0.78, pz)), min(length2(px, pz - 0.78), length2(px, pz + 0.78))) - 0.3
        d = max(smin(core, sh, 0.06), y - 7.0)
        d = min(d, max(length2(px + 0.78, pz) - 0.26, y - NV_VAULT))           # vaulting shaft
        base = min(max(rp - 1.08, y - 0.55), sd_box3(px, y - 0.15, pz, 1.18, 0.15, 1.18))
        t = clamp((y - 6.35) / 0.75, 0.0, 1.0)
        cap = max(rp - (0.78 + 0.42 * t * t), abs(y - 6.72) - 0.38) * 0.8
        d = min(min(d, base), min(cap, sd_box3(px, y - 7.3, pz, 1.25, 0.12, 1.25)))
        if d < best:
            best, mat = d, 3
    # ── aisles: a low ceiling, and the outer wall with its windows
    ceil = max(max(NV_W + NV_T - ax, 10.9 - y), y - 12.4)          # lean-to aisle roof
    if ceil < best:
        best, mat = ceil, 5
    ow = max(abs(ax - (NV_W + NV_AISLE)) - 0.5, y - 12.4)
    if inside and ow < 2.0:
        win = arch_open(zl, y, 2.6, 5.0, 0.62, 2.6)
        ow = max(ow, -win)
        ow = min(ow, max(max(nave_tracery(zl, y, 2.6, 5.0, 0.62, 0.09), win - 0.02), abs(ax - (NV_W + NV_AISLE)) - 0.1))
    if ow < best:
        best, mat = ow, 5
    # ── the vault: two pointed tunnels, the higher wins; ribs hang below the groins
    if ax < NV_W + 1.0 and z < NV_END:
        if y < NV_VAULT - 2.0:                                   # ribs reach down to ~19.9
            best = min(best, (NV_VAULT - 1.5) - y)
        else:
            span_a = 2.0 * (NV_W - NV_T)
            ha = arch_h(x, span_a, NV_VAULT, 0.62)
            hb = arch_h(zl, NV_BAY, NV_VAULT, 1.3)
            rib = 0.38 * math.exp(-((ha - hb) / 0.55) ** 2) + 0.42 * math.exp(-(zp / 0.28) ** 2) + 0.3 * math.exp(-(x / 0.3) ** 2)
            h = max(ha, hb) - rib
            e = 0.05
            hx1 = max(arch_h(x + e, span_a, NV_VAULT, 0.62), hb)
            hx0 = max(arch_h(x - e, span_a, NV_VAULT, 0.62), hb)
            hz1 = max(ha, arch_h(zl + e, NV_BAY, NV_VAULT, 1.3))
            hz0 = max(ha, arch_h(zl - e, NV_BAY, NV_VAULT, 1.3))
            gx, gz = (hx1 - hx0) / (2 * e), (hz1 - hz0) / (2 * e)
            dv = max((h - y) / math.sqrt(1.0 + gx * gx + gz * gz), y - 32.0)
            if dv < best:
                best, mat = dv, 4
    # ── the east end: a wall with a great window
    ew = abs(z - NV_END) - 0.6
    if ew < best + 1.0:
        gw = arch_open(x, y, 7.2, 9.0, 0.62, 2.2)
        rw = length2(x, y - 21.8) - 2.7                                  # a rose window above it
        de = max(ew, -min(gw, rw))
        tr = nave_tracery(x, y, 7.2, 9.0, 0.62, 0.16)
        rr = length2(x, y - 21.8)
        u, v = rep_angle(x, y - 21.8, 12, 0.0)
        rose = min(abs(rr - 0.95) - 0.13, abs(rr - 2.62) - 0.12)
        rose = min(rose, max(abs(v) - 0.09, max(0.95 - u, u - 2.62)))
        rose = min(rose, abs(length2(u - 1.95, v) - 0.42) - 0.08)
        tr = min(tr, max(rose, rw - 0.02))
        de = min(de, max(max(tr, min(gw, rw) - 0.02), abs(z - NV_END) - 0.2))
        if de < best:
            best, mat = de, 2
    return best, mat


@njit(fastmath=True)
def nave_window(px, py, pz, lx, ly, lz):
    """light reaching p from the direction l came in by a clerestory window on the +x side?
    Where it crossed the window (z, y), or z = -1 if it did not. (The glass is taken to fill
    the whole opening: in the sun the tracery's thin shadows would be lost anyway.)"""
    if lx <= 0.0 or px >= NV_W - NV_T:
        return -1.0, 0.0
    t = (NV_W - px) / lx
    zc, yc = pz + lz * t, py + ly * t
    if zc < 0.0 or zc > NV_N * NV_BAY:
        return -1.0, 0.0
    zl = zc - NV_BAY * math.floor(zc / NV_BAY) - 0.5 * NV_BAY
    if arch_open(zl, yc, 3.5, 16.0, 0.62, 14.6) > 0.0:
        return -1.0, 0.0
    return zc, yc


@njit(parallel=True, fastmath=True)
def nave_beams(W, H, cam, fov, L, depth, step):
    """how far each eye ray runs through sunbeams in the air of the nave"""
    out = np.zeros((H, W))
    for j in prange(H):
        for i in range(W):
            cx, cy, cz, dx, dy, dz = camera_ray(cam, fov, W, H, i, j)
            tend = min(depth[j, i], 90.0)
            acc = 0.0
            t = 0.5 + step * ((i * 7 + j * 13) % 8) / 8.0
            while t < tend:
                qx, qy, qz = cx + dx * t, cy + dy * t, cz + dz * t
                if abs(qx) < NV_W - NV_T and qy < NV_VAULT and qz > 0.0 and qz < 4.0 * NV_BAY:     # the nearer bays only
                    zc, yc = nave_window(qx, qy, qz, L[0], L[1], L[2])
                    if zc >= 0.0:
                        acc += step * math.exp(-t / 30.0)
                t += step
            out[j, i] = acc
    return out


def cell_hash(a, b):
    """a well-mixed hash of two integer arrays"""
    h = (a.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ (b.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F))
    h ^= h >> np.uint64(31)
    h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(29)
    return (h % np.uint64(1000003)).astype(np.int64)


def nave_light(buf, cam, fov, L):
    """after rendering: haze in the distance, the chequered floor, and where the sun comes through
    the clerestory the stone takes the colour of the glass (materials 30-34). Returns the light
    in the air, for the sunbeams."""
    H, W_ = buf.mat.shape
    beams = nave_beams(W_, H, np.array(cam), math.radians(fov), L[0, :3].copy(), buf.depth, 0.3)
    fog = 1.0 - np.exp(-np.minimum(buf.depth, 200.0) / 110.0)          # far stone fades into the light
    buf.light = buf.light * (1.0 - fog) + 0.92 * fog
    x, y, z = buf.pos[..., 0], buf.pos[..., 1], buf.pos[..., 2]
    fl = buf.mat == 1
    chk = ((np.floor(x / 1.1) + np.floor(z / 1.1)) % 2 == 0)
    buf.tone_add[fl & chk] += 0.3                                        # chequered floor
    # where the sun lands through the clerestory, the stone takes the colour of the glass
    zc, yc = np.vectorize(lambda a, b, c: nave_window(a, b, c, *L[0, :3]))(x, y, z)
    facing = (buf.n * L[0, :3]).sum(-1)
    lit = (buf.mat > 0) & (zc >= 0) & (facing > 0.2)
    fam = cell_hash(np.floor(zc / 0.55), np.floor(yc / 0.55)) % 100
    tint = np.select([fam < 45, fam < 65, fam < 82, fam < 92], [0, 1, 2, 3], 4)
    buf.mat[lit] = 30 + tint[lit]
    buf.light[lit] = 0.55 + 0.45 * facing[lit]
    return beams


@plate
def nave():
    """a gothic nave in perspective: piers, arcades, clerestory, rib vault, glass at the east end,
    and sunlight falling through the clerestory in coloured patches"""
    f, h = 2, 180
    cam, fov = (0.0, 1.75, -1.0, 0.0, 9.5, 40.0), 72.0
    L = np.array([[0.45, 0.8, -0.3, 1.1, 120.0], [0.0, 0.3, -1.0, 0.3, 0.0], [0.0, -1.0, 0.0, 0.16, 0.0]])
    L[:, :3] /= np.linalg.norm(L[:, :3], axis=1, keepdims=True)
    buf = rendered("nave", lambda: make_renderer(nave_scene)(
        COLS * f, h * f, cam, fov, L, tmax=130.0, ao_scale=1.4, steps=320, relax=0.8, ambient=0.45))
    beams = nave_light(buf, cam, fov, L)
    o = downsample(buf, f)
    # the windows (where rays escape) become stained glass: cells of colour, mostly blue
    ids = [GLASS[k][0] for k in ("blue", "ruby", "gold", "green", "violet")]

    def family(hsh, sel):
        p = hsh[sel] % 100
        return np.select([p < 58, p < 74, p < 86, p < 94], ids[:4], ids[4])
    glaze(o, o.mat == 0, 3.2, 7, family)
    stone = [0, 8, 7, 15]
    mats = {1: dict(ramp=stone, gamma=0.9), 2: dict(ramp=stone), 3: dict(ramp=stone), 4: dict(ramp=stone), 5: dict(ramp=[0, 8, 7])}
    for mid, ramp in GLASS.values():
        mats[mid] = dict(ramp=ramp, edge=None)
    for k, col in enumerate((12, 9, 11, 10, 13)):                       # sunlit stone in blue, ruby, gold, green, violet
        mats[30 + k] = dict(ramp=[8, col, col, col], edge=None)
    out = ansify(o, mats, depth_jump=0.06, crease=0.3, use_oid=False)
    bm = beams.reshape(h, f, COLS, f).mean((1, 3))
    bm[(o.mat >= 30) & (o.mat < 35)] = 0                                 # the pools of colour stay their colour
    return lighten(out, 1.0 - np.exp(-bm * 0.3)), "the nave"


# ═════════════════════════════════════════════════════════════════════════════════════════
#  a bouquet: roses, a lily, forget-me-nots, tied with a ribbon (2D botanical)
# ═════════════════════════════════════════════════════════════════════════════════════════
STEM, LEAF, ROSE, LILY, ANTHER, SEPAL, FMN, CENTRE, RIBBON, THORN, BUD = range(1, 12)


def rose(sh, cx, cy, R, rot=0.0, seed=0, squash=1.0):
    rng = np.random.default_rng(seed)
    j = lambda s: s * rng.standard_normal()
    rings = [  # n, base offset, length, width, cup, curl, tone, ao
        (6, 0.10, 0.98, 0.64, 0.30, 0.65, -0.04, 0.45),
        (6, 0.08, 0.76, 0.52, 0.50, 0.38, 0.00, 0.50),
        (5, 0.06, 0.56, 0.42, 0.70, 0.20, 0.05, 0.55),
    ]
    for ri, (n, off, ln, wd, cup, curl, tone, ao) in enumerate(rings):
        for k in range(n):
            th = rot + ri * 31.0 + k * 360.0 / n + j(7)
            t = math.radians(th)
            bx, by = cx + math.cos(t) * R * off, cy + math.sin(t) * R * off * squash
            sh.blade((bx, by), th, R * (ln + j(0.05)), R * wd * (1 + j(0.06)), ROSE, a=0.95, b=0.3,
                     bend=j(0.08), cup=cup, curl=curl, wave=0.05, waves=4, notch=0.07, ao=ao, tone=tone,
                     tip_dark=-0.08, base_dark=0.12, dome=0.12)
    # the heart: petals wrapped in a spiral, smaller and darker toward the middle
    for k in range(7):
        th = rot + k * 137.5
        f = 1.0 - k / 8.0
        t = math.radians(th)
        bx, by = cx + math.cos(t) * R * 0.05, cy + math.sin(t) * R * 0.05
        sh.blade((bx, by), th, R * 0.36 * f + 4, R * 0.34 * f + 3, ROSE, a=1.1, b=0.35, cup=0.95, curl=0.1,
                 ao=0.6, tone=0.08 + 0.03 * k, dome=0.05, base_dark=0.15)
    sh.blob((cx, cy), R * 0.07, R * 0.06, rot, ROSE, dome=0.4, tone=0.35)
    # the spiral of the closed centre
    pts = [(cx + math.cos(a) * (R * 0.03 + a * R * 0.016), cy + math.sin(a) * (R * 0.03 + a * R * 0.016)) for a in np.linspace(0, 3.5 * math.pi, 40)]
    sh.mark(pts, 1, False)


def rose_leaf(sh, base, angle, size, seed=0, leaflets=5):
    rng = np.random.default_rng(seed)
    th = math.radians(angle)
    ax, ay = math.cos(th), math.sin(th)
    L = size * 2.4
    tip = (base[0] + ax * L, base[1] + ay * L)
    sh.stem([base, ((base[0] + tip[0]) / 2 + ay * size * 0.15, (base[1] + tip[1]) / 2 - ax * size * 0.15), tip], 1.6, STEM, taper=0.7)
    pairs = (leaflets - 1) // 2
    for k in range(pairs):
        f = 0.3 + 0.5 * k / max(pairs, 1)
        px, py = base[0] + ax * L * f, base[1] + ay * L * f
        for sgn in (-1, 1):
            a = angle + sgn * (52 + 8 * rng.standard_normal())
            bl = sh.blade((px, py), a, size * (1.0 - 0.12 * k), size * 0.4, LEAF, a=0.6, b=0.9, cup=0.05, fold=0.6,
                          serrate=0.08, teeth=9, bend=0.1 * sgn, ao=0.2, tone=0.04 * sgn, dome=0.06)
            sh.veins(bl, 2)
    bl = sh.blade(tip, angle + 6 * rng.standard_normal(), size * 1.15, size * 0.44, LEAF, a=0.6, b=0.9, fold=0.6,
                  serrate=0.08, teeth=10, ao=0.2, dome=0.06)
    sh.veins(bl, 2)


def lily(sh, base, angle, R, seed=0):
    rng = np.random.default_rng(seed)
    spreads = [(-62, 0.86, 0.06), (58, 0.9, 0.04), (-30, 0.98, 0.02), (28, 1.0, 0.0), (-6, 1.04, -0.02), (10, 1.02, -0.03)]
    # three back tepals first, darker, then the three in front
    for k, (sp, ln, tone) in enumerate(spreads):
        sgn = 1 if sp > 0 else -1
        bl = sh.blade(base, angle + sp * 1.1, R * ln, R * 0.29, LILY, a=0.55, b=0.8, bend=0.32 * sgn, cup=0.4, curl=0.9,
                      ribbed=1.0, ao=0.4, tone=tone + (0.08 if k < 2 else 0.0), dome=0.12, base_dark=0.1, wave=0.05, waves=3)
        if bl is not None and k >= 2:
            # speckles near the throat
            ax, ay = bl["axis"]; px, py = bl["perp"]
            for s in range(5):
                tt = 0.2 + 0.3 * rng.random()
                vv = (rng.random() - 0.5) * 1.0
                wloc = R * 0.29 * (tt ** 0.55) * ((1 - tt) ** 0.8) / ((0.55 / 1.35) ** 0.55 * (0.8 / 1.35) ** 0.8)
                qx = base[0] + ax * R * ln * tt + px * (0.32 * sgn * R * ln * tt * tt + vv * wloc)
                qy = base[1] + ay * R * ln * tt + py * (0.32 * sgn * R * ln * tt * tt + vv * wloc)
                sh.mark([(qx, qy)], 9)
    # stamens and the style
    for k, sp in enumerate((-18, -10, -3, 4, 11, 19)):
        th = math.radians(angle + sp)
        L = R * (1.05 + 0.08 * rng.standard_normal())
        mid = (base[0] + math.cos(th) * L * 0.5 - math.sin(th) * L * 0.06, base[1] + math.sin(th) * L * 0.5 + math.cos(th) * L * 0.06)
        end = (base[0] + math.cos(th) * L, base[1] + math.sin(th) * L)
        sh.mark([base, mid, end], 10)
        sh.blob(end, 9.0, 4.5, angle + sp + 90, ANTHER, dome=0.6, tone=0.2)
    th = math.radians(angle + 2)
    end = (base[0] + math.cos(th) * R * 1.15, base[1] + math.sin(th) * R * 1.15)
    sh.mark([base, (base[0] + math.cos(th) * R * 0.6, base[1] + math.sin(th) * R * 0.6 + 3), end], 10)
    sh.blob(end, 6.0, 6.0, 0, SEPAL, dome=0.6, tone=0.1, lumps=0.25, nl=3)
    sh.blob(base, R * 0.08, R * 0.12, angle, SEPAL, dome=0.8, tone=0.05)


def bud(sh, tip, angle, size, seed=0):
    th = math.radians(angle)
    base = (tip[0] - math.cos(th) * size * 1.6, tip[1] - math.sin(th) * size * 1.6)
    sh.blade(base, angle, size * 1.7, size * 0.62, BUD, a=0.9, b=0.55, cup=0.0, dome=0.5, ao=0.3, curl=0.0, tone=0.05)
    sh.blade((base[0] + math.cos(th) * size * 0.3, base[1] + math.sin(th) * size * 0.3), angle - 8, size * 1.35, size * 0.36, BUD,
             a=0.8, b=0.5, dome=0.3, tone=0.12, ao=0.3)
    for sp, ln in ((-38, 1.5), (40, 1.4), (-8, 1.0), (14, 1.25)):
        sgn = 1 if sp > 0 else -1
        sh.blade(base, angle + sp, size * ln, size * 0.2, SEPAL, a=0.25, b=1.3, bend=-0.35 * sgn, cup=0.2, ao=0.2, tone=0.05)
    sh.blob(base, size * 0.32, size * 0.28, angle, SEPAL, dome=0.9, tone=0.05)
    return base


def forget_me_nots(sh, cx, cy, n, spread, seed=0):
    rng = np.random.default_rng(seed)
    for k in range(n):
        x = cx + spread * rng.standard_normal() * 0.7
        y = cy + spread * rng.standard_normal() * 0.5
        r = 12.5 + 2.5 * rng.random()
        rot = 72 * rng.random()
        for p in range(5):
            t = math.radians(rot + p * 72)
            sh.blob((x + math.cos(t) * r * 0.62, y + math.sin(t) * r * 0.62), r * 0.5, r * 0.44, rot + p * 72, FMN, dome=0.45, tone=-0.04)
        sh.blob((x, y), r * 0.3, r * 0.3, 0, CENTRE, dome=0.4, tone=0.05)
        sh.mark([(x, y)], 11)


def bouquet_sheet(engraving=False):
    import flora
    H = 600
    sh = flora.Sheet(W, H, seed=3, engraving=engraving)
    # a full hand-tied posy: five roses, a lily, buds and forget-me-nots packed into a round
    # dome, the stems gathered into a tight throat (bound by the ribbon), cut ends fanning below
    # stems first, so heads and leaves lie over them
    sh.stem([(286, 324), (300, 396), (310, 446), (298, 544)], 5.4, STEM, taper=0.72, thorns=5, thorn_mat=THORN, seed=1)
    sh.stem([(428, 356), (382, 416), (330, 446), (344, 540)], 4.6, STEM, taper=0.74, thorns=4, thorn_mat=THORN, seed=2)
    sh.stem([(388, 214), (356, 348), (320, 446), (320, 548)], 4.6, STEM, taper=0.78)
    sh.stem([(176, 206), (238, 330), (304, 446), (284, 536)], 4.0, STEM, taper=0.8, thorns=4, thorn_mat=THORN, seed=3)
    sh.stem([(492, 214), (436, 344), (334, 446), (356, 532)], 4.0, STEM, taper=0.8, thorns=3, thorn_mat=THORN, seed=14)
    sh.stem([(470, 300), (420, 372), (338, 446), (362, 526)], 3.8, STEM, taper=0.8, thorns=2, thorn_mat=THORN, seed=22)
    sh.stem([(330, 410), (322, 446), (314, 530)], 3.6, STEM)
    sh.stem([(226, 366), (292, 446), (300, 528)], 3.2, STEM)
    sh.stem([(410, 388), (346, 446), (340, 528)], 3.2, STEM)
    # leaves: a fuller collar of foliage round the lower edge of the dome
    rose_leaf(sh, (232, 356), 150, 58, seed=4)
    rose_leaf(sh, (408, 386), 28, 56, seed=5)
    rose_leaf(sh, (176, 288), 198, 52, seed=6)
    rose_leaf(sh, (470, 326), -18, 48, seed=7)
    rose_leaf(sh, (300, 408), 112, 42, seed=15)
    rose_leaf(sh, (356, 356), 60, 40, seed=16)
    rose_leaf(sh, (138, 224), 206, 44, seed=23)
    rose_leaf(sh, (528, 274), -42, 42, seed=24)
    sh.blade((400, 262), -108, 150, 17, LEAF, a=0.4, b=1.0, bend=0.16, fold=0.4, ribbed=0.6, ao=0.2, dome=0.06)     # lily leaves
    sh.blade((368, 296), -156, 130, 16, LEAF, a=0.4, b=1.0, bend=0.22, fold=0.4, ribbed=0.6, ao=0.2, dome=0.06)
    # the flowers, packed back to front into a round dome
    lily(sh, (378, 176), -50, 114, seed=8)
    bud(sh, (158, 140), -112, 26, seed=9)
    bud(sh, (528, 156), -58, 24, seed=17)
    rose(sh, 176, 212, 54, rot=40, seed=20)            # upper-left, peeking out
    rose(sh, 502, 258, 46, rot=70, seed=21)            # upper-right, peeking out
    forget_me_nots(sh, 220, 352, 7, 27, seed=10)
    forget_me_nots(sh, 416, 378, 6, 25, seed=11)
    rose(sh, 436, 314, 66, rot=20, seed=12)            # right, front
    rose(sh, 334, 368, 54, rot=-24, seed=19)           # lower centre, front
    rose(sh, 288, 266, 96, rot=-8, seed=13)            # the focal rose, front
    forget_me_nots(sh, 322, 400, 5, 22, seed=18)       # a tuft at the base
    # the ribbon: a satin band wound round the gathered stems, a knot, and two short tails
    rb = dict(cup=0.4, dome=0.14, ao=0.25, wave=0.03)
    sh.blade((320, 458), 100, 82, 14, RIBBON, a=0.3, b=0.55, bend=0.18, notch=0.5, **rb)      # tails, behind the wrap
    sh.blade((322, 458), 80, 76, 13, RIBBON, a=0.3, b=0.55, bend=-0.2, notch=0.5, tone=0.05, **rb)
    sh.blade((282, 454), 2, 76, 30, RIBBON, a=0.5, b=0.5, bend=0.04, **rb)                     # the wrap, round the stems
    sh.blade((300, 466), 3, 48, 16, RIBBON, a=0.5, b=0.5, bend=0.06, tone=0.08, **rb)          # a fold of the band
    sh.blob((318, 456), 13, 14, 0, RIBBON, dome=0.6, tone=-0.03)                               # the knot
    sh.cast_shadows(reach=12, strength=0.5)
    return sh


@plate
def bouquet():
    """roses, a lily, buds and forget-me-nots, tied with a ribbon"""
    sh = bouquet_sheet()
    f = W // COLS
    o = downsample(sh.done(), f)
    green = dict(edge=0, inner=2)
    mats = {
        STEM: dict(ramp=[2, 10], edge=2),
        LEAF: dict(ramp=[2, 2, 10, 14], **green),
        SEPAL: dict(ramp=[2, 10], **green),
        THORN: dict(ramp=[8, 1], edge=None),
        ROSE: dict(ramp=[1, 1, 9, 9, 15], gamma=1.2, edge=0, inner=1),
        BUD: dict(ramp=[1, 9, 9], edge=0, inner=1),
        LILY: dict(ramp=[7, 15, 15], edge=8, inner=7),
        ANTHER: dict(ramp=[1, 3], edge=None),
        FMN: dict(ramp=[4, 12, 14], edge=4, inner=4),
        CENTRE: dict(ramp=[11], edge=None),
        RIBBON: dict(ramp=[4, 4, 12, 14], edge=0, inner=4),
    }
    return ansify(o, mats, use_oid=True, crease=-2.0, depth_jump=1e9, marks=sh.marks, scale=1.0 / f), "a bouquet"


# ═════════════════════════════════════════════════════════════════════════════════════════
#  a vase of spring flowers: irises, tulips and daffodils in a patinated bronze vase (2D)
# ═════════════════════════════════════════════════════════════════════════════════════════
(V_STEM, V_LEAF, V_IRIS, V_FALL, V_BEARD, V_TULIP, V_TULIP2, V_DAFF, V_TRUMPET, V_VASE, V_BAND,
 V_MOUTH, V_SHADOW, V_SEPAL) = range(1, 15)


def iris(sh, c, R, tilt=0.0, seed=0):
    """an iris face on: three falls hanging down, three standards up, a beard on each fall"""
    rng = np.random.default_rng(seed)
    cx, cy = c
    for k, ang in enumerate((-90 - 38, -90 + 38, -90)):           # the standards, behind
        sh.blade((cx, cy), ang + tilt, R * (0.86 if k < 2 else 0.95), R * 0.32, V_IRIS, a=0.55, b=0.6,
                 bend=(0.12 if k == 0 else (-0.12 if k == 1 else 0.0)), cup=0.5, curl=0.3, wave=0.06, waves=3,
                 ao=0.35, tone=0.04, dome=0.12)
    falls = []
    for k, ang in enumerate((90 + 62, 90 - 62, 90)):                # the falls, in front
        bl = sh.blade((cx, cy), ang + tilt, R * (1.0 if k < 2 else 1.08), R * 0.42, V_FALL, a=0.5, b=0.55,
                      bend=(-0.2 if k == 0 else (0.2 if k == 1 else 0.05 * rng.standard_normal())), cup=-0.2, curl=-0.4,
                      wave=0.05, waves=3, ao=0.3, tone=0.0, dome=0.16)
        falls.append(bl)
    for bl in falls:
        if bl is None:
            continue
        ax, ay = bl["axis"]
        sh.blade((cx + ax * 4, cy + ay * 4), math.degrees(math.atan2(ay, ax)), R * 0.42, R * 0.07, V_BEARD, a=0.4, b=0.8, dome=0.4, ao=0.0)
        sh.veins(bl, 4, n=0)
    sh.blob((cx, cy), R * 0.12, R * 0.12, 0, V_IRIS, dome=0.6, tone=0.1)


def tulip(sh, base, height, width, mat, angle=-90.0, flame=None, seed=0):
    """a tulip from the side: two petals behind, two in front, cupped"""
    rng = np.random.default_rng(seed)
    bx, by = base
    for k, (sp, ln, wd, tone) in enumerate(((-21, 1.0, 0.36, 0.16), (21, 1.0, 0.36, 0.16), (0, 0.97, 0.52, 0.0))):
        bl = sh.blade((bx, by), angle + sp + 2 * rng.standard_normal(), height * ln, width * wd, mat, a=1.1, b=1.25,
                      bend=-0.06 * np.sign(sp), cup=0.5, dome=0.16, ao=0.3, tone=tone, wave=0.02, waves=2)
        if flame is not None and k == 2 and bl is not None:
            ax, ay = bl["axis"]; px, py = bl["perp"]
            for f_ in (-0.45, 0.0, 0.45):                            # flames of colour up each petal
                sh.mark([(bx + ax * height * t + px * width * wd * f_ * math.sin(math.pi * t) * 0.8,
                          by + ay * height * t + py * width * wd * f_ * math.sin(math.pi * t) * 0.8) for t in np.linspace(0.25, 0.92, 8)], flame)
    sh.blob((bx, by), width * 0.22, width * 0.16, angle, V_SEPAL, dome=0.6)


def daffodil(sh, c, R, facing=0.0, seed=0):
    """a daffodil nearly face on: six tepals in a star and the trumpet"""
    cx, cy = c
    for k in range(6):
        ang = facing + k * 60 + (30 if k % 2 else 0) * 0
        sh.blade((cx, cy), ang, R, R * 0.4, V_DAFF, a=0.5, b=0.5, cup=0.2, dome=0.1, ao=0.25, tone=(0.06 if k % 2 else 0.0))
    sh.blob((cx, cy), R * 0.42, R * 0.42, 0, V_TRUMPET, dome=0.8, tone=0.0, lumps=0.08, nl=9)
    sh.blob((cx, cy), R * 0.22, R * 0.22, 0, V_TRUMPET, dome=-0.3, tone=0.35)
    sh.mark([(cx, cy)], 3)


def draw_vase(sh, cx, prof, mouth_ry, bands, motif=None):
    """a vase turned on a wheel: prof = [(y, half width)], top first. The mouth is an ellipse;
    stems painted before the body go down into it."""
    ys = np.array([q[0] for q in prof], np.float64)
    ws = np.array([q[1] for q in prof], np.float64)
    y0, y1, wmax = ys[0], ys[-1], ws.max()
    box = sh._box([(cx - wmax - 2, y0 - mouth_ry - 2), (cx + wmax + 2, y1 + 2)])
    X, Y = sh.X[box] - cx, sh.Y[box]
    w = np.interp(Y, ys, ws)
    u = X / w
    rim = y0 + mouth_ry * np.sqrt(np.clip(1 - (X / ws[0]) ** 2, 0, 1))     # the front lip of the mouth
    body = (np.abs(u) <= 1) & (Y >= rim) & (Y <= y1)
    h = w * np.sqrt(np.clip(1 - u * u, 0, 1))
    tone = np.zeros_like(X)
    tone[(Y - rim) < 3.5] = -0.25                                       # the lip catches the light
    # for an engraving: lines round the body, bowed as its rings are seen from a little above,
    # and crosshatching down it
    uc = np.clip(u, -1, 1)
    h1 = Y - (mouth_ry / ws[0]) * w * np.sqrt(1 - uc * uc)
    h2 = np.arcsin(uc) * wmax
    sh._paint(box, body, h, V_VASE, tone, shade=1.0 - 0.25 * np.clip((Y - y0) / (y1 - y0), 0, 1) ** 3, h1=h1, h2=h2)
    for ya, yb in bands:                                                # bands of deeper glaze
        sel = body & (Y >= ya) & (Y <= yb)
        sh._paint(box, sel, h, V_BAND, np.zeros_like(X), ambient=0.42, h1=h1, h2=h2)
    if motif is not None:
        motif(sh, cx, X, Y, w, body, box)


VASE_PROFILE = [(404, 56), (412, 51), (424, 43), (438, 41), (452, 47), (472, 74), (496, 100), (522, 110), (546, 104),
                (565, 88), (578, 70), (585, 62), (589, 66), (596, 66)]


def vase_sheet(engraving=False):
    import flora
    H = 640
    sh = flora.Sheet(W, H, seed=21, engraving=engraving)
    cx, mouth, mry = 320.0, 404.0, 12.0
    prof = VASE_PROFILE
    # the shadow on the table, and the dark inside of the mouth
    sh.blob((cx + 14, 597), 128, 9, 0, V_SHADOW, dome=0.0, h1dir=90)
    sh.blob((cx, mouth), 56, mry, 0, V_MOUTH, dome=0.0, tone=0.0)
    # leaves and stems, going down into the vase
    sh.blade((292, 418), -118, 240, 15, V_LEAF, a=0.25, b=1.15, bend=-0.1, fold=0.5, ribbed=0.5, ao=0.25, dome=0.05)
    sh.blade((350, 418), -58, 250, 15, V_LEAF, a=0.25, b=1.15, bend=0.12, fold=0.5, ribbed=0.5, ao=0.25, dome=0.05)
    sh.blade((312, 418), -84, 215, 12, V_LEAF, a=0.25, b=1.2, bend=-0.05, fold=0.5, ribbed=0.5, ao=0.25, dome=0.05)
    stems = [((302, 420), (250, 300), (200, 196)), ((342, 420), (420, 320), (468, 222)), ((320, 420), (322, 260), (330, 150)),
             ((308, 420), (280, 340), (258, 292)), ((334, 420), (370, 350), (392, 298)), ((298, 422), (190, 360), (118, 318)),
             ((346, 422), (450, 380), (534, 340))]
    for k, pts in enumerate(stems):
        sh.stem([pts[0], pts[1], pts[2]], 4.2 if k < 3 else 3.6, V_STEM, taper=0.8)
    sh.blade((300, 410), -150, 160, 30, V_LEAF, a=0.5, b=0.9, bend=0.25, cup=0.3, fold=0.3, ao=0.25, dome=0.08)   # tulip leaves
    sh.blade((342, 410), -32, 170, 30, V_LEAF, a=0.5, b=0.9, bend=-0.25, cup=0.3, fold=0.3, ao=0.25, dome=0.08)
    # the flowers, back to front
    tulip(sh, (330, 154), 74, 66, V_TULIP, angle=-88, seed=1)
    daffodil(sh, (118, 312), 40, facing=8, seed=2)
    daffodil(sh, (536, 334), 36, facing=-12, seed=3)
    tulip(sh, (258, 296), 66, 60, V_TULIP2, angle=-104, flame=1, seed=4)
    tulip(sh, (392, 302), 64, 60, V_TULIP, angle=-72, seed=5)
    iris(sh, (198, 190), 74, tilt=-8, seed=6)
    iris(sh, (468, 214), 64, tilt=10, seed=7)

    def motif(sh, cx, X, Y, w, body, box):
        # a wave scroll round the belly, cut through the glaze
        for row, amp, ph in ((508.0, 7.0, 0.0), (532.0, 7.0, math.pi)):
            pts = []
            for xx in np.linspace(-1, 1, 120):
                wy = np.interp(row, [q[0] for q in prof], [q[1] for q in prof])
                pts.append((cx + xx * wy * 0.98, row + amp * math.sin(xx * 9.0 + ph) * math.sqrt(max(1 - xx * xx, 0))))
            sh.mark(pts, 6, False)
    draw_vase(sh, cx, prof, mry, bands=[(452, 466), (556, 566)], motif=motif)
    sh.cast_shadows(reach=10)
    return sh


@plate
def vase():
    """irises, tulips and daffodils in a patinated bronze vase"""
    sh = vase_sheet()
    f = W // COLS
    o = downsample(sh.done(), f)
    green = dict(edge=0, inner=2)
    mats = {
        V_STEM: dict(ramp=[2, 10], edge=2),
        V_LEAF: dict(ramp=[2, 2, 10, 14], **green),
        V_SEPAL: dict(ramp=[2, 10], **green),
        V_IRIS: dict(ramp=[5, 13, 13, 15], edge=0, inner=5),            # the standards, lilac
        V_FALL: dict(ramp=[4, 5, 5, 13], edge=0, inner=4),              # the falls, deeper violet
        V_BEARD: dict(ramp=[3, 11, 11], edge=None),
        V_TULIP: dict(ramp=[1, 1, 9, 9, 15], edge=0, inner=1),
        V_TULIP2: dict(ramp=[3, 11, 11, 15], edge=0, inner=3),
        V_DAFF: dict(ramp=[3, 11, 11, 15], edge=0, inner=3),
        V_TRUMPET: dict(ramp=[1, 3, 3, 11], edge=0, inner=1),
        V_VASE: dict(ramp=[6, 6, 14, 11, 15], edge=0, inner=6),            # patinated bronze, brass worn through
        V_BAND: dict(ramp=[8, 3, 11, 11], edge=None),                      # a cast brass rim
        V_MOUTH: dict(ramp=[0, 0], edge=0),
        V_SHADOW: dict(ramp=[0, -1], lift=0.0, gain=1.0, edge=None),
    }
    return ansify(o, mats, use_oid=True, crease=-2.0, depth_jump=1e9, marks=sh.marks, scale=1.0 / f), "a vase of spring flowers"


# ═════════════════════════════════════════════════════════════════════════════════════════
#  a rose window: tracery and stained glass in a wall of dressed stone (2D elevation)
# ═════════════════════════════════════════════════════════════════════════════════════════
def _voronoi(H, W, cell, seed):
    """cells of about `cell` px: (cell id, distance to the nearest edge)"""
    jj, ii = np.mgrid[0:H, 0:W].astype(np.float64)
    gx, gy = ii / cell, jj / cell
    rng = np.random.default_rng(seed)
    jit = rng.random((int(H / cell) + 3, int(W / cell) + 3, 2)) * 0.9 + 0.05
    bx, by = np.floor(gx).astype(int), np.floor(gy).astype(int)
    best = np.full((H, W), 1e9); second = np.full((H, W), 1e9); cid = np.zeros((H, W), np.int64)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            cx, cy = bx + ox, by + oy
            ccx = np.clip(cx, 0, jit.shape[1] - 1); ccy = np.clip(cy, 0, jit.shape[0] - 1)
            d = np.hypot(gx - (cx + jit[ccy, ccx, 0]), gy - (cy + jit[ccy, ccx, 1]))
            closer = d < best
            second = np.where(closer, best, np.minimum(second, d))
            cid = np.where(closer, ccy * 1000 + ccx, cid)
            best = np.minimum(best, d)
    return cid, (second - best) * cell * 0.5


# stained glass families: (material id, ramp from the shade of the lead to the glint)
GLASS = {"blue": (20, [4, 4, 12, 14]), "ruby": (21, [1, 1, 9, 9]), "gold": (22, [3, 11, 11, 15]),
         "green": (23, [2, 10, 10, 14]), "violet": (24, [5, 13, 13, 15]), "sky": (25, [4, 12, 12, 14])}


def glaze(o, sel, cell, seed, family, depth=1e8):
    """fill `sel` with pieces of glass: Voronoi cells of about `cell` px, each given a family by
    family(cell hash, pixel mask) and a brightness of its own, lighter toward its middle"""
    H, W = o.mat.shape
    cid, edge = _voronoi(H, W, cell, seed)
    hsh = (cid * 2654435761) % 1000003
    hsh = cell_hash(cid // 1000, cid % 1000)
    o.mat[sel] = family(hsh, sel)
    o.light[sel] = (0.4 + 0.45 * ((hsh // 100) % 10) / 9.0 + 0.25 * np.clip(edge / cell, 0, 0.5))[sel]
    o.oid[sel] = (cid % 1000003)[sel] + 1
    o.depth[sel] = depth
    o.tone_add[sel] = 0.0


@plate
def rosewindow():
    """a rose window: tracery and stained glass in a wall of dressed stone"""
    H = W
    b = Buffers(W, H)
    jj, ii = np.mgrid[0:H, 0:W].astype(np.float64)
    cx = cy = W / 2.0
    X, Y = ii + 0.5 - cx, jj + 0.5 - cy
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

    # the frame, and the rings between the zones
    for rr, w in ((292, 8.0), (229, 6.5), (104, 6.5), (38, 4.5)):
        bar(r - rr, w)
    # 24 roundels in the outer band
    u, v = fold(24)
    bar(np.hypot(u - 258.0, v) - 18.0, 3.6)
    # 12 lancets between radial colonnettes, with pointed heads
    u, v = fold(12, math.pi / 12)                     # v = 0 on a colonnette
    seg = np.where((u > 104) & (u < 229), v, np.hypot(np.where(u < 104, u - 104, u - 229), v))
    bar(seg, 5.5)
    u, v = fold(12)                                    # v = 0 down the middle of a lancet
    spring, span = 168.0, 2 * 168.0 * math.sin(math.pi / 12) * 0.92
    Rk = span * 0.95
    for s_ in (-1.0, 1.0):
        cv = s_ * (Rk - span / 2)
        d = np.hypot(u - spring, v + cv) - Rk
        d = np.where((u > spring) & (u < 229) & (s_ * v >= -1.0), d, 1e9)
        bar(d, 4.4)
    # the central rosette: eight overlapping circles round a boss
    u, v = fold(8)
    bar(np.hypot(u - 66.0, v) - 30.0, 4.4)
    stone = (best < 0) & (r < 300)
    boss = r < 17
    stone |= boss
    # each bar is a rounded moulding, lit from the upper left
    prof = np.sqrt(np.clip(1.0 - (along / halfw) ** 2, 0, 1)) * halfw
    prof[boss] = np.sqrt(np.clip(1 - (r[boss] / 17.0) ** 2, 0, 1)) * 10
    gy, gx = np.gradient(prof)
    l = np.sqrt(gx * gx + gy * gy + 1.0)
    nx, ny, nz = -gx / l, -gy / l, 1.0 / l
    Ld = np.array([-0.5, -0.62, 0.6]); Ld /= np.linalg.norm(Ld)
    lit = 0.35 + 0.65 * np.clip(nx * Ld[0] + ny * Ld[1] + nz * Ld[2], 0, 1)
    # the deep reveal round the window and the wall of dressed stone
    reveal = (r >= 300) & (r < 318)
    wall = r >= 318
    b.mat[:] = 0                                         # glass, filled in below
    b.mat[stone] = 1
    b.mat[reveal] = 3
    b.mat[wall] = 2
    b.light[stone] = lit[stone]
    b.light[reveal] = 0.5 + 0.45 * np.clip(-(X[reveal] * Ld[0] + Y[reveal] * Ld[1]) / r[reveal], -1, 1)
    b.n[..., 0], b.n[..., 1], b.n[..., 2] = nx, ny, nz
    b.depth[:] = 1.0
    f = W // COLS
    o = downsample(b, f)
    h, w = o.mat.shape
    # glass: a colour for each zone, another along the stone, a few accents
    lj, li = np.mgrid[0:h, 0:w].astype(np.float64)
    lx, ly = (li + 0.5 - w / 2) * f, (lj + 0.5 - h / 2) * f
    rl = np.hypot(lx, ly)
    a24 = np.arctan2(ly, lx) % (2 * math.pi / 24) - math.pi / 24
    in_roundel = np.hypot(rl * np.cos(a24) - 258.0, rl * np.sin(a24)) < 18.0
    zone = np.select([rl < 38, rl < 104, rl < 229, in_roundel], [0, 1, 2, 3], 4)
    G = {k: v[0] for k, v in GLASS.items()}
    field = {0: G["gold"], 1: G["ruby"], 2: G["blue"], 3: G["ruby"], 4: G["sky"]}
    accents = {0: [G["gold"]], 1: [G["blue"], G["gold"]], 2: [G["gold"], G["green"], G["ruby"], G["violet"]], 3: [G["ruby"]], 4: [G["sky"]]}

    def family(hsh, sel):
        out = np.zeros(hsh.shape, np.int32)
        for zk in range(5):
            m = sel & (zone == zk)
            pick = (hsh % 100) < 22
            acc = np.array(accents[zk])
            out[m] = np.where(pick[m], acc[(hsh[m] // 100) % len(acc)], field[zk])
        return out[sel]
    glaze(o, o.mat == 0, 4.2, 9, family, depth=0.5)        # nearer than the stone: leads go on the glass
    # the wall: courses of ashlar, and a carved roundel in each corner
    wl = o.mat == 2
    rng = np.random.default_rng(5)
    course, block = 7, 16
    row = (lj // course).astype(int)
    col = ((li + (row % 2) * (block // 2)) // block).astype(int)
    o.light[wl] = (0.5 + rng.normal(0, 0.05, (row.max() + 1, col.max() + 1))[row, col])[wl]
    joint = wl & ((lj % course == 0) | ((li + (row % 2) * (block // 2)) % block == 0))
    arris = wl & (lj % course == 1) & ~joint                # the top edge of each block catches the light
    marks = []
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        ccx, ccy = w / 2 + sx * 65.5, h / 2 + sy * 65.5
        rc = np.hypot(li + 0.5 - ccx, lj + 0.5 - ccy)
        joint &= rc > 11.5
        o.light[wl & (rc < 10.5)] -= 0.15
        circle = lambda R, ox=0.0, oy=0.0: [(ccx + ox + R * math.cos(t), ccy + oy + R * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 64)]
        marks.append((circle(10.5), 8, None))
        arris &= rc > 11.5
        for k in range(4):                              # a blind quatrefoil carved in it
            a = math.pi / 4 + k * math.pi / 2
            marks.append((circle(3.6, 4.0 * math.cos(a), 4.0 * math.sin(a)), 8, None))
    mats = {1: dict(ramp=[8, 7, 15, 15], dither=None, edge=None), 2: dict(ramp=[8, 7, 7, 15], dither=None, edge=None),
            3: dict(ramp=[0, 8, 7], edge=None)}
    for k, (mid, ramp) in GLASS.items():
        mats[mid] = dict(ramp=ramp, edge=0, inner=0)
    out = ansify(o, mats, use_oid=True, crease=-2.0, depth_jump=1e9, marks=marks)
    out[arris] = 15
    out[joint] = 8
    return out, "a rose window"


# ═════════════════════════════════════════════════════════════════════════════════════════
#  ornaments: the wax seal at the end of a letter, the stamp on the feed's envelope
# ═════════════════════════════════════════════════════════════════════════════════════════
# a fancy signature V, to match the stamp: an entry swash, two curved arms and a rising tail
V_BITMAP = ["...........",
            ".##......##",
            "..##....##.",
            "...#....#..",
            "...#...##..",
            "...##..#...",
            "....#.##...",
            "....###....",
            ".....##...."]


def _put(idx, bitmap, top, left, slot):
    for r, row in enumerate(bitmap):
        for c, ch in enumerate(row):
            if ch == "#":
                idx[top + r, left + c] = slot


@plate
def seal():
    """a wax seal pressed with a V, lit from the upper left"""
    n = 20
    jj, ii = np.mgrid[0:n, 0:n].astype(np.float64)
    x, y = ii + 0.5 - n / 2, jj + 0.5 - n / 2
    r, th = np.hypot(x, y), np.arctan2(y, x)
    edge = 9.4 + 0.45 * np.sin(th * 7 + 1.0) + 0.3 * np.sin(th * 11 + 2.0)       # a blob, not a circle
    wax = r < edge
    idx = np.full((n, n), -1, np.int16)
    idx[wax] = 1
    lit = wax & (x + y < -7.5) & (r > 6.6)                                         # the lit shoulder of the blob
    chk = (ii + jj) % 2 == 0
    idx[lit & ((x + y < -10) | chk)] = 9
    shade = wax & (x + y > 9) & (r > 7.2)                                          # and its shadow
    idx[shade & ((x + y > 11) | chk)] = 0
    ring = wax & (np.abs(r - 6.4) < 0.55)                                          # the pressed ring
    idx[ring & (x + y < 0)] = 0
    idx[ring & (x + y >= 0)] = 9
    _put(idx, V_BITMAP, 5 + 1, 4 + 1, 0)                                           # the V: shadow, then the raised letter
    _put(idx, V_BITMAP, 5, 4, 9)
    return idx, "a wax seal"


# a 3 x 5 pixel alphabet for the stamp's lettering (N and M are 4 wide)
TINY = {
    "A": [".#.", "#.#", "###", "#.#", "#.#"], "E": ["###", "#..", "##.", "#..", "###"],
    "G": [".##", "#..", "#.#", "#.#", ".##"], "N": ["#..#", "##.#", "#.##", "#..#", "#..#"],
    "O": [".#.", "#.#", "#.#", "#.#", ".#."], "P": ["##.", "#.#", "##.", "#..", "#.."],
    "S": [".##", "#..", ".#.", "..#", "##."], "T": ["###", ".#.", ".#.", ".#.", ".#."],
    "Y": ["#.#", "#.#", ".#.", ".#.", ".#."], " ": ["..", "..", "..", "..", ".."],
}


def _text(idx, s, top, cx, slot):
    """letters of TINY centred on column cx, one pixel apart"""
    w = sum(len(TINY[c][0]) + 1 for c in s) - 1
    x = int(round(cx - w / 2))
    for c in s:
        _put(idx, TINY[c], top, x, slot)
        x += len(TINY[c][0]) + 1


def _sprite(idx, rows, top, left, legend):
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch in legend:
                idx[top + r, left + c] = legend[ch]


# the crown: g gold, b brass, o oxblood, r rose, w ivory
CROWN = [
    ".......w.......",
    "......wgw......",
    ".......g.......",
    "..w...ggg...w..",
    ".gbg.gbgbg.gbg.",
    ".gbggbgggbggbg.",
    ".ggbgggrgggbgg.",
    "..gggrgggrggg..",
    "..bbbbbbbbbbb..",
    "..gwgrgwgrgwg..",
    "..bbbbbbbbbbb..",
]
# the cipher: a calligraphic V -- two small entry swashes, a thick rose-shaded downstroke
# and a thin upstroke, meeting at a point. w ivory, r its rose shading
CIPHER = [
    "...............",
    "..ww.......ww..",
    "..wwr.....ww...",
    "...wr.....w....",
    "...wr.....w....",
    "...wr....ww....",
    "...wwr...w.....",
    "....wr...w.....",
    "....wr..ww.....",
    "....wwr.w......",
    ".....wrw.......",
    "......ww.......",
    ".......w.......",
    "...............",
]
STAR = [
    "...g...",
    "g..g..g",
    ".gbgbg.",
    "ggbwbgg",
    ".gbgbg.",
    "g..g..g",
    "...g...",
]


@plate
def stamp():
    """a penny stamp: perforated, a crowned V in a beaded oval on engraved lines, POSTAGE above,
    ONE PENNY below, stars in the corners, a chain down each side"""
    W, H = 62, 74
    PAPER, INK, ROSE, GOLD, BRASS, EDGE, SHADOW = 15, 1, 9, 11, 3, 7, 8
    idx = np.full((H + 1, W + 1), -1, np.int16)
    jj, ii = np.mgrid[0:H, 0:W]
    paper = np.ones((H, W), bool)
    # perforations: a round bite every four pixels
    for k in range(0, W, 4):
        paper[0, k + 1:k + 3] = False; paper[1, k + 2:k + 3] = False
        paper[H - 1, k + 1:k + 3] = False; paper[H - 2, k + 2:k + 3] = False
    for k in range(0, H, 4):
        paper[k + 1:k + 3, 0] = False; paper[k + 2:k + 3, 1] = False
        paper[k + 1:k + 3, W - 1] = False; paper[k + 2:k + 3, W - 2] = False
    # the paper, its edge (so it shows on cream) and its shadow on the envelope
    sh = np.zeros((H + 1, W + 1), bool); sh[1:, 1:] = paper
    idx[sh] = SHADOW
    art = idx[:H, :W]
    art[paper] = PAPER
    pad = np.pad(paper, 1)
    edge = paper & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    art[edge] = EDGE
    # the printed design: a block of red with a hairline inside its edge
    x0, y0, x1, y1 = 5, 5, W - 6, H - 6
    art[y0:y1 + 1, x0:x1 + 1] = INK
    art[y0 + 1, x0 + 1:x1] = GOLD; art[y1 - 1, x0 + 1:x1] = GOLD          # a gilt line just inside its edge
    art[y0 + 1:y1, x0 + 1] = GOLD; art[y0 + 1:y1, x1 - 1] = GOLD
    cxm = (x0 + x1 + 1) / 2
    # top band: POSTAGE between two stars in squares
    tb0, tb1 = y0 + 3, y0 + 11
    for sx in (x0 + 3, x1 - 11):
        art[tb0:tb1 + 1, sx] = PAPER; art[tb0:tb1 + 1, sx + 8] = PAPER
        art[tb0, sx:sx + 9] = PAPER; art[tb1, sx:sx + 9] = PAPER
        _sprite(art, STAR, tb0 + 1, sx + 1, {"g": GOLD, "b": BRASS, "w": PAPER})
    _text(art, "POSTAGE", tb0 + 2, cxm, PAPER)
    # bottom band: ONE PENNY, with a gold lozenge at each end
    bb0 = y1 - 10
    art[bb0, x0 + 3:x1 - 2] = PAPER
    _text(art, "ONE PENNY", bb0 + 3, cxm, PAPER)
    for sx in (x0 + 4, x1 - 6):
        _sprite(art, [".g.", "gbg", ".g."], bb0 + 3, sx, {"g": GOLD, "b": BRASS})
    # the sides: a chain of little rings
    side0, side1 = tb1 + 2, bb0 - 2
    for sx in (x0 + 3, x1 - 6):
        for y in range(side0, side1 + 1):
            ph = (y - side0) % 5
            row = ["....", ".rr.", "r..r", ".rr.", "...."][ph]
            for c, ch in enumerate(row):
                art[y, sx + c] = ROSE if ch == "r" else INK
        art[side0 - 1:side1 + 2, sx - 1] = PAPER; art[side0 - 1:side1 + 2, sx + 4] = PAPER
    # the centre panel: fine diagonal ruling in the corners, the oval of engraved lines
    cx0, cx1, cy0, cy1 = x0 + 8, x1 - 8, side0, side1
    mx, my = (cx0 + cx1 + 1) / 2, (cy0 + cy1 + 1) / 2
    rx, ry = (cx1 - cx0 + 1) / 2 - 0.5, (cy1 - cy0 + 1) / 2 - 0.5
    X, Y = ii + 0.5 - mx, jj + 0.5 - my
    e = np.hypot(X / rx, Y / ry)
    panel = (ii >= cx0) & (ii <= cx1) & (jj >= cy0) & (jj <= cy1)
    out = panel & (e > 1.0)
    art[out] = np.where(((ii - jj) % 3 == 0)[out], ROSE, INK)
    inner = panel & (e <= 0.9)
    art[inner] = np.where((jj[inner] % 2) == 0, ROSE, INK)               # engraved lines, close together
    ring = panel & (e > 0.9) & (e <= 1.0)
    art[ring] = INK
    art[panel & (np.abs(e - 1.0) < 0.035)] = PAPER                        # a fine line round the oval
    # beads round the ring, evenly spaced along it
    n = 30
    for k in range(n):
        t = 2 * math.pi * k / n
        bx, by = mx + 0.95 * rx * math.cos(t) - 0.5, my + 0.95 * ry * math.sin(t) - 0.5
        art[int(round(by)), int(round(bx))] = GOLD
    # the crown over the cipher
    _sprite(art, CROWN, int(my - ry) + 4, int(round(mx - 7.5)), {"g": GOLD, "b": BRASS, "o": INK, "r": INK, "w": PAPER})
    cy = int(my) - 1
    cl = int(round(mx - 8))
    for dy, dx in ((1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)):              # an outline of red round the letter
        _sprite(art, CIPHER, cy + dy, cl + dx, {"w": INK, "r": INK})
    _sprite(art, CIPHER, cy, cl, {"w": PAPER, "r": ROSE})
    return idx, "a stamp"


def favicon(idx, path, size=32):
    """the seal on a transparent square, in the day palette"""
    from PIL import Image
    from ansi import PALETTE
    h, w = idx.shape
    img = np.zeros((size, size, 4), np.uint8)
    oy, ox = (size - h) // 2, (size - w) // 2
    for k, c in PALETTE.items():
        m = idx == k
        img[oy:oy + h, ox:ox + w][m] = list(c) + [255]
    Image.fromarray(img, "RGBA").save(path, optimize=True)


def main():
    args = sys.argv[1:]
    prev = None
    if "--preview" in args:
        i = args.index("--preview")
        prev = args[i + 1]
        del args[i:i + 2]
        os.makedirs(prev, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    import time
    for name in args or list(PLATES):
        t0 = time.time()
        idx, title = PLATES[name]()
        data = to_ans(idx, title)
        with open(os.path.join(OUT, name + ".ans"), "wb") as fh:
            fh.write(data)
        if name == "seal":                               # the seal is the favicon too
            favicon(idx, os.path.join(OUT, "..", "favicon.png"))
        if prev:
            preview(idx, os.path.join(prev, name + "-day.png"))
            preview(idx, os.path.join(prev, name + "-night.png"), night=True)
        print(f"{name}: {idx.shape[1]}x{(idx.shape[0] + 1) // 2} cells, {len(data) / 1024:.0f} KB, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
