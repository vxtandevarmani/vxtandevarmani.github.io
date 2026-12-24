#!/usr/bin/env python3
"""Scenes for the plates.

A scene is either 3D (a signed distance function, raymarched here) or 2D (shapes drawn
straight into the buffers, see flora.py). Both fill the same buffers, per pixel:

  mat     material id (0 = nothing: paper, or sky through a window)
  depth   distance from the eye (for outlines)
  n       surface normal (for outlines at folds)
  light   how lit the pixel is, 0..1 (shadows and ambient occlusion included)
  sun     how much of the first light reaches it (its shadow times its angle)
  pos     where the ray landed (for patterns: floor tiles, courses of stone)
  h1, h2  hatch coordinates, for the engravings: engraved lines run along h1 = const (h2 for
          crosshatching), given per material by the scene's hatch function

and tools/ansi.py turns them into ANSI art, or tools/engrave.py into an engraving.
"""
import math
import numpy as np
from numba import njit, prange

# ── small vector helpers (scalars, so numba keeps everything in registers) ────────────────
@njit(inline="always", fastmath=True)
def clamp(x, a, b):
    return a if x < a else (b if x > b else x)


@njit(inline="always", fastmath=True)
def mix(a, b, t):
    return a + (b - a) * t


@njit(inline="always", fastmath=True)
def smin(a, b, k):
    h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return mix(b, a, h) - k * h * (1.0 - h)


@njit(inline="always", fastmath=True)
def length2(x, y):
    return math.sqrt(x * x + y * y)


@njit(inline="always", fastmath=True)
def length3(x, y, z):
    return math.sqrt(x * x + y * y + z * z)


@njit(inline="always", fastmath=True)
def extrude(d2, dz, half):
    """extrude a 2D distance d2 along an axis; dz is the coordinate along it"""
    wx, wy = d2, abs(dz) - half
    return min(max(wx, wy), 0.0) + length2(max(wx, 0.0), max(wy, 0.0))


@njit(inline="always", fastmath=True)
def sd_box2(x, y, bx, by):
    dx, dy = abs(x) - bx, abs(y) - by
    return length2(max(dx, 0.0), max(dy, 0.0)) + min(max(dx, dy), 0.0)


@njit(inline="always", fastmath=True)
def sd_box3(x, y, z, bx, by, bz):
    dx, dy, dz = abs(x) - bx, abs(y) - by, abs(z) - bz
    return length3(max(dx, 0.0), max(dy, 0.0), max(dz, 0.0)) + min(max(dx, max(dy, dz)), 0.0)


@njit(inline="always", fastmath=True)
def sd_segment2(px, py, ax, ay, bx, by):
    pax, pay, bax, bay = px - ax, py - ay, bx - ax, by - ay
    h = clamp((pax * bax + pay * bay) / (bax * bax + bay * bay), 0.0, 1.0)
    return length2(pax - bax * h, pay - bay * h)


@njit(inline="always", fastmath=True)
def sd_segment3(px, py, pz, ax, ay, az, bx, by, bz):
    pax, pay, paz = px - ax, py - ay, pz - az
    bax, bay, baz = bx - ax, by - ay, bz - az
    h = clamp((pax * bax + pay * bay + paz * baz) / (bax * bax + bay * bay + baz * baz), 0.0, 1.0)
    return length3(pax - bax * h, pay - bay * h, paz - baz * h)


@njit(inline="always", fastmath=True)
def sd_torus(x, y, z, R, r):
    """torus around the y axis"""
    return length2(length2(x, z) - R, y) - r


@njit(inline="always", fastmath=True)
def rep_angle(x, y, n, phase):
    """fold the plane into one of n equal wedges; returns local (radial, tangential) coords"""
    a = math.atan2(y, x) - phase
    w = 2.0 * math.pi / n
    a = a - w * math.floor(a / w + 0.5)
    r = length2(x, y)
    return r * math.cos(a), r * math.sin(a)


@njit(fastmath=True)
def sd_gear2(x, y, R, n, m, phase):
    """2D gear of pitch radius R with n teeth of module m (tapered, slightly rounded)"""
    r = length2(x, y)
    root = R - 1.25 * m
    tip = R + m
    if r > tip + 2.0 * m:
        return r - tip
    u, v = rep_angle(x, y, n, phase)
    # tooth: half width tapers from root to tip
    hw = (0.5 * math.pi * m / 2.0) * (1.25 - 0.55 * (u - root) / (tip - root))
    tooth = max(abs(v) - hw, max(u - tip, root - 0.2 * m - u))
    return min(r - root, tooth)


@njit(fastmath=True)
def sd_spokes2(x, y, r_in, r_out, n, width, phase):
    """negative where the wheel is cut away: windows between n spokes in an annulus"""
    r = length2(x, y)
    u, v = rep_angle(x, y, n, phase)
    spoke = abs(v) - 0.5 * width                     # inside spoke when negative
    window = max(max(r - r_out, r_in - r), -spoke)
    return window


# ── the 3D renderer ──────────────────────────────────────────────────────────────────────
@njit(inline="always", fastmath=True)
def camera_ray(cam, fov, W, H, i, j):
    """the eye and the unit direction of the ray through pixel (i, j)"""
    cx, cy, cz, tx, ty, tz = cam[0], cam[1], cam[2], cam[3], cam[4], cam[5]
    fx, fy, fz = tx - cx, ty - cy, tz - cz
    l = length3(fx, fy, fz)
    fx, fy, fz = fx / l, fy / l, fz / l
    rx, ry, rz = -fz, 0.0, fx                      # right = forward x up(0,1,0)
    l = length3(rx, ry, rz)
    rx, ry, rz = rx / l, ry / l, rz / l
    ux, uy, uz = ry * fz - rz * fy, rz * fx - rx * fz, rx * fy - ry * fx
    th = math.tan(0.5 * fov)
    u = (2.0 * (i + 0.5) / W - 1.0) * (W / H) * th
    v = (1.0 - 2.0 * (j + 0.5) / H) * th
    dx, dy, dz = fx + u * rx + v * ux, fy + u * ry + v * uy, fz + u * rz + v * uz
    l = length3(dx, dy, dz)
    return cx, cy, cz, dx / l, dy / l, dz / l


def project(cam, fov_deg, W, H, pts):
    """world points -> continuous pixel coordinates (x, y) for an image W x H seen by `cam`
    (pixel (i, j) covers [i, i+1) x [j, j+1)); the inverse of camera_ray"""
    c, t = np.array(cam[:3], np.float64), np.array(cam[3:], np.float64)
    f = (t - c) / np.linalg.norm(t - c)
    r = np.array([-f[2], 0.0, f[0]]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    th = math.tan(math.radians(fov_deg) / 2)
    d = np.asarray(pts, np.float64) - c
    zc = d @ f
    us, vs = (d @ r) / zc, (d @ u) / zc
    return np.column_stack([(us / ((W / H) * th) + 1) * W / 2, (1 - vs / th) * H / 2])


@njit(fastmath=True)
def no_hatch(mat, x, y, z, nx, ny, nz):
    return 0.0, 0.0


def make_renderer(scene, hatch=no_hatch):
    """scene(x,y,z) -> (distance, material id); hatch(mat,x,y,z,nx,ny,nz) -> (h1, h2) in world units"""

    @njit(fastmath=True)
    def dist(x, y, z):
        return scene(x, y, z)[0]

    @njit(fastmath=True)
    def normal(x, y, z, e):
        # tetrahedral central differences: 4 samples
        a = dist(x + e, y - e, z - e)
        b = dist(x - e, y - e, z + e)
        c = dist(x - e, y + e, z - e)
        d = dist(x + e, y + e, z + e)
        nx = a - b - c + d
        ny = -a - b + c + d
        nz = -a + b - c + d
        l = length3(nx, ny, nz) + 1e-12
        return nx / l, ny / l, nz / l

    @njit(fastmath=True)
    def shadow(x, y, z, lx, ly, lz, tmax, k):
        res, t = 1.0, 0.02
        for _ in range(160):
            h = dist(x + lx * t, y + ly * t, z + lz * t)
            if h < 0.0005:
                return 0.0
            res = min(res, k * h / t)
            t += clamp(h, 0.01, 0.6)
            if t > tmax:
                break
        return clamp(res, 0.0, 1.0)

    @njit(fastmath=True)
    def occlusion(x, y, z, nx, ny, nz, scale):
        occ, w = 0.0, 1.0
        for i in range(1, 6):
            h = scale * (0.02 + 0.12 * i)
            d = dist(x + nx * h, y + ny * h, z + nz * h)
            occ += (h - d) * w
            w *= 0.75
        return clamp(1.0 - 2.2 * occ / scale, 0.0, 1.0)

    @njit(parallel=True, fastmath=True)
    def render(W, H, cam, fov, lights, tmax, ao_scale, steps, relax, ambient,
               mat, depth, nrm, light, sun, pos, h1, h2):
        for j in prange(H):
            for i in range(W):
                cx, cy, cz, dx, dy, dz = camera_ray(cam, fov, W, H, i, j)
                t = 0.0
                hit = -1
                for s in range(steps):
                    px, py, pz = cx + dx * t, cy + dy * t, cz + dz * t
                    d, m = scene(px, py, pz)
                    if d < 0.0004 * (1.0 + t):
                        hit = m
                        break
                    t += d * relax
                    if t > tmax:
                        break
                if hit < 0:
                    mat[j, i] = 0
                    depth[j, i] = 1e9
                    continue
                px, py, pz = cx + dx * t, cy + dy * t, cz + dz * t
                nx, ny, nz = normal(px, py, pz, 0.0006 * (1.0 + t))
                mat[j, i] = hit
                depth[j, i] = t
                nrm[j, i, 0], nrm[j, i, 1], nrm[j, i, 2] = nx, ny, nz
                pos[j, i, 0], pos[j, i, 1], pos[j, i, 2] = px, py, pz
                ox, oy, oz = px + nx * 0.002, py + ny * 0.002, pz + nz * 0.002
                occ = occlusion(px, py, pz, nx, ny, nz, ao_scale)
                lit = 0.0
                for k in range(lights.shape[0]):
                    lx, ly, lz, power, soft = lights[k, 0], lights[k, 1], lights[k, 2], lights[k, 3], lights[k, 4]
                    dif = nx * lx + ny * ly + nz * lz
                    if dif > 0.0:
                        sh = shadow(ox, oy, oz, lx, ly, lz, tmax, soft) if soft > 0.0 else 1.0
                        lit += power * dif * sh
                        if k == 0:
                            sun[j, i] = dif * sh
                light[j, i] = clamp(ambient * occ + lit * (0.55 + 0.45 * occ), 0.0, 1.0)
                a, b = hatch(hit, px, py, pz, nx, ny, nz)
                h1[j, i] = a
                h2[j, i] = b

    def run(W, H, cam, fov_deg, lights, tmax=200.0, ao_scale=1.0, steps=220, relax=0.85, ambient=0.3):
        buf = Buffers(W, H)
        render(W, H, np.array(cam, np.float64), math.radians(fov_deg), np.array(lights, np.float64),
               tmax, ao_scale, steps, relax, ambient, buf.mat, buf.depth, buf.n, buf.light, buf.sun, buf.pos, buf.h1, buf.h2)
        return buf

    return run


class Buffers:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.mat = np.zeros((H, W), np.int32)
        self.depth = np.full((H, W), 1e9, np.float64)
        self.n = np.zeros((H, W, 3), np.float64)
        self.n[..., 2] = 1.0
        self.light = np.ones((H, W), np.float64)
        self.sun = np.zeros((H, W), np.float64)
        self.pos = np.zeros((H, W, 3), np.float64)
        self.tone_add = np.zeros((H, W), np.float64)   # extra darkness (patterns)
        self.oid = np.zeros((H, W), np.int32)          # object id: an outline where it changes (2D scenes)
        self.h1 = np.zeros((H, W), np.float64)         # hatch coordinates (engravings)
        self.h2 = np.zeros((H, W), np.float64)
        self.ink = np.zeros((H, W), bool)              # lines drawn directly (veins, lead cames)
        self.noline = np.zeros((H, W), bool)           # keep these pixels free of hatching
