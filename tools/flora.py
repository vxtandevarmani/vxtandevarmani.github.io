#!/usr/bin/env python3
"""2D botanical drawing for the plates.

Every petal, leaf, stem and bud is a shape with its own local coordinates: t runs from its
base to its tip, v runs across it from -1 to 1. From those come its outline, a height
profile (cupped petals, folded leaves, round stems) that is lit like a relief, and the
hatch coordinates, so an engraving's lines run along the petal the way an engraver cuts
them. Shapes are painted back to front; overlapping parts cast soft shadows on what lies
below. Fine strokes are either marks (kept as lines, drawn 1px wide once the ANSI art is
shrunk) or ink (drawn into the full-size picture, for the engravings).
"""
import math
import numpy as np
from render import Buffers

LIGHT = np.array([-0.5, -0.62, 0.6])            # toward the light: upper left, in front
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class Sheet:
    def __init__(self, W, H, seed=1, engraving=False):
        self.b = Buffers(W, H)
        self.W, self.H = W, H
        self.engraving = engraving                   # marks and veins go straight in as ink
        self.layer = 0
        self.rng = np.random.default_rng(seed)
        self.b.depth[:] = 1e6
        self.b.light[:] = 1.0
        self.marks = []                              # (points, palette slot, layer)
        jj, ii = np.mgrid[0:H, 0:W]
        self.X = ii.astype(np.float64)
        self.Y = jj.astype(np.float64)

    # ── painting a shape ────────────────────────────────────────────────────────────────
    def _paint(self, box, inside, height, mat, tone_add=None, shade=None, flat=False, ambient=0.42, h1=None, h2=None):
        """write one shape into the buffers (box = slice pair, arrays are box-sized)"""
        if not inside.any():
            return
        self.layer += 1
        b = self.b
        if flat:
            nx = np.zeros_like(height); ny = np.zeros_like(height); nz = np.ones_like(height)
        else:
            gy, gx = np.gradient(height)
            nz = np.ones_like(height)
            l = np.sqrt(gx * gx + gy * gy + 1.0)
            nx, ny, nz = -gx / l, -gy / l, nz / l
        dif = np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0.0, 1.0)
        lit = ambient + (1.0 - ambient) * dif
        if shade is not None:
            lit = lit * shade
        sl = (box[0], box[1])
        m = inside
        b.mat[sl][m] = mat
        b.oid[sl][m] = self.layer
        b.depth[sl][m] = 1e5 - self.layer
        b.n[sl][..., 0][m], b.n[sl][..., 1][m], b.n[sl][..., 2][m] = nx[m], ny[m], nz[m]
        b.light[sl][m] = np.clip(lit[m], 0.0, 1.0)
        b.tone_add[sl][m] = 0.0 if tone_add is None else tone_add[m]
        if h1 is not None:
            b.h1[sl][m] = h1[m]
            b.h2[sl][m] = h2[m]
        b.ink[sl][m] = False                         # whatever was inked below is now covered

    def _box(self, pts, pad=4):
        pts = np.asarray(pts)
        x0 = int(max(0, math.floor(pts[:, 0].min()) - pad)); x1 = int(min(self.W, math.ceil(pts[:, 0].max()) + pad))
        y0 = int(max(0, math.floor(pts[:, 1].min()) - pad)); y1 = int(min(self.H, math.ceil(pts[:, 1].max()) + pad))
        if x1 <= x0 or y1 <= y0:
            return None
        return (slice(y0, y1), slice(x0, x1))

    # ── a blade: petals, leaves, sepals, tepals ────────────────────────────────────────────
    def blade(self, base, angle, length, width, mat, a=0.8, b=0.4, bend=0.0, cup=0.25, curl=0.0,
              fold=0.0, dome=0.15, wave=0.0, waves=5, notch=0.0, serrate=0.0, teeth=14, ao=0.35,
              tone=0.0, tip_dark=0.0, base_dark=0.0, twist=0.0, ambient=0.42, ribbed=0.0):
        """a shape along a (bent) axis from `base` at `angle` (degrees, 0 = right, 90 = down).
        a, b: width profile t^a (1-t)^b (widest at a/(a+b)). returns (t, v) maps and the box."""
        th = math.radians(angle)
        ax, ay = math.cos(th), math.sin(th)
        px, py = -ay, ax
        bx, by = base
        tip = (bx + ax * length + px * bend * length, by + ay * length + py * bend * length)
        corners = [base, tip]
        for t in np.linspace(0, 1, 9):
            cx = bx + ax * length * t + px * bend * length * t * t
            cy = by + ay * length * t + py * bend * length * t * t
            corners += [(cx + px * width * 1.3, cy + py * width * 1.3), (cx - px * width * 1.3, cy - py * width * 1.3)]
        box = self._box(corners)
        if box is None:
            return None
        X, Y = self.X[box] - bx, self.Y[box] - by
        s = X * ax + Y * ay
        q = X * px + Y * py
        t = s / length
        tc = np.clip(t, 0.0, 1.0)
        q = q - bend * length * tc * tc                          # straighten the bent axis
        peak = (a / (a + b)) ** a * (b / (a + b)) ** b
        w = width * (tc ** a) * ((1.0 - tc) ** b) / peak
        if wave:
            w = w * (1.0 + wave * np.sin(tc * math.pi * waves + bx * 0.37))
        if serrate:
            saw = (tc * teeth) % 1.0
            w = w * (1.0 - serrate * saw * smooth(0.05, 0.25, tc))
        w = np.maximum(w, 1e-3)
        v = q / w
        tmax = 1.0 - notch * np.exp(-(v / 0.22) ** 2)
        inside = (t >= 0.0) & (t <= tmax) & (np.abs(v) <= 1.0)
        vv = np.clip(v, -1.0, 1.0)
        W_ = width
        h = cup * W_ * vv * vv                                     # cupped: edges raised
        h += dome * length * np.sin(math.pi * tc)                  # bowed along its length
        h += curl * W_ * smooth(0.72, 1.0, tc) * 1.6               # tip rolled back toward us
        h -= fold * W_ * np.abs(vv)                                # folded along the midrib
        h += twist * W_ * vv * tc
        if ribbed:
            h += ribbed * W_ * 0.15 * np.cos(vv * math.pi * 3)
        shade = 1.0 - ao * (1.0 - smooth(0.0, 0.55, tc))           # darker toward the base
        tadd = tone + tip_dark * smooth(0.7, 1.0, tc) + base_dark * (1.0 - smooth(0.0, 0.4, tc))
        self._paint(box, inside, h, mat, tadd, shade, ambient=ambient, h1=q, h2=s)    # lines run along the blade
        return dict(box=box, t=t, v=v, inside=inside, axis=(ax, ay), perp=(px, py), base=base,
                    length=length, width=width, bend=bend, layer=self.layer)

    # ── round things: buds, centres, anthers, berries ────────────────────────────────────
    def blob(self, center, rx, ry, angle, mat, dome=1.0, tone=0.0, ambient=0.42, lumps=0.0, nl=7, h1dir=0.0):
        th = math.radians(angle)
        c, s_ = math.cos(th), math.sin(th)
        cx, cy = center
        R = max(rx, ry) * (1 + lumps)
        box = self._box([(cx - R, cy - R), (cx + R, cy + R)])
        if box is None:
            return None
        X, Y = self.X[box] - cx, self.Y[box] - cy
        u = (X * c + Y * s_) / rx
        v = (-X * s_ + Y * c) / ry
        r = np.sqrt(u * u + v * v)
        if lumps:
            ang = np.arctan2(v, u)
            r = r / (1.0 + lumps * np.cos(ang * nl))
        inside = r <= 1.0
        h = dome * min(rx, ry) * np.sqrt(np.clip(1.0 - r * r, 0.0, 1.0))
        hd = math.radians(h1dir)
        self._paint(box, inside, h, mat, np.full(u.shape, tone), ambient=ambient,
                    h1=X * math.cos(hd) + Y * math.sin(hd), h2=-X * math.sin(hd) + Y * math.cos(hd))
        return dict(box=box, inside=inside, layer=self.layer)

    # ── stems: a thick curve, shaded round ─────────────────────────────────────────────────
    def stem(self, pts, width, mat, taper=0.6, tone=0.0, thorns=0, thorn_mat=None, ambient=0.42, seed=0):
        pts = np.asarray(pts, np.float64)
        curve = bezier(pts, 64)
        box = self._box(np.vstack([curve - width * 1.5, curve + width * 1.5]))
        if box is None:
            return None
        X, Y = self.X[box], self.Y[box]
        best = np.full(X.shape, 1e9); tpar = np.zeros(X.shape); side = np.zeros(X.shape)
        for i in range(len(curve) - 1):
            ax, ay = curve[i]; bx, by = curve[i + 1]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy + 1e-9
            hh = np.clip(((X - ax) * dx + (Y - ay) * dy) / L2, 0, 1)
            ex, ey = X - (ax + dx * hh), Y - (ay + dy * hh)
            d = np.sqrt(ex * ex + ey * ey)
            closer = d < best
            best = np.where(closer, d, best)
            tpar = np.where(closer, (i + hh) / (len(curve) - 1), tpar)
            side = np.where(closer, np.sign(ex * (-dy) + ey * dx), side)
        wloc = width * (1.0 - (1.0 - taper) * tpar)
        v = side * best / np.maximum(wloc, 1e-3)
        inside = best <= wloc
        h = wloc * np.sqrt(np.clip(1.0 - v * v, 0.0, 1.0))
        seglen = np.sqrt(((curve[1:] - curve[:-1]) ** 2).sum(1)).sum()
        self._paint(box, inside, h, mat, np.full(X.shape, tone), ambient=ambient, h1=side * best, h2=tpar * seglen)
        out = dict(box=box, inside=inside, layer=self.layer, curve=curve)
        if thorns:
            rng = np.random.default_rng(seed)
            for k in range(thorns):
                tt = (k + 0.5 + 0.3 * rng.standard_normal()) / thorns
                tt = min(max(tt, 0.05), 0.95)
                i = int(tt * (len(curve) - 2))
                p0, p1 = curve[i], curve[i + 1]
                d = p1 - p0
                ang = math.degrees(math.atan2(d[1], d[0]))
                sgn = 1 if k % 2 else -1
                wl = width * (1.0 - (1.0 - taper) * tt)
                nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
                base = p0 + nrm * sgn * wl * 0.7
                self.blade(tuple(base), ang + sgn * 70 - 25 * sgn, wl * 1.9, wl * 0.55, thorn_mat or mat, a=0.15, b=1.2,
                           bend=-0.25 * sgn, cup=0.0, dome=0.05, ao=0.2, tone=0.1)
        return out

    # ── marks: strokes drawn 1px wide at the art's resolution ─────────────────────────────
    def mark(self, pts, slot=0, smooth_curve=True):
        """a stroke (or a dot, for one point) in palette slot `slot`, lying on whatever is painted
        so far: shapes painted later cover it"""
        pts = np.asarray(pts, np.float64)
        if self.engraving:
            self.ink_line(pts, 1.0 if len(pts) > 1 else 2.2, smooth_curve)
            return
        curve = bezier(pts, 48) if smooth_curve and len(pts) > 2 else pts
        self.marks.append((curve, slot, self.layer))

    def veins(self, blade, slot, n=0, angle=40, length=0.75):
        """the midrib of a blade, and n pairs of side veins"""
        if blade is None:
            return
        if self.engraving:
            self.ink_veins(blade, n=max(n, 4), angle=angle)
            return
        ax, ay = blade["axis"]; px, py = blade["perp"]; bx, by = blade["base"]
        L, Wd, bend = blade["length"], blade["width"], blade["bend"]

        def at(t, v_px):
            return (bx + ax * L * t + px * (bend * L * t * t + v_px), by + ay * L * t + py * (bend * L * t * t + v_px))
        self.mark([at(t, 0) for t in np.linspace(0.05, 0.85, 12)], slot, False)
        for k in range(n):
            t0 = 0.2 + 0.6 * k / max(n - 1, 1)
            for sgn in (-1, 1):
                self.mark([at(t0, 0), at(min(t0 + length * 0.3, 0.95), sgn * Wd * length * 0.8 * math.sin(math.radians(angle + 20)))], slot, False)

    # ── ink: strokes drawn straight into the full-size picture, for the engravings ────────────
    def ink_line(self, pts, width=1.0, smooth_curve=True):
        pts = np.asarray(pts, np.float64)
        curve = bezier(pts, 48) if smooth_curve and len(pts) > 2 else pts
        box = self._box(curve, pad=int(width) + 2)
        if box is None:
            return
        X, Y = self.X[box], self.Y[box]
        best = np.full(X.shape, 1e9)
        if len(curve) == 1:                          # a dot
            best = np.hypot(X - curve[0][0], Y - curve[0][1])
        for i in range(len(curve) - 1):
            ax, ay = curve[i]; bx, by = curve[i + 1]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy + 1e-9
            hh = np.clip(((X - ax) * dx + (Y - ay) * dy) / L2, 0, 1)
            best = np.minimum(best, np.hypot(X - (ax + dx * hh), Y - (ay + dy * hh)))
        self.b.ink[box] |= best <= width * 0.5

    def ink_veins(self, blade, n=6, angle=40, length=0.75, midrib=True):
        """midrib and lateral veins on a blade, in ink"""
        if blade is None:
            return
        ax, ay = blade["axis"]; px, py = blade["perp"]; bx, by = blade["base"]
        L, Wd, bend = blade["length"], blade["width"], blade["bend"]

        def at(t, v_px):
            return (bx + ax * L * t + px * (bend * L * t * t + v_px), by + ay * L * t + py * (bend * L * t * t + v_px))
        if midrib:
            self.ink_line([at(t, 0) for t in np.linspace(0.02, 0.92, 12)], 1.0, False)
        for k in range(n):
            t0 = 0.12 + 0.75 * k / max(n - 1, 1)
            for sgn in (-1, 1):
                pts = []
                for f in np.linspace(0, 1, 6):
                    tt = t0 + f * length * 0.35
                    pts.append(at(min(tt, 0.97), sgn * f * Wd * length * 0.9 * math.sin(math.radians(angle + 20))))
                self.ink_line(pts, 1.0, False)

    # ── after painting: shadows of upper shapes on lower ones ──────────────────────────────
    def cast_shadows(self, reach=7, strength=0.42):
        b = self.b
        lay = b.oid
        acc = np.zeros(lay.shape)
        dx, dy = -LIGHT[0], -LIGHT[1]                    # shadows fall away from the light
        nrm = math.hypot(dx, dy)
        dx, dy = dx / nrm, dy / nrm
        for k in range(1, reach + 1):
            sx, sy = int(round(-dx * k)), int(round(-dy * k))      # look back toward the light
            src = np.roll(np.roll(lay, -sy, 0), -sx, 1)
            acc = np.maximum(acc, (src > lay) * (1.0 - (k - 1) / reach))
        b.light = b.light * (1.0 - strength * acc * (b.mat > 0))

    def done(self):
        return self.b


def bezier(pts, n=48):
    """a smooth curve through control points (de Casteljau over the whole polygon)"""
    pts = np.asarray(pts, np.float64)
    if len(pts) == 2:
        return np.linspace(pts[0], pts[1], n)
    out = np.zeros((n, 2))
    for i, tt in enumerate(np.linspace(0, 1, n)):
        c = pts.copy()
        while len(c) > 1:
            c = (1 - tt) * c[:-1] + tt * c[1:]
        out[i] = c[0]
    return out
