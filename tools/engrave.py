#!/usr/bin/env python3
"""Pictures -> engravings.

The buffers that tools/ansi.py turns into ANSI art (see render.py) can be cut as an engraving
instead, one pixel to a pixel of the page. Tone becomes lines: every material is hatched along
its h1 coordinate (a line wherever h1 crosses a multiple of `period` pixels), and where it is
darker a second family of lines runs along h2, crosshatching. A line grows from one side of its
groove as the tone deepens, the way a burin cut widens. Outlines go round every shape, and a
wash of colour can lie under the ink, like a hand-tinted print.

By night the plate is cut the other way, as scratchboard: the paper is dark, the lines are
silver and lie where the surface catches the light, so the picture glows out of the vellum.

  engrave(buf, materials)  -> Cut (day and night ink, day and night tints)
  to_slots(cut, night)     -> the engraving in the ANSI palette: ink, and each wash stippled in
                              its palette colour (16 colours, -1 = paper)
  save_ans(cut, path)      -> path-day.ans.gz, path-night.ans.gz
  preview_slots(cut, path) -> a day | night PNG, as it will look
"""
import numpy as np
from PIL import Image

from ansi import PALETTE, NIGHT, BAYER, to_ans

DAY_PAPER = (246, 238, 219)     # for previews: on the page the paper shows through
NIGHT_PAPER = (22, 29, 56)

# per material (any of these can be overridden):
#   tone, contrast, gamma   tone = tone + contrast * (1 - light) ** gamma (+ the scene's tone_add)
#   period                  pixels between lines (default: engrave()'s)
#   gain1, cross, gain2     how fast lines widen with tone; where crosshatching starts, and its gain
#   solid                   tone above which it is solid ink
#   night_*                 the same for the light lines by night
#   hatch, outline, night   False: no lines / no outline / nothing by night
#   tint, alpha             a wash of colour under the ink by day; tint_night, alpha_night by night
#   ansi                    (day slot, night slot): the palette colours the washes are stippled in
#                           (otherwise the nearest to the tint)
DEFAULTS = dict(tone=0.0, contrast=1.0, gamma=1.0, period=None, gain1=1.35, cross=0.55, gain2=1.6, solid=0.94, cap=0.9,
                night_scale=0.9, night_from=0.45, night_gain=0.8, night_cross=0.92, night_gain2=2.0, night_cap=0.42,
                hatch=True, outline=True, night=True, tint=None, alpha=0.3, tint_night=None, alpha_night=None, ansi=None)
INK_SLOT, NIGHT_INK_SLOT = 0, 15                      # ink by day; silver (ivory) by night


def nearest(rgb, pal, exclude=()):
    """the palette slot nearest each colour in rgb (..., 3)"""
    keys = [k for k in pal if k not in exclude]
    P = np.array([pal[k] for k in keys], np.float64)
    d = ((np.asarray(rgb, np.float64)[..., None, :] - P) ** 2).sum(-1)
    return np.array(keys)[d.argmin(-1)]


class Cut:
    def __init__(self, H, W):
        self.ink_d = np.zeros((H, W), bool)
        self.ink_n = np.zeros((H, W), bool)
        self.tint_d = np.zeros((H, W, 3))
        self.a_d = np.zeros((H, W))
        self.tint_n = np.zeros((H, W, 3))
        self.a_n = np.zeros((H, W))
        self.slot_d = np.full((H, W), -1, np.int16)      # the washes' colours in the ANSI palette
        self.slot_n = np.full((H, W), -1, np.int16)
        self.solid = np.zeros((H, W), bool)              # washes laid on solid (stained glass)


def _grad_mag(h, key):
    """|grad h| at each pixel, from neighbours of the same shape only (NaN where there are none)"""
    H, W = h.shape
    gx = np.full((H, W), np.nan)
    gy = np.full((H, W), np.nan)
    dx = np.where(key[:, 1:] == key[:, :-1], h[:, 1:] - h[:, :-1], np.nan)
    dy = np.where(key[1:, :] == key[:-1, :], h[1:, :] - h[:-1, :], np.nan)
    gx[:, :-1] = dx                                          # forward differences,
    gx[:, 1:] = np.where(np.isnan(gx[:, 1:]), dx, gx[:, 1:])  # backward at a shape's far edge
    gy[:-1, :] = dy
    gy[1:, :] = np.where(np.isnan(gy[1:, :]), dy, gy[1:, :])
    g = np.sqrt(np.nan_to_num(gx) ** 2 + np.nan_to_num(gy) ** 2)
    g[np.isnan(gx) & np.isnan(gy)] = np.nan
    return g


def edges(buf, materials, crease=0.8, depth_jump=0.03, use_oid=True):
    """outlines: where the material or shape changes, the depth jumps or the surface folds.
    The line goes on the nearer of the two pixels (or the one that is not paper)."""
    mat, depth = buf.mat, buf.depth
    key = mat.astype(np.int64) * 1_000_003 + (buf.oid.astype(np.int64) if use_oid else 0)
    no_out = np.zeros(mat.shape, bool)
    for m, p in materials.items():
        if not p.get("outline", True):
            no_out |= mat == m
    out = np.zeros(mat.shape, bool)
    n = buf.n
    for axis in (0, 1):
        a = (slice(None), slice(None, -1)) if axis == 1 else (slice(None, -1), slice(None))
        b = (slice(None), slice(1, None)) if axis == 1 else (slice(1, None), slice(None))
        ka, kb = key[a], key[b]
        da, db = depth[a], depth[b]
        both = (mat[a] > 0) & (mat[b] > 0)
        diff = ka != kb
        jump = both & (np.abs(da - db) > depth_jump * np.minimum(da, db))
        dot = (n[a] * n[b]).sum(-1)
        fold = both & (dot < crease)
        e = (diff | jump | fold) & ~(no_out[a] & no_out[b])
        nearer_a = np.where(mat[b] == 0, True, np.where(mat[a] == 0, False, da <= db))
        ea = e & nearer_a & (mat[a] > 0) & ~no_out[a]
        eb = e & ~nearer_a & (mat[b] > 0) & ~no_out[b]
        out[a] |= ea
        out[b] |= eb
    return out


def engrave(buf, materials, period=5.0, outline=True, crease=0.8, depth_jump=0.03, use_oid=True):
    H, W = buf.mat.shape
    cut = Cut(H, W)
    key = buf.mat.astype(np.int64) * 1_000_003 + (buf.oid.astype(np.int64) if use_oid else 0)
    noline = getattr(buf, "noline", np.zeros((H, W), bool))
    night_off = np.zeros((H, W), bool)
    for m, over in materials.items():
        p = dict(DEFAULTS, **over)
        sel = buf.mat == m
        if not sel.any():
            continue
        if not p["night"]:
            night_off |= sel
        light = np.clip(buf.light[sel], 0.0, 1.0)
        tone = np.clip(p["tone"] + p["contrast"] * (1.0 - light) ** p["gamma"] + buf.tone_add[sel], 0.0, 1.0)
        if p["hatch"]:
            per = p["period"] or period
            fams = []
            for h in (buf.h1, buf.h2):
                g = _grad_mag(h, key)[sel]
                g = g[np.isfinite(g) & (g > 1e-9)]
                if g.size == 0:
                    fams.append(np.zeros(tone.shape))
                    continue
                scale = 1.0 / (np.median(g) * per)
                f = h[sel] * scale
                fams.append(1.0 - (f - np.floor(f)))
            d1, d2 = fams

            def width(level, s, g, cap):
                # a line is at least a pixel wide or not there at all: thinner ones would break
                # into dashes, and the dashes into moiré
                w = np.clip((level - s) * g, 0.0, cap)
                return np.where(w * per >= 0.5, np.maximum(w, 1.0 / per), 0.0)

            def cut_lines(level, s1, g1, s2, g2, solid, cap):
                w1, w2 = width(level, s1, g1, cap), width(level, s2, g2, cap)
                return ((d1 > 1.0 - w1) & (w1 > 0)) | ((d2 > 1.0 - w2) & (w2 > 0)) | (level > solid)
            free = ~noline[sel]
            cut.ink_d[sel] = cut_lines(tone, 0.0, p["gain1"], p["cross"], p["gain2"], p["solid"], p["cap"]) & free
            if p["night"]:
                bright = (1.0 - tone) * p["night_scale"]
                cut.ink_n[sel] = cut_lines(bright, p["night_from"], p["night_gain"], p["night_cross"], p["night_gain2"],
                                           2.0, p["night_cap"]) & free
        if p["tint"] is not None:
            cut.tint_d[sel] = p["tint"]
            cut.a_d[sel] = p["alpha"] * (0.8 + 0.4 * (1.0 - light))
            tn = p["tint_night"] if p["tint_night"] is not None else p["tint"]
            an = p["alpha_night"] if p["alpha_night"] is not None else p["alpha"]
            cut.tint_n[sel] = tn
            cut.a_n[sel] = an * (0.6 + 0.6 * light)
            sd, sn = p["ansi"] if p["ansi"] else (int(nearest(p["tint"], PALETTE, (0, 15))), int(nearest(tn, NIGHT, (0,))))
            cut.slot_d[sel] = sd
            cut.slot_n[sel] = sn
    if outline:
        e = edges(buf, materials, crease, depth_jump, use_oid)
        cut.ink_d |= e
        cut.ink_n |= e & ~night_off
    if hasattr(buf, "ink"):
        cut.ink_d |= buf.ink
        cut.ink_n |= buf.ink & ~night_off
    return cut


def to_slots(cut, night=False):
    """the engraving in the ANSI palette: the ink, and under it each wash stippled (ordered
    dither) in its palette colour as densely as it was laid on. -1 = paper."""
    H, W = cut.ink_d.shape
    jj, ii = np.mgrid[0:H, 0:W]
    bay = BAYER[jj % 4, ii % 4]
    slot, a, ink = (cut.slot_n, cut.a_n, cut.ink_n) if night else (cut.slot_d, cut.a_d, cut.ink_d)
    out = np.full((H, W), -1, np.int16)
    wash = (slot >= 0) & ((bay < a) | cut.solid)
    out[wash] = slot[wash]
    out[ink] = NIGHT_INK_SLOT if night else INK_SLOT
    return out


def save_ans(cut, path, title=""):
    """path-day.ans.gz and path-night.ans.gz (a 640-column .ans is a few hundred KB of escapes
    that squeeze to a tenth; static/ansi.js unzips them). Returns the sizes on disk."""
    import gzip
    sizes = []
    for name, night in (("day", False), ("night", True)):
        data = gzip.compress(to_ans(to_slots(cut, night), title), 9, mtime=0)
        with open(f"{path}-{name}.ans.gz", "wb") as fh:
            fh.write(data)
        sizes.append(len(data))
    return sizes


def preview_slots(cut, path):
    """day | night, as the ANSI will look on the page"""
    imgs = []
    for night, pal, paper in ((False, PALETTE, DAY_PAPER), (True, NIGHT, NIGHT_PAPER)):
        idx = to_slots(cut, night)
        img = np.zeros(idx.shape + (3,), np.uint8)
        img[:] = paper
        for k, c in pal.items():
            img[idx == k] = c
        imgs.append(img)
    Image.fromarray(np.hstack([imgs[0], np.zeros((imgs[0].shape[0], 8, 3), np.uint8), imgs[1]])).save(path)
