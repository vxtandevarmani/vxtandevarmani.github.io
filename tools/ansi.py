#!/usr/bin/env python3
"""Pixel art -> ANSI.

`ansify()` turns the renderer's buffers (material, light, outlines) into 16-colour pixel art:
every material has a ramp of palette slots from shadow to highlight, the light picks a step
and an ordered (Bayer) dither blends neighbouring steps, and edges are inked. `to_ans()`
packs two pixels into each CP437 character cell (upper half block with a foreground and a
background colour, iCE colours for bright backgrounds) and appends a SAUCE record, so any
ANSI viewer, and the blog's renderer, shows the right width.

Palette slots (the blog maps them to CSS variables, one set by day and one by night):
  0 ink      1 oxblood  2 moss     3 brass    4 indigo   5 plum     6 verdigris 7 stone
  8 umber    9 rose    10 sage    11 gold    12 cornflower 13 heather 14 seafoam 15 ivory
"""
import math
import time
import numpy as np

PALETTE = {  # day colours, for previews (static/style.css holds the real ones, day and night)
    0: (37, 27, 19), 1: (140, 42, 34), 2: (74, 88, 42), 3: (158, 116, 36), 4: (44, 60, 106), 5: (112, 54, 88),
    6: (46, 112, 92), 7: (178, 160, 130), 8: (90, 75, 58), 9: (196, 78, 88), 10: (140, 160, 86), 11: (232, 186, 82),
    12: (108, 140, 200), 13: (180, 140, 180), 14: (142, 198, 166), 15: (251, 244, 226),
}
NIGHT = {  # on indigo vellum
    0: (11, 14, 28), 1: (172, 60, 46), 2: (88, 107, 54), 3: (176, 134, 44), 4: (61, 84, 143), 5: (132, 70, 108),
    6: (56, 130, 106), 7: (156, 153, 164), 8: (75, 74, 94), 9: (210, 92, 102), 10: (147, 166, 90), 11: (236, 188, 86),
    12: (127, 159, 221), 13: (188, 142, 186), 14: (140, 200, 170), 15: (236, 230, 214),
}
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16.0
BAYER2 = (np.array([[0, 2], [3, 1]]) + 0.5) / 4.0


def thresholds(H, W, mode):
    """per-pixel dither thresholds: "bayer" (16 levels between two colours, smooth but busy),
    "bayer2" (4: flat, 25%, 50%, 75%), "checker" (flat, a 50% checkerboard, flat: the
    banded look of hand-made pixel art), or None (round to the nearest colour)"""
    jj, ii = np.mgrid[0:H, 0:W]
    if mode == "bayer":
        return BAYER[jj % 4, ii % 4]
    if mode == "bayer2":
        return BAYER2[jj % 2, ii % 2]
    if mode == "checker":
        return np.where((ii + jj) % 2 == 0, 0.36, 0.64)
    return np.full((H, W), 0.5)


def downsample(buf, f, cover=0.35):
    """f x f blocks -> one pixel. A block belongs to the commonest material in it, except that
    something beats nothing (material 0) once it covers `cover` of the block, so thin stems,
    bars and spokes stay unbroken. Light is the mean over that material; depth the nearest."""
    if f == 1:
        return buf
    H, W = buf.mat.shape
    h, w = H // f, W // f

    def blocks(a):
        a = a[:h * f, :w * f]
        return a.reshape(h, f, w, f, *a.shape[2:]).swapaxes(1, 2).reshape(h, w, f * f, *a.shape[2:])
    m = blocks(buf.mat)
    # commonest non-zero value per block (zeros sort first and are skipped)
    srt = np.sort(m, axis=2)
    new = np.concatenate([np.ones((h, w, 1), bool), srt[:, :, 1:] != srt[:, :, :-1]], axis=2)
    idx = np.broadcast_to(np.arange(f * f), srt.shape)
    starts = np.maximum.accumulate(np.where(new, idx, 0), axis=2)
    length = np.where(srt > 0, idx - starts + 1, 0)
    best = np.argmax(length, axis=2)
    pick = np.take_along_axis(srt, best[..., None], 2)[..., 0]
    filled = (m > 0).mean(2)
    zeros = (m == 0).sum(2)
    run = np.take_along_axis(length, best[..., None], 2)[..., 0]
    pick = np.where((filled >= cover) | (run > zeros), pick, 0)

    class B:
        pass
    o = B()
    o.mat = pick
    sel = m == pick[..., None]
    cnt = np.maximum(sel.sum(2), 1)
    o.light = (blocks(buf.light) * sel).sum(2) / cnt
    o.sun = (blocks(buf.sun) * sel).sum(2) / cnt if hasattr(buf, "sun") else np.zeros((h, w))
    o.tone_add = (blocks(buf.tone_add) * sel).sum(2) / cnt
    o.depth = np.where(sel, blocks(buf.depth), 1e12).min(2)
    first = np.argmax(sel, axis=2)[..., None]
    o.oid = np.take_along_axis(blocks(buf.oid), first, 2)[..., 0]
    o.pos = np.take_along_axis(blocks(buf.pos), first[..., None], 2)[:, :, 0]
    nn = (blocks(buf.n) * sel[..., None]).sum(2)
    o.n = nn / np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-9)
    return o


def edges_lowres(o, depth_jump=0.04, crease=0.5, use_oid=True, side="near"):
    """outline pixels: `outer` where the material changes (or meets nothing), `inner` where
    one object of the same material overlaps another, the depth jumps, or the surface folds.
    The line goes on the nearer side (the object's own edge), or with side="far" on what lies
    behind it, like the dark gap round a part, which keeps small parts (teeth) whole."""
    H, W = o.mat.shape
    outer = np.zeros((H, W), bool)
    inner = np.zeros((H, W), bool)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        nb = np.roll(np.roll(o.mat, -dy, 0), -dx, 1)
        nd = np.roll(np.roll(o.depth, -dy, 0), -dx, 1)
        nn = np.roll(np.roll(o.n, -dy, 0), -dx, 1)
        no = np.roll(np.roll(o.oid, -dy, 0), -dx, 1)
        order = np.sign(o.depth - nd)                                   # -1: this side is nearer
        order = np.where(order == 0, np.sign(o.oid - no), order)       # level: one side only
        order = np.where(order == 0, np.sign(o.mat - nb), order)
        near = order <= 0 if side == "near" else order >= 0
        outer |= (nb != o.mat) & near
        same = (nb == o.mat) & (o.mat > 0)
        inn = (np.abs(nd - o.depth) > depth_jump * np.minimum(nd, o.depth)) | ((nn * o.n).sum(-1) < crease)
        if use_oid:
            inn |= no != o.oid
        inner |= same & inn & near
    for e in (outer, inner):
        e[0, :] = e[-1, :] = False
        e[:, 0] = e[:, -1] = False
    return outer & (o.mat > 0), inner & ~outer


def ansify(o, mats, outline=True, depth_jump=0.04, crease=0.5, use_oid=True, marks=(), scale=1.0, dither="checker", side="near",
           marks_on=None):
    """o: buffers at the art's resolution. mats[id] = dict(ramp=[slots, dark..light], gamma, lift,
    gain, edge=slot for its outline, inner=slot for lines inside it (None: none), dither=mode
    (see thresholds()), bevel=(light slot, shade slot) for a pixel rim lit from the upper left).
    Slot -1 is paper. Material 0, or one not listed, is left as paper.
    marks: strokes to draw on top, see draw_marks(); marks_on: where they may be drawn (a mask)."""
    H, W = o.mat.shape
    out = np.full((H, W), -1, np.int16)
    thr_cache = {}
    for mid, spec in mats.items():
        sel = o.mat == mid
        if not sel.any():
            continue
        ramp = np.array(spec["ramp"])
        v = np.clip(spec.get("lift", 0.0) + spec.get("gain", 1.0) * o.light[sel] - o.tone_add[sel], 0.0, 1.0)
        v = v ** spec.get("gamma", 1.0)
        p = v * (len(ramp) - 1)
        lo = np.floor(p).astype(int)
        mode = spec.get("dither", dither)
        if mode not in thr_cache:
            thr_cache[mode] = thresholds(H, W, mode)
        step = (p - lo > thr_cache[mode][sel]).astype(int)
        out[sel] = ramp[np.clip(lo + step, 0, len(ramp) - 1)]
        if spec.get("bevel"):
            hi, sh = spec["bevel"]
            m = o.mat == mid
            rim = lambda dy, dx: m & ((np.roll(np.roll(o.mat, dy, 0), dx, 1) != mid)
                                      | (np.roll(np.roll(o.depth, dy, 0), dx, 1) > o.depth * (1 + depth_jump)))
            dark = rim(-1, 0) | rim(0, -1)            # the neighbour below or to the right drops away
            lit = rim(1, 0) | rim(0, 1)               # ... above or to the left
            out[dark & ~lit] = sh
            out[lit] = hi
    if outline:
        outer, inner = edges_lowres(o, depth_jump, crease, use_oid, side)
        for mid, spec in mats.items():
            for e, key, default in ((outer, "edge", 0), (inner, "inner", None)):
                col = spec.get(key, default)
                if col is not None:
                    out[e & (o.mat == mid)] = col
    draw_marks(out, o, marks, scale, marks_on)
    return out


# one step lighter, for light falling across the art (sunbeams)
LIGHTER = {-1: -1, 0: 8, 8: 7, 7: 15, 15: 15, 1: 9, 9: 15, 2: 10, 10: 14, 3: 11, 11: 15, 4: 12, 12: 14, 5: 13, 13: 15, 6: 14, 14: 15}


def lighten(out, amount, mode="checker"):
    """lift the colours one step where `amount` (0..1) is lit, dithered"""
    thr = thresholds(*out.shape, mode)
    m = amount > thr
    lut = np.array([LIGHTER[k] for k in range(-1, 16)])
    out[m] = lut[out[m] + 1]
    return out


def pixel_line(pts):
    """a 1px line through points (any units: already scaled to pixels), without the doubled
    corners plain Bresenham leaves: the "pixel perfect" rule drops an L's elbow"""
    pts = np.asarray(pts, np.float64)
    path = []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        n = int(max(abs(x1 - x0), abs(y1 - y0)) * 3) + 1
        for t in np.linspace(0, 1, n + 1):
            p = (int(math.floor(x0 + (x1 - x0) * t)), int(math.floor(y0 + (y1 - y0) * t)))
            if not path or path[-1] != p:
                path.append(p)
    if len(pts) == 1:
        path = [(int(math.floor(pts[0][0])), int(math.floor(pts[0][1])))]
    out = []
    for p in path:
        if len(out) >= 2:
            a, b = out[-2], out[-1]
            if abs(p[0] - a[0]) == 1 and abs(p[1] - a[1]) == 1 and (b[0] == a[0] or b[1] == a[1]):
                out.pop()
        out.append(p)
    return out


def draw_marks(out, o, marks, scale=1.0, on=None):
    """marks: (points, slot, layer). Each is drawn as a 1px line (a single point is a dot) in
    palette slot `slot`, but only where nothing painted after it covers it (o.oid <= layer),
    and only where `on` allows, if given."""
    H, W = out.shape
    for pts, slot, layer in marks:
        for x, y in pixel_line(np.asarray(pts, np.float64) * scale):
            if 0 <= x < W and 0 <= y < H and o.mat[y, x] > 0 and (layer is None or o.oid[y, x] <= layer) \
                    and (on is None or on[y, x]):
                out[y, x] = slot


def to_ans(idx, title="", author="vxtandevarmani", group="moongarden"):
    """idx: (H, W) palette slots, -1 = paper. returns CP437 bytes with a SAUCE record.
    Two pixels to a cell (half blocks, iCE colours for bright backgrounds); for each cell the
    encoder picks whichever of ▀ ▄ █ and a coloured space needs the fewest attribute changes,
    and writes only the attributes that change."""
    idx = np.asarray(idx)
    H, W = idx.shape
    if H % 2:
        idx = np.vstack([idx, np.full((1, W), -1, idx.dtype)])
        H += 1
    ANY = None
    fg, bold, bg, blink = 7, False, -1, False               # the terminal's state after a reset

    def sgr(f, b):
        """codes to reach foreground f (0-15, or ANY) and background b (-1 default, 0-15, or ANY)"""
        nonlocal fg, bold, bg, blink
        codes = []
        if f is not ANY:
            if (f >= 8) != bold:
                codes.append("1" if f >= 8 else "22")
                bold = f >= 8
            if f % 8 != fg:
                codes.append(str(30 + f % 8))
                fg = f % 8
        if b is not ANY:
            if b < 0:
                if bg != -1:
                    codes.append("49")
                    bg = -1
            else:
                if (b >= 8) != blink:
                    codes.append("5" if b >= 8 else "25")
                    blink = b >= 8
                if bg != b % 8:
                    codes.append(str(40 + b % 8))
                    bg = b % 8
        return ("\x1b[" + ";".join(codes) + "m").encode("ascii") if codes else b""

    def cost(f, b):
        n = 0
        if f is not ANY:
            n += ((f >= 8) != bold) + (f % 8 != fg)
        if b is not ANY:
            n += (bg != -1) if b < 0 else ((b >= 8) != blink) + (bg != b % 8)
        return n

    out = bytearray()
    for y in range(0, H, 2):
        top, bot = idx[y], idx[y + 1]
        filled = np.nonzero((top >= 0) | (bot >= 0))[0]
        end = filled[-1] + 1 if filled.size else 0
        line = bytearray()
        for x in range(end):
            t, b = int(top[x]), int(bot[x])
            if t < 0 and b < 0:
                opts = [(0x20, ANY, -1)]
            elif t == b:
                opts = [(0xDB, t, ANY), (0x20, ANY, t)]
            elif b < 0:
                opts = [(0xDF, t, -1)]
            elif t < 0:
                opts = [(0xDC, b, -1)]
            else:
                opts = [(0xDF, t, b), (0xDC, b, t)]
            ch, f, bk = min(opts, key=lambda o: cost(o[1], o[2]))
            line += sgr(f, bk) + bytes([ch])
        out += line + b"\r\n"
    data = bytes(out) + b"\x1b[0m"
    return data + b"\x1a" + sauce(len(data), W, H // 2, title, author, group)


def from_ans(data, cols):
    """the inverse, for checking: CP437 half-block art -> (H, W) palette slots, -1 = paper.
    Follows static/ansi.js (bold = bright foreground, blink = bright background)."""
    if b"\x1a" in data:
        data = data[:data.index(b"\x1a")]
    rows, x, y = {}, 0, 0
    fg, bold, bg, blink = 7, False, -1, False
    i = 0
    while i < len(data):
        c = data[i]
        if c == 0x1B and data[i + 1:i + 2] == b"[":
            j = i + 2
            while not (0x40 <= data[j] <= 0x7E):
                j += 1
            for v in [int(v) if v else 0 for v in data[i + 2:j].decode().split(";")]:
                if v == 0: fg, bold, bg, blink = 7, False, -1, False
                elif v == 1: bold = True
                elif v == 22: bold = False
                elif v == 5: blink = True
                elif v == 25: blink = False
                elif 30 <= v <= 37: fg = v - 30
                elif 40 <= v <= 47: bg = v - 40
                elif v == 49: bg = -1
            i = j + 1
            continue
        i += 1
        if c == 0x0D: x = 0; continue
        if c == 0x0A: y += 1; continue
        if x >= cols: x = 0; y += 1
        f = fg + 8 if bold and fg < 8 else fg
        b = bg + 8 if blink and 0 <= bg < 8 else bg
        top = f if c in (0xDB, 0xDF) else b
        bot = f if c in (0xDB, 0xDC) else b
        rows[(2 * y, x)] = top
        rows[(2 * y + 1, x)] = bot
        x += 1
    H = max(k[0] for k in rows) + 1 if rows else 0
    out = np.full((H, cols), -1, np.int16)
    for (yy, xx), v in rows.items():
        out[yy, xx] = v
    return out


def sauce(size, cols, rows, title, author, group):
    def pad(s, n):
        return s.encode("cp437", "replace")[:n].ljust(n, b" ")
    rec = b"SAUCE00" + pad(title, 35) + pad(author, 20) + pad(group, 20) + time.strftime("%Y%m%d").encode()
    rec += size.to_bytes(4, "little") + bytes([1, 1]) + cols.to_bytes(2, "little") + rows.to_bytes(2, "little")
    rec += (0).to_bytes(2, "little") * 2 + bytes([0, 1]) + b"IBM VGA".ljust(22, b"\0")
    assert len(rec) == 128
    return rec


def preview(idx, path, cell=4, night=False, paper=None):
    """a PNG of the art as it will look: square pixels `cell` px, paper colour behind"""
    from PIL import Image
    pal = NIGHT if night else PALETTE
    paper = paper or ((22, 29, 56) if night else (246, 238, 219))
    H, W = idx.shape
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = paper
    for k, c in pal.items():
        img[idx == k] = c
    Image.fromarray(img).resize((W * cell, H * cell), Image.NEAREST).save(path)
