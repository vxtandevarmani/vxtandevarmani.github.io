#!/usr/bin/env python3
"""Turn a script font into a pixel font.

Every glyph is rasterised onto a pixel grid (--ppem pixels per em) and rebuilt from square
pixels, so the result is real, selectable text that looks hand-pixelled and stays crisp at
whole multiples of --ppem (a 40 px/em font at 40px, 80px, 120px...).

the blog's two fonts:
  python3 tools/pixelfont.py tools/fontsrc/PinyonScript-Regular.ttf static/fonts/moongarden-script \\
      --family "Moongarden Script" --ppem 40 --thr 0.32
  python3 tools/pixelfont.py tools/fontsrc/HerrVonMuellerhoff-Regular.ttf static/fonts/moongarden-spencer \\
      --family "Moongarden Spencer" --ppem 80 --thr 0.30

--thr is the share of a pixel the pen must cover to set it: lower is bolder, higher thinner.
writes OUT.woff2 (and OUT.ttf with --ttf). needs: pip install fonttools brotli pillow
the source font's licence (SIL OFL) carries over; a derivative must not use its Reserved Font Name.
"""
import argparse, math
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

U = 50                                          # font units per pixel
SS = 8                                          # supersampling when measuring coverage
CHARS = [c for c in range(0x20, 0x7F)] + [c for c in range(0xA0, 0x100)] + \
        [0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2026, 0x2039, 0x203A]


def pixels(font_hi, ch, ppem, thr):
    """pixels (px, py) that are on for ch; px right of the origin, py down from the baseline"""
    l, t, r, b = font_hi.getbbox(ch, anchor="ls")
    if r <= l or b <= t:
        return set()
    X0 = (math.floor(l / SS) - 1) * SS                          # grid-aligned box around the glyph
    Y0 = (math.floor(t / SS) - 1) * SS
    X1 = (math.ceil(r / SS) + 1) * SS
    Y1 = (math.ceil(b / SS) + 1) * SS
    im = Image.new("L", (X1 - X0, Y1 - Y0), 0)
    ImageDraw.Draw(im).text((-X0, -Y0), ch, font=font_hi, fill=255, anchor="ls")
    small = im.resize(((X1 - X0) // SS, (Y1 - Y0) // SS), Image.BOX)
    w, h = small.size
    px = small.load()
    on = set()
    for j in range(h):
        for i in range(w):
            if px[i, j] / 255 > thr:
                on.add((X0 // SS + i, Y0 // SS + j))
    return on


def rects(on):
    """merge pixels into rectangles: horizontal runs, then identical runs stacked vertically"""
    rows = {}
    for x, y in on:
        rows.setdefault(y, []).append(x)
    runs = {}
    for y, xs in rows.items():
        xs.sort()
        start = prev = xs[0]
        for x in xs[1:] + [None]:
            if x is not None and x == prev + 1:
                prev = x
                continue
            runs.setdefault(y, []).append((start, prev + 1))
            if x is not None:
                start = prev = x
    out, open_ = [], {}
    for y in sorted(runs):
        nxt = {}
        for run in runs[y]:
            if run in open_ and open_[run][1] == y:              # continues the rectangle above
                y0, _ = open_.pop(run)
                nxt[run] = (y0, y + 1)
            else:
                nxt[run] = (y, y + 1)
        for run, (y0, y1) in open_.items():
            out.append((run[0], y0, run[1], y1))
        open_ = nxt
    for run, (y0, y1) in open_.items():
        out.append((run[0], y0, run[1], y1))
    return out


def glyph_from(rs):
    pen = TTGlyphPen(None)
    for x0, y0, x1, y1 in rs:                                     # pixel rows run downward; font y runs up
        bx0, bx1, by0, by1 = x0 * U, x1 * U, -y1 * U, -y0 * U
        pen.moveTo((bx0, by0)); pen.lineTo((bx0, by1)); pen.lineTo((bx1, by1)); pen.lineTo((bx1, by0))
        pen.closePath()
    return pen.glyph()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--family", required=True)
    ap.add_argument("--ppem", type=int, default=40)
    ap.add_argument("--thr", type=float, default=0.32, help="coverage needed to set a pixel (lower = bolder)")
    ap.add_argument("--note", default="")
    ap.add_argument("--ttf", action="store_true", help="also write OUT.ttf")
    ap.add_argument("--ascent", type=int, help="height of the line box above the baseline, in pixels (default: the source's)")
    ap.add_argument("--descent", type=int, help="its depth below the baseline, in pixels")
    a = ap.parse_args()

    src = TTFont(a.src)
    src_upm = src["head"].unitsPerEm
    cmap = src.getBestCmap()
    hmtx = src["hmtx"]
    hi = ImageFont.truetype(a.src, a.ppem * SS)
    upm = a.ppem * U
    to_px = lambda v: round(v / src_upm * a.ppem)

    order, glyphs, metrics, cmap_out = [".notdef"], {}, {}, {}
    nd = TTGlyphPen(None)
    glyphs[".notdef"] = nd.glyph()
    metrics[".notdef"] = (upm // 2, 0)
    for cp in CHARS:
        if cp not in cmap:
            continue
        name = "space" if cp == 0x20 else f"uni{cp:04X}"
        adv = to_px(hmtx[cmap[cp]][0]) * U                        # whole pixels, so text stays on the grid
        on = pixels(hi, chr(cp), a.ppem, a.thr) if cp != 0x20 else set()
        g = glyph_from(rects(on))
        xs = [x for x, _ in on]
        glyphs[name] = g
        metrics[name] = (adv, (min(xs) * U) if xs else 0)
        cmap_out[cp] = name
        order.append(name)

    hhea, os2 = src["hhea"], src["OS/2"]
    asc, desc = to_px(hhea.ascent) * U, to_px(hhea.descent) * U
    if a.ascent is not None:                                        # a tighter box: selections hug the letters
        asc = a.ascent * U
    if a.descent is not None:
        desc = -a.descent * U
    fb = FontBuilder(upm, isTTF=True)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap(cmap_out)
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=asc, descent=desc)
    src_name = src["name"].getDebugName(1)
    copyright_ = src["name"].getDebugName(0) or ""
    fb.setupNameTable({
        "familyName": a.family, "styleName": "Regular",
        "uniqueFontIdentifier": f"{a.family.replace(' ', '')}-Regular",
        "fullName": f"{a.family} Regular", "psName": f"{a.family.replace(' ', '')}-Regular",
        "version": "Version 1.000",
        "copyright": f"{copyright_.rstrip('. ')}. Pixel derivative of {src_name}. {a.note}".strip(),
        "licenseDescription": "This Font Software is licensed under the SIL Open Font License, Version 1.1.",
        "licenseInfoURL": "https://openfontlicense.org",
    })
    fb.setupOS2(sTypoAscender=asc, sTypoDescender=desc, sTypoLineGap=0,
                usWinAscent=asc, usWinDescent=-desc, sxHeight=to_px(getattr(os2, "sxHeight", 0) or 0) * U,
                sCapHeight=to_px(getattr(os2, "sCapHeight", 0) or 0) * U, fsType=0)
    fb.setupPost()
    if a.ttf:
        fb.save(a.out + ".ttf")
    fb.font.flavor = "woff2"
    fb.save(a.out + ".woff2")
    print(f"wrote {a.out}.woff2: {len(order)} glyphs, {a.ppem} px/em, upm {upm}")


if __name__ == "__main__":
    main()
