#!/usr/bin/env python3
"""Cut GNU Unifont for the web: the characters the site uses, as woff2, into static/fonts/.

Unifont is a bitmap font drawn on a 16-pixel grid, so at 16px (and 32px) every one of its
pixels lands on a screen pixel. The whole font is 12 MB; this keeps Latin, Greek, punctuation,
arrows, maths, box drawing, blocks, shapes, symbols, dingbats and braille (about 40 KB).

Get the full font from https://unifoundry.com/unifont/ (unifont-15.0.01.ttf or later), or from
npm: `npm pack @fontpkg/unifont` and unpack it.

usage: python3 tools/webfonts.py path/to/unifont.ttf      (needs: pip install fonttools brotli)
"""
import os
import sys
from fontTools import subset
from fontTools.ttLib import TTFont

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "static", "fonts", "unifont.woff2")
RANGES = [(0x20, 0x7E), (0xA0, 0x17F), (0x370, 0x3FF), (0x2010, 0x205E), (0x2070, 0x209F), (0x20A0, 0x20BF),
          (0x2100, 0x214F), (0x2190, 0x21FF), (0x2200, 0x22FF), (0x2300, 0x23FF), (0x2500, 0x25FF),
          (0x2600, 0x26FF), (0x2700, 0x27BF), (0x2800, 0x28FF), (0xFFFD, 0xFFFD)]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    opt = subset.Options()
    opt.flavor = "woff2"
    opt.layout_features = []
    opt.name_IDs = ["*"]
    opt.notdef_outline = True
    opt.hinting = False
    font = TTFont(sys.argv[1])
    s = subset.Subsetter(opt)
    s.populate(unicodes=[c for a, b in RANGES for c in range(a, b + 1)])
    s.subset(font)
    font.flavor = "woff2"
    font.save(OUT)
    print(f"{OUT}: {len(font.getGlyphOrder())} glyphs, {os.path.getsize(OUT) // 1024} KB")


if __name__ == "__main__":
    main()
