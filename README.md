# vxtandevarmani.github.io

A blog of letters set entirely in pixels and ANSI, in the spirit of [tmp.0ut](https://tmpout.sh): cream paper by day and indigo-dyed vellum with gold and silver ink by night, every character in GNU Unifont, letters framed by pillars of braided flowers, the name and titles in a pixel Spencerian hand, and the pictures in 16-colour ANSI, coarse or finely engraved. Static site built with [Zola](https://www.getzola.org) 0.19.2, deployed to GitHub Pages by Actions.

## setup (once)

1. Create a repo named `<your-user>.github.io` and push this folder to `main`.
2. Repo **Settings → Pages → Source: GitHub Actions**.
3. Use Zola **0.19.2** locally (the version the deploy uses; newer Zola changed the config format).

## write

```sh
zola serve                       # live preview at http://127.0.0.1:1111
```

A letter is `content/posts/my-letter.md`:

```toml
+++
title = "my letter"
date = 2026-10-20
description = "one line, shown under the title and in the index"
[taxonomies]
tags = ["pwn"]
[extra]
toc = true               # optional "in this letter" list
+++
```

Push to `main` and it's live in about a minute. The "house style" letter shows every element (headings, notes, code, quotes, tables, footnotes) with the markdown for each.

- `{% note(kind="info") %}…{% end %}` asides: `info` (n.b.), `warn` (mind this), `pwn`
- `---` on its own line prints the ornament
- `art = "clockwork"` under `[extra]` heads the letter with a plate (see below)
- the home page greeting is `content/_index.md`

## plates

The pictures are ANSI art: CP437 half blocks in sixteen colours, two square pixels to a character, 160 columns wide. They live in `static/ans/*.ans` with a SAUCE record, so any ANSI viewer opens them, and `static/ansi.js` draws them on the page in the palette at the end of `static/style.css` (`--a0` … `--a15`, once for day and once for night). Pictures made only of blocks are drawn on a canvas with their characters in an invisible layer on top, so they can be selected (and copied, as blocks) like any other text.

- the gallery is `content/plates.md`: a title and a caption for each plate, in order
- the home page frontispiece is `frontispiece = "bouquet"` in `content/_index.md`
- a letter's headpiece is `art = "orrery"` under `[extra]`
- inside a letter: `{{ ansi(src="ans/rosewindow.ans", max=2, caption="…") }}`, where `max` is the size of a character cell in px (4 fills the page, 2 is half)
- ANSI can be written inline too: `{% ansi(cols=34) %}\e[1;31mhello\e[0m{% end %}`

They are drawn by a program, not by hand. `tools/plates.py` builds each scene, the clockwork, orrery and nave as raymarched 3D (`tools/render.py`), the flowers and the rose window as 2D shapes (`tools/flora.py`), lights it, and `tools/ansi.py` sets it in the palette: a ramp of colours per material, banded dithering, outlines, then two pixels to each character cell.

Every plate is engraved as well, and the engravings are ANSI too. `tools/engravings.py` draws the same scenes at the page's resolution (640 pixels across) and `tools/engrave.py` cuts them as lines: each surface hatched along its own direction, crosshatched where it is dark, outlined, with a wash of colour stippled under the ink, all in the sixteen colours of the palette. By night the engraving is scratchboard, silver lines on the dark, so each comes twice: `static/eng/<name>-day.ans.gz` and `-night.ans.gz`, 640 columns of half blocks (a pixel of the page to each half), gzipped because 640 columns of escapes squeeze to a tenth (`static/ansi.js` unzips them, and swaps day for night). The plates page has an `[ ansi ] [ engraving ]` switch over each plate (`m::plate(file=…, eng=true)` anywhere else; in a letter, `{{ ansi(src="eng/vase-day.ans.gz", night="eng/vase-night.ans.gz", max=1) }}`).

```sh
pip install numpy numba pillow
python3 tools/plates.py                              # every plate, into static/ans/
python3 tools/plates.py orrery --preview /tmp/p      # one, plus day and night PNG previews
python3 tools/engravings.py                          # every engraving, into static/eng/
python3 tools/engravings.py nave --preview /tmp/e    # one, plus a day | night preview
```

## the look

Everything sits on a grid of 8×16 pixel character cells, the way a terminal does.

- **day and night**: follows the reader's system setting; the `[ night ]` button in the corner switches and remembers. Colours are the tokens at the top of `static/style.css` (`--paper`, `--ink`, `--rubric`, `--gold`, …), once for day and once for night.
- **paper**: pixel textures in `static/tex/`, cream laid paper by day and indigo vellum by night, drawn at two screen pixels to a texel. `python3 tools/textures.py` makes them again.
- **frames**: letters and indexes stand between two pillars, each a bouquet: three strands of roses, forget-me-nots and buttercups braided together, a spray of blooms on top, and the stems tied with a gold ribbon on the bottom rule. A double-rule lintel joins them, and the bottom one carries the links. `static/frame.js` draws the pillars as pixel art (two screen pixels to a pixel) in the ANSI palette, as tall as the letter; the braid is laid out by a random generator seeded with the page's address, so every letter has its own, and it stays put. On narrow screens they slim down to a thin cord of flowers.
- **ornaments**: the postmark is a box-drawing stamp; the wax seal, the feed's stamp and the favicon are tiny ANSI pictures (`seal`, `stamp` in `tools/plates.py`); the masthead on the front page sits on a hexdump of the name.

## type

- **GNU Unifont** (everything): a bitmap font on a 16-pixel grid with a glyph for nearly every character, so box drawing and blocks join up. It has no bold or italic: bold is red, italic gets underscores.
- **Spencer Pixel** (the name): Herr Von Muellerhoff redrawn on an 80 px/em pixel grid
- **Roundhand Pixel** (titles, greeting, signature): Pinyon Script on a 40 px/em grid

Unifont is used at 16px only, and the pixel hands at whole multiples of their grid (Roundhand 40px or 80px, Spencer 80px or 160px), so every font pixel lands on a screen pixel. The sheet is centred on a whole pixel, and `static/crisp.js` nudges the big lettering onto whole pixels too. (On screens scaled by a fraction, like 150%, a pixel font can't be perfectly sharp; at 100%, 200% and 300% it is.)

All fonts are self-hosted from `static/fonts/` with their licences (SIL Open Font License). To rebuild them (`pip install fonttools brotli pillow`):

```sh
python3 tools/webfonts.py path/to/unifont-15.0.01.ttf     # see the script for where to get it
python3 tools/pixelfont.py tools/fontsrc/PinyonScript-Regular.ttf static/fonts/roundhand-pixel --family "Roundhand Pixel" --ppem 40 --thr 0.32
python3 tools/pixelfont.py tools/fontsrc/HerrVonMuellerhoff-Regular.ttf static/fonts/spencer-pixel --family "Spencer Pixel" --ppem 80 --thr 0.30 --ascent 58 --descent 6
```

A higher `--thr` makes the pixel strokes thinner, a lower one bolder. `--ascent`/`--descent` set how tall the font's line box is: Spencer's is cut down to its lowercase letters, so selecting the name highlights just the name (`style.css` puts the letters back where the old box had them).

## layout

```
config.toml              title, tagline, github link
content/_index.md        the home page greeting
content/posts/           the letters
content/feed.md          the feed page
content/plates.md        the plates: titles and captions
templates/               zola templates; macros.html has the ornaments
static/style.css         the paper, ink, type, frames and the ANSI palette
static/frame.js          the flower pillars, the plate switches, copy buttons, the front page's hexdump
static/crisp.js          keeps the pixel lettering on whole pixels
static/ansi.js           draws .ans files (and inline ANSI) on the page
static/ans/              the plates, seal and stamp, as .ans files
static/eng/              the plates engraved, as ANSI, day and night (.ans.gz)
static/tex/              the paper and vellum textures
static/fonts/            self-hosted fonts + licences
tools/plates.py          draws the plates
tools/engravings.py      engraves them
tools/engrave.py         pixels -> engraving: hatching, outlines, washes, scratchboard, in the palette
tools/render.py          a small raymarcher for the 3D scenes
tools/flora.py           petals, leaves and stems for the 2D ones
tools/ansi.py            pixels -> ANSI: palette, dithering, half blocks, SAUCE
tools/textures.py        draws the paper and vellum textures
tools/pixelfont.py       turns a script font into a pixel font
tools/webfonts.py        cuts Unifont down to what the site uses
tools/fontsrc/           the original script fonts
```
