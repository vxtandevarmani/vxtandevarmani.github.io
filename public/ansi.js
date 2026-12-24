// ANSI/CP437 renderer for <pre class="ansi">
//  - data-src="x.ans"  -> fetched as raw bytes, decoded as CP437 (or UTF-8 if *.utf8.ans);
//                         *.ans.gz is unzipped first
//  - data-src-night    -> another file for night (the engravings: ink by day, silver by night)
//  - data-lazy         -> fetched only once it is shown and near the screen
//  - inline text       -> escapes written as \e[  ^[[  \x1b[  \033[
//  - data-cols         -> width in characters (otherwise the SAUCE record's, or 80)
//  - data-max          -> largest cell width in px (default 8, the classic 80 columns at 640px)
// supports SGR (16 colours, bold = bright fg, blink = bright bg / iCE, reverse, 90-97/100-107,
// 38;5/48;5 for the first 16), cursor moves (A B C D H f s u), \r \n \t, SAUCE, EOF (^Z).
// Colours come from the page's palette (--a0 .. --a15), which changes between day and night.
// Art made only of blocks (█ ▀ ▄ and spaces: two square pixels to a cell) is drawn on a
// canvas, one pixel per half cell, and scaled by a whole number so it stays sharp, with its
// characters in an invisible layer on top so it can still be selected and copied; anything
// with text in it is laid out as styled spans instead.
(() => {
  "use strict";
  const HI = "ÇüéâäàåçêëèïîìÄÅÉæÆôöòûùÿÖÜ¢£¥₧ƒáíóúñÑªº¿⌐¬½¼¡«»░▒▓│┤╡╢╖╕╣║╗╝╜╛┐└┴┬├─┼╞╟╚╔╩╦╠═╬╧╨╤╥╙╘╒╓╫╪┘┌█▄▌▐▀αßΓπΣσµτΦΘΩδ∞φε∩≡±≥≤⌠⌡÷≈°∙·√ⁿ²■ ";
  const cp437 = (bytes) => {
    let s = "";
    for (const b of bytes) s += b < 128 ? String.fromCharCode(b) : HI[b - 128];
    return s;
  };

  function parse(text, cols) {
    const rows = [];
    let x = 0, y = 0, sx = 0, sy = 0;
    let fg = 7, bg = -1, bold = false, blink = false, rev = false;   // bg -1 = paper (transparent)
    const put = (ch) => {
      if (x >= cols) { x = 0; y++; }
      const row = rows[y] || (rows[y] = []);
      let f = bold && fg < 8 ? fg + 8 : fg;
      let b = blink && bg >= 0 && bg < 8 ? bg + 8 : bg;
      if (rev) [f, b] = [b < 0 ? 0 : b, f];
      row[x++] = [ch, f, b];
    };
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (c === "\x1a") break;
      if (c === "\x1b" && text[i + 1] === "[") {
        let j = i + 2, p = "";
        while (j < text.length && !/[@-~]/.test(text[j])) p += text[j++];
        const cmd = text[j]; i = j;
        const a = p.replace(/^\?/, "").split(";").map((v) => (v === "" ? NaN : +v));
        const n = isNaN(a[0]) ? 1 : a[0];
        switch (cmd) {
          case "m":
            for (let k = 0; k < a.length; k++) {
              const v = isNaN(a[k]) ? 0 : a[k];
              if (v === 0) { fg = 7; bg = -1; bold = blink = rev = false; }
              else if (v === 1) bold = true;
              else if (v === 22) bold = false;
              else if (v === 5 || v === 6) blink = true;
              else if (v === 25) blink = false;
              else if (v === 7) rev = true;
              else if (v === 27) rev = false;
              else if (v >= 30 && v <= 37) fg = v - 30;
              else if (v === 39) fg = 7;
              else if (v >= 40 && v <= 47) bg = v - 40;
              else if (v === 49) bg = -1;
              else if (v >= 90 && v <= 97) fg = v - 82;
              else if (v >= 100 && v <= 107) bg = v - 92;
              else if ((v === 38 || v === 48) && a[k + 1] === 5) {
                const idx = a[k + 2]; k += 2;
                if (idx < 16) v === 38 ? (fg = idx) : (bg = idx);
              }
            }
            break;
          case "C": x += n; break;
          case "D": x = Math.max(0, x - n); break;
          case "A": y = Math.max(0, y - n); break;
          case "B": y += n; break;
          case "H": case "f": y = (isNaN(a[0]) ? 1 : a[0]) - 1; x = (isNaN(a[1]) ? 1 : a[1]) - 1; break;
          case "s": sx = x; sy = y; break;
          case "u": x = sx; y = sy; break;
        }
        continue;
      }
      if (c === "\r") { x = 0; continue; }
      if (c === "\n") { x = 0; y++; continue; }
      if (c === "\t") { x = (x + 8) & ~7; continue; }
      put(c);
    }
    // drop empty rows at the end
    let last = rows.length;
    while (last > 0 && !(rows[last - 1] || []).some((c) => c && (c[0] !== " " || c[2] >= 0))) last--;
    rows.length = last;
    return rows;
  }

  // ── pixel art: a canvas ──────────────────────────────────────────────────────────────
  const PIX = { " ": 1, "█": 1, "▀": 1, "▄": 1 };
  const isPixelArt = (rows) => rows.every((r) => !r || r.every((c) => !c || PIX[c[0]]));

  // the palette as [r, g, b]: #rgb / #rrggbb read directly, anything else through a canvas
  let probe;
  function rgb(css) {
    let m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(css);
    if (m) {
      const h = m[1].length === 3 ? m[1].replace(/./g, "$&$&") : m[1];
      return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
    }
    probe = probe || document.createElement("canvas").getContext("2d", { willReadFrequently: true });
    probe.clearRect(0, 0, 1, 1);
    probe.fillStyle = "#000";
    probe.fillStyle = css || "#000";
    probe.fillRect(0, 0, 1, 1);
    return [...probe.getImageData(0, 0, 1, 1).data.slice(0, 3)];
  }
  function palette() {
    const cs = getComputedStyle(document.documentElement), pal = [];
    for (let k = 0; k < 16; k++) pal.push(rgb(cs.getPropertyValue("--a" + k).trim()));
    return pal;
  }

  function paint(el) {
    const { rows, cols, canvas } = el._ansi;
    const pal = palette();
    const H = rows.length * 2;
    canvas.width = cols; canvas.height = H;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(cols, H);
    const d = img.data;
    const set = (x, y, k) => {
      if (k < 0) return;                                  // paper shows through
      const o = (y * cols + x) * 4, c = pal[k];
      d[o] = c[0]; d[o + 1] = c[1]; d[o + 2] = c[2]; d[o + 3] = 255;
    };
    rows.forEach((row, y) => {
      (row || []).forEach((c, x) => {
        if (!c || x >= cols) return;
        const [ch, f, b] = c;
        const top = ch === "█" || ch === "▀" ? f : b, bot = ch === "█" || ch === "▄" ? f : b;
        set(x, 2 * y, top); set(x, 2 * y + 1, bot);
      });
    });
    ctx.putImageData(img, 0, 0);
  }

  // ── anything else: spans ─────────────────────────────────────────────────────────────
  const esc = (s) => s.replace(/[&<>]/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[m]));
  const BLK = { "█": "kf", "▀": "ku", "▄": "kl", "▌": "kL", "▐": "kR", "░": "s1", "▒": "s2", "▓": "s3" };

  function toHTML(rows) {
    let out = "";
    for (let y = 0; y < rows.length; y++) {
      const row = rows[y] || [];
      let end = row.length;
      while (end > 0 && (!row[end - 1] || (row[end - 1][0] === " " && row[end - 1][2] < 0))) end--;
      let line = "", run = "", key = null;
      const flush = () => {
        if (!run) return;
        const [f, b, k] = key.split(",");
        const cls = ["f" + f, b !== "-1" ? "b" + b : "", k].filter(Boolean).join(" ");
        line += `<span class="${cls}" style="--n:${[...run].length}">${esc(run)}</span>`;
        run = "";
      };
      for (let x = 0; x < end; x++) {
        const cell = row[x] || [" ", 7, -1];
        const k = cell[1] + "," + cell[2] + "," + (BLK[cell[0]] || (cell[0] === " " ? "sp" : ""));
        if (k !== key) { flush(); key = k; }
        run += cell[0];
      }
      flush();
      out += `<span class="r">${line}</span>`;
    }
    return out;
  }

  // SAUCE record (last 128 bytes): TInfo1 at offset 96 holds the width, the title at 7
  function sauce(buf) {
    if (buf.length < 128) return {};
    const o = buf.length - 128;
    if (String.fromCharCode(...buf.subarray(o, o + 5)) !== "SAUCE") return {};
    const title = cp437(buf.subarray(o + 7, o + 42)).trim();
    return { title, cols: buf[o + 94] === 1 ? buf[o + 96] | (buf[o + 97] << 8) : 0 };
  }

  // whole-pixel cells: as wide as the column allows, at most data-max (8px by default). Art
  // wider than the column at a pixel a cell is scaled down to fit (not quite sharp, but whole)
  function fit(el) {
    const cols = +el.dataset.w || 80;
    const avail = el.parentElement.clientWidth || 640;
    const cw = Math.max(1, Math.min(+el.dataset.max || 8, Math.floor(avail / cols)));
    el.style.setProperty("--cw", cw + "px");
    const a = el._ansi;
    if (a && a.canvas) {
      const squeeze = cols * cw > avail;
      el.style.width = squeeze ? "100%" : "";
      a.canvas.style.width = squeeze ? "100%" : cols * cw + "px";
      a.canvas.style.height = squeeze ? "auto" : a.rows.length * 2 * cw + "px";
      // the characters over the pixels, set at Unifont's own 16px (8 x 16 cells, whose
      // highlights tile exactly; at a few px they round up and overlap) and scaled to the cells
      a.text.style.transform = `scale(${(squeeze ? avail / cols : cw) / 8})`;
    }
  }

  const night = () => {
    const t = document.documentElement.dataset.theme;
    return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  };
  const source = (el) => (el.dataset.srcNight && night() ? el.dataset.srcNight : el.dataset.src);
  const files = new Map();                               // url -> bytes, so day and night swap without fetching again
  async function load(url) {
    if (!files.has(url)) {
      files.set(url, (async () => {
        const res = await fetch(url);
        if (!res.ok) throw new Error(res.status);
        if (/\.gz$/i.test(url)) {
          if (!window.DecompressionStream) throw new Error("no gzip here");
          return new Uint8Array(await new Response(res.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
        }
        return new Uint8Array(await res.arrayBuffer());
      })());
    }
    return files.get(url);
  }

  async function render(el) {
    let cols = +el.dataset.cols || 0, text, title = "";
    if (el.dataset.src) {
      const url = source(el);
      el._url = url;
      try {
        const buf = await load(url);
        if (el._url !== url) return;                     // the theme changed while it was coming
        const s = sauce(buf);
        cols = cols || s.cols || 80;
        title = s.title || "";
        text = /\.utf8\.ans/i.test(url) ? new TextDecoder().decode(buf) : cp437(buf);
      } catch (e) { return; }                            // keep whatever fallback is there
    } else {
      text = el.textContent.replace(/\\e\[|\^\[\[|\\x1b\[|\\033\[/g, "\x1b[").replace(/^\n/, "");
      cols = cols || 80;
    }
    const rows = parse(text, cols);
    el.dataset.w = cols;
    if (isPixelArt(rows)) {
      const canvas = document.createElement("canvas");
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", el.getAttribute("aria-label") || title || "ANSI art");
      const text = document.createElement("div");
      text.className = "ansi-text";
      text.setAttribute("aria-hidden", "true");
      text.textContent = rows.map((r) => Array.from({ length: cols }, (_, x) => (r && r[x] ? r[x][0] : " ")).join("")).join("\n");
      el._ansi = { rows, cols, canvas, text };
      el.replaceChildren(canvas, text);
      el.classList.add("pixels");
      paint(el);
    } else {
      el.innerHTML = toHTML(rows);
    }
    fit(el);
    el.classList.add("ready");
  }

  // lazy ones wait until they are shown and close to the screen
  const io = window.IntersectionObserver && new IntersectionObserver((es) => es.forEach((e) => {
    if (e.isIntersecting) { io.unobserve(e.target); e.target._seen = true; render(e.target); }
  }), { rootMargin: "600px 0px" });
  document.querySelectorAll("pre.ansi").forEach((el) => {
    if (el.hasAttribute("data-lazy") && io) io.observe(el);
    else { el._seen = true; render(el); }
  });
  let t;
  addEventListener("resize", () => {
    clearTimeout(t);
    t = setTimeout(() => document.querySelectorAll("pre.ansi.ready").forEach(fit), 100);
  });
  // day and night have their own palettes: repaint when the paper changes (and pictures with a
  // night of their own swap files)
  const repaint = () => document.querySelectorAll("pre.ansi").forEach((el) => {
    if (el.dataset.srcNight) { if (el._seen && el._url !== source(el)) render(el); }
    else if (el.classList.contains("pixels")) paint(el);
  });
  new MutationObserver(repaint).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", repaint);
})();
