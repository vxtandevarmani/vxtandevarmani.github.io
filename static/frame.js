// the page's furniture:
//  - .pillar  the columns either side of a letter, drawn as pixel art on a canvas. Each is a bouquet:
//             three strands of flowers (roses, forget-me-nots, buttercups) braided together, a spray
//             of blooms on top and the stems tied with a gold ribbon on the bottom rule. The braid is
//             laid out by a seeded random generator, so every letter gets its own and it stays put
//             between visits. Colours come from the ANSI palette (--a0 .. --a15), day or night.
//  - .hexhead the bytes of the name and motto as a hexdump, under the name on the front page
//  - the plates page's [ ansi ] [ engraving ] switches
//  - a [ copy ] button on every box of code
// without it the frames keep their lintels; only the pillars are missing.

const Pillar = (() => {
  "use strict";
  const T = 255;                                   // transparent: the paper shows through

  function rng(seed) {                             // mulberry32
    let a = seed >>> 0 || 1;
    return () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // palette slots: 0 ink 1 oxblood 2 moss 3 brass 4 indigo 5 plum 6 verdigris 7 stone
  //                8 umber 9 rose 10 sage 11 gold 12 cornflower 13 heather 14 seafoam 15 ivory
  const DARKER = { 15: 7, 7: 8, 11: 3, 3: 8, 8: 0, 0: 0, 10: 2, 2: 0, 9: 1, 1: 0, 12: 4, 4: 0, 13: 5, 5: 0, 14: 6, 6: 0 };

  // the picture is painted back to front from items: { z, own, kind, x, y, pts: [dx, dy, colour, ...] }.
  // each casts a shadow one pixel down and to the right on whatever else is already there
  // (another strand, or a lesser kind of thing of its own: a flower on its rope, say)
  const ROPE = 1, LEAF = 2, BLOOM = 3;
  function paint(w, h, items) {
    const n = w * h, px = new Uint8Array(n).fill(T), sh = new Uint8Array(n);
    const own = new Uint8Array(n), kind = new Uint8Array(n), mark = new Int32Array(n);
    items.sort((a, b) => a.z - b.z);
    let id = 0;
    for (const it of items) {
      const p = it.pts, ox = it.x, oy = it.y;
      id++;
      for (let k = 0; k < p.length; k += 3) {
        const x = ox + p[k], y = oy + p[k + 1];
        if (x >= 0 && y >= 0 && x < w && y < h) mark[y * w + x] = id;
      }
      for (let k = 0; k < p.length; k += 3) {
        const x = ox + p[k] + 1, y = oy + p[k + 1] + 1;
        if (x < 0 || y < 0 || x >= w || y >= h) continue;
        const i = y * w + x;
        if (mark[i] === id || px[i] === T || sh[i]) continue;
        if (own[i] !== it.own || kind[i] < it.kind) { px[i] = DARKER[px[i]]; sh[i] = 1; }
      }
      for (let k = 0; k < p.length; k += 3) {
        const x = ox + p[k], y = oy + p[k + 1];
        if (x < 0 || y < 0 || x >= w || y >= h) continue;
        const i = y * w + x;
        px[i] = p[k + 2]; sh[i] = 0; own[i] = it.own; kind[i] = it.kind;
      }
    }
    return px;
  }

  // ── sprites: o ink; 1 dark, 2 the flower's colour, 3 its light; c its heart; g G leaf greens ──
  const FL = {
    rose4: [".oo.", "o32o", "o21o", ".oo."],
    rose5: [".ooo.", "o332o", "o312o", "o211o", ".ooo."],
    rose7: ["..ooo..", ".o332o.", "o32112o", "o21321o", "o22111o", ".o121o.", "..ooo.."],
    rose9: ["...ooo...", "..o3322o.", ".o332112o", "o33211212o", "o32132112o", "o22113121o", ".o2211121o", "..o12211o", "...oooo.."],
    bud: [".oo.", "o32o", "o21o", "gGgg", ".gg."],
    fmn3: [".2.", "2c2", ".1."],
    fmn: ["..o..", ".o2o.", "o2c2o", ".o1o.", "..o.."],
    fmn6: [".oo.oo.", "o22o22o", "o2ccc2o", ".oc1co.", "o2ccc1o", "o21o11o", ".oo.oo."],
    cup3: [".3.", "2c2", ".1."],
    cup: [".o.o.o.", "o3o2o2o", "o32222o", "o22221o", ".o221o.", "..ooo.."],
    cup2: [".o..o.", "o3oo2o", "o3222o", "o2221o", ".o21o.", "..oo.."],
    tulip: [".o.o.o.", "o3o2o1o", "o32221o", "o32211o", ".o221o.", "..ogo..", "...g...", "...g..."],
    lily: ["....o....", "...o3o...", "...o3o...", "oo.o3o.oo", "o33ocoo2o", ".oo3c21o.", "..o2c2o..", ".o21o12o.", "o11o.o11o", ".oo...oo."],
    bow: [
      ".oooo.............oooo.",
      "o4433oo.........oo2221o",
      "o3oo333oo.....oo222oo1o",
      "o3o.oo333o.o.o222oo.o1o",
      "o3o...oo33o4o22oo...o1o",
      "o33o....o34332o....o11o",
      ".o333ooo33433222ooo111o.",
      "..oo33333o332o22111oo..",
      "....ooooo3332oooooo....",
      "........o332122o.......",
      ".......o332o.o221o.....",
      "......o332o...o221o....",
      "......o33o.....o21o....",
      "......o3o.......o1o....",
      ".......o.........o.....",
    ],
    bowS: [".oo...oo.", "o43o.o21o", "o3343221o", ".oo3o2oo.", "..o3o1o..", "..o.o.o.."],
  };
  const SCHEME = {
    red: { o: 0, 1: 1, 2: 9, 3: 15, c: 11, g: 2, G: 10 },
    blue: { o: 0, 1: 4, 2: 12, 3: 15, c: 11, g: 2, G: 10 },
    gold: { o: 0, 1: 3, 2: 11, 3: 15, c: 8, g: 2, G: 10 },
    plum: { o: 0, 1: 5, 2: 13, 3: 15, c: 11, g: 2, G: 10 },
    white: { o: 0, 1: 7, 2: 15, 3: 15, c: 11, g: 2, G: 10 },
    ribbon: { o: 0, 1: 8, 2: 3, 3: 11, 4: 15, g: 2, G: 10 },
  };
  for (const k of ["red", "blue", "gold", "plum", "white"]) {   // the far side of the braid: in shade
    const s = SCHEME[k];
    SCHEME[k + "-far"] = { o: 0, 1: s[1], 2: s[1], 3: s[2], c: s.c, g: 0, G: 2 };
  }
  const cache = new Map();
  function spr(name, scheme) {                     // -> { w, h, pts }
    const key = name + "/" + scheme;
    let s = cache.get(key);
    if (!s) {
      const rows = FL[name], leg = SCHEME[scheme], pts = [];
      rows.forEach((r, y) => [...r].forEach((c, x) => { if (leg[c] !== undefined) pts.push(x, y, leg[c]); }));
      s = { w: Math.max(...rows.map((r) => r.length)), h: rows.length, pts };
      cache.set(key, s);
    }
    return s;
  }

  // a leaf at any angle, lit from the top left (cached by its rounded measurements)
  function leaf(ang, len, wid, far) {
    const a = Math.round(ang * 18 / Math.PI), l = Math.round(len * 2), wd = Math.round(wid * 4);
    const key = `leaf/${a}/${l}/${wd}/${far ? 1 : 0}`;
    let pts = cache.get(key);
    if (pts) return pts;
    ang = a * Math.PI / 18; len = l / 2; wid = wd / 4;
    const dx = Math.cos(ang), dy = Math.sin(ang), R = Math.ceil(len + wid + 1);
    const at = (x, y) => {
      const u = (x * dx + y * dy) / len, v = -x * dy + y * dx;
      if (u < 0.1 || u > 1.02) return null;
      const half = wid * Math.pow(Math.sin(Math.PI * Math.pow(u, 0.85)), 0.7);
      return Math.abs(v) <= half ? v : null;
    };
    pts = [];
    for (let y = -R; y <= R; y++) for (let x = -R; x <= R; x++) {
      const v = at(x, y);
      if (v === null) continue;
      const edge = at(x + 1, y) === null || at(x - 1, y) === null || at(x, y + 1) === null || at(x, y - 1) === null;
      const lit = (v >= 0 ? 1 : -1) * (dy * 0.6 - dx * 0.8) > 0;
      const c = far ? (edge && !lit ? 0 : 2) : edge ? (lit ? 2 : 0) : Math.abs(v) < 0.5 ? 2 : lit ? 10 : 2;
      pts.push(x, y, c);
    }
    cache.set(key, pts);
    return pts;
  }

  // the three strands, and what each is made of
  const STRANDS = [
    { scheme: "red", wide: (r) => (r < 0.62 ? "rose7" : r < 0.8 ? "rose9" : r < 0.92 ? "rose5" : "bud"), slim: () => "rose4" },
    { scheme: "blue", wide: (r) => (r < 0.7 ? "fmn6" : "fmn"), slim: () => "fmn3" },
    { scheme: "gold", wide: (r) => (r < 0.55 ? "cup" : r < 0.88 ? "cup2" : "bud"), slim: () => "cup3" },
  ];

  // o: { w, h (in pixels), side: "l" | "r", seed, cap, base (the heights of the top and bottom bands) }
  function draw(o) {
    const w = o.w, h = o.h, slim = w < 24, cx = w / 2, dir = o.side === "r" ? -1 : 1;
    const tie = h - o.base + Math.round(o.base * 11 / 24);   // the ribbon sits on the bottom rule
    const top = Math.max(0, o.cap - 4), bot = tie;            // the braid, from under the spray down to the ribbon
    const A = slim ? 1.8 : 9, P = slim ? 26 : 64, thick = slim ? 2 : 3;
    const items = [];
    const add = (z, own, kind, x, y, pts) => items.push({ z, own, kind, x, y, pts });
    const put = (z, own, name, scheme, x, y) => {             // a sprite centred on x, y
      const s = spr(name, scheme);
      add(z, own, BLOOM, Math.round(x) - (s.w >> 1), Math.round(y) - (s.h >> 1), s.pts);
    };

    // the braid: strand k lies at x = A sin(t + 2πk/3) and goes over or under as sin(2(t + 2πk/3)).
    // each has its own random numbers, counted from the ribbon up, so a taller page only adds to the top
    for (let k = 0; k < 3; k++) {
      const st = STRANDS[k], ph = (2 * Math.PI * k) / 3, rnd = rng(o.seed * 7 + k + 1);
      const at = (y) => {
        const yb = bot - y, g = Math.min(1, yb / 30), amp = A * (0.32 + 0.68 * g * g * (3 - 2 * g));
        const t = (2 * Math.PI * yb) / P + ph;
        return cx + dir * amp * Math.sin(t);
      };
      const depth = (y) => Math.sin(2 * ((2 * Math.PI * (bot - y)) / P + ph));
      let s = 0, nextLeaf = rnd() * 3, nextBloom = 1 + rnd() * 3, side = rnd() < 0.5 ? 1 : -1;
      for (let y = bot; y >= top; y--) {
        const x = at(y), z = depth(y), slope = (at(y - 1) - at(y + 1)) / 2;
        s += Math.hypot(slope, 1);
        const far = z < -0.4;
        // the rope of stems: one slice per row, lit on its left
        const n = Math.max(thick, Math.round(thick * Math.hypot(1, slope))), pts = [];
        for (let j = 0; j < n; j++) {
          let c = 0;
          if (slim) c = j === 0 ? 10 : 2;
          else if (j > 0 && j < n - 1) c = j <= (n - 2) * 0.6 && (j + y + k * 2) % 4 ? 10 : 2;
          if (far && c) c = c === 10 ? 2 : 0;
          pts.push(j, 0, c);
        }
        add(z, k, ROPE, Math.round(x - n / 2), y, pts);
        // leaves off its sides
        if (s >= nextLeaf) {
          nextLeaf = s + (slim ? 3 : 4.5) + rnd() * 3;
          side = -side;
          const ang = Math.atan2(-1, slope) + side * (1.15 + rnd() * 0.45);
          const len = slim ? 2.2 + rnd() * 0.6 : 4.2 + rnd() * 2.6, wid = slim ? 1 : 1.6 + rnd() * 0.7;
          const lp = leaf(ang, len, wid, far);
          add(z - 0.02, k, LEAF, Math.round(x + Math.cos(ang) * (n / 2 - 0.5)), Math.round(y + Math.sin(ang) * 1.2), lp);
        }
        // and flowers all along it
        if (s >= nextBloom) {
          nextBloom = s + (slim ? 2.6 : 3.7) + rnd() * 0.7;
          const name = slim ? st.slim(rnd()) : st.wide(rnd());
          put(z + 0.03, k, name, st.scheme + (far ? "-far" : ""), x, y);
        }
      }
    }

    // the spray on top: leaves fanning out behind a heap of blooms
    const rnd = rng(o.seed * 7 + 9);
    const sy = o.cap - 24;                                     // the spray is drawn for a band 24 pixels tall
    if (slim) {
      for (const a of [-150, -30, -95]) add(2, 9, LEAF, Math.round(cx), sy + 19, leaf(a * Math.PI / 180, 4, 1.2, false));
      put(2.1, 9, "fmn3", "blue", cx - 2, sy + 16); put(2.1, 9, "cup3", "gold", cx + 2, sy + 15); put(2.2, 9, "rose4", "red", cx, sy + 19);
      put(2.1, 9, "bud", "red", cx, sy + 12);
    } else {
      // leaves fanning out behind, stems for the tall ones, then the blooms from the back of the heap forward
      for (const a of [-176, -160, -142, -122, -100, -80, -58, -38, -20, -4, 166, 14]) {
        const r = a * Math.PI / 180;
        add(2, 9, LEAF, Math.round(cx + Math.cos(r) * 4), Math.round(sy + 17 + Math.sin(r) * 4), leaf(r, 11 + rnd() * 5, 2.4 + rnd() * 0.6, false));
      }
      const one = (...xs) => xs[Math.floor(rnd() * xs.length)];
      const heap = [
        [-5, 4, one("tulip/red", "tulip/plum")], [5, 3, one("tulip/plum", "tulip/red")], [0, 3, "lily/white"],
        [-11, 7, one("bud/red", "bud/plum")], [11, 6, one("bud/plum", "bud/red")],
        [-14, 11, one("fmn6/blue", "cup/gold")], [14, 11, one("fmn6/blue", "cup/gold")], [-8, 10, "rose7/red"], [8, 10, "rose7/red"],
        [0, 9, one("cup/gold", "fmn6/blue")],
        [-16, 16, one("cup/gold", "fmn6/blue")], [16, 16, one("fmn6/blue", "cup/gold")],
        [-10, 15, one("rose7/red", "fmn6/blue")], [10, 15, one("fmn6/blue", "rose7/red")],
        [-5, 18, "fmn/blue"], [5, 18, "fmn/blue"], [0, 14, "rose9/red"],
      ];
      const stems = [];
      for (const [dx, y] of heap.slice(0, 5)) {
        const x0 = cx + dir * dx, y0 = sy + y + 3, x1 = cx, y1 = sy + 17, n = Math.max(1, y1 - y0);
        for (let i = 0; i <= n; i++) stems.push(Math.round(x0 + (x1 - x0) * i / n), y0 + i, i % 3 ? 2 : 10);
      }
      add(2.05, 9, ROPE, 0, 0, stems);
      heap.forEach(([dx, y, what], i) => {
        const [name, scheme] = what.split("/");
        put(2.1 + i * 0.01, 9, name, scheme, cx + dir * dx, sy + y);
      });
    }

    // the foot: the stems below the ribbon, the ribbon round them, and its bow
    const stems = [], spread = slim ? [-1, 0, 1] : [-3, -1.5, 0, 1.5, 3];
    for (const off of spread) {
      for (let y = tie + 2; y < h - 1; y++) {
        const t = (y - tie - 2) / Math.max(1, h - tie - 4);
        stems.push(Math.round(cx - 0.5 + off * (1 + 0.8 * t)), y, off < 0 ? 10 : 2);
      }
      stems.push(Math.round(cx - 0.5 + off * 1.8), h - 1, 0);
    }
    add(3, 9, ROPE, 0, 0, stems);
    const wrap = [], ww = slim ? 2 : 6, x0 = Math.round(cx) - ww, x1 = Math.round(cx) + ww - 1;
    for (let y = tie - 1; y <= tie + 2; y++) for (let x = x0; x <= x1; x++) {
      const edge = x === x0 || x === x1 || y === tie - 1 || y === tie + 2, lit = x < cx + ww / 3;
      wrap.push(x, y, edge ? 0 : y === tie ? (lit ? 15 : 11) : lit ? 11 : 3);
    }
    add(3.1, 9, BLOOM, 0, 0, wrap);
    if (slim) put(3.2, 9, "bowS", "ribbon", cx, tie + 1);
    else put(3.2, 9, "bow", "ribbon", cx, tie + 2);

    return paint(w, h, items);
  }

  return { draw };
})();

if (typeof module === "object" && module.exports) module.exports = Pillar;
else (() => {
  "use strict";

  // ── pillars ─────────────────────────────────────────────────────
  const S = 2;                                     // screen pixels to a pixel of the pillars
  const hash = (s) => { let h = 2166136261; for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619); return h >>> 0; };
  function palette() {
    const cs = getComputedStyle(document.documentElement), pal = [];
    for (let k = 0; k < 16; k++) {
      const m = /^#?([0-9a-f]{6})$/i.exec(cs.getPropertyValue("--a" + k).trim());
      const v = m ? parseInt(m[1], 16) : 0;
      pal.push([v >> 16, (v >> 8) & 255, v & 255]);
    }
    return pal;
  }
  function show(el) {
    const p = el._pillar;
    if (!p) return;
    const pal = palette(), cv = p.canvas;
    cv.width = p.w; cv.height = p.h;
    const ctx = cv.getContext("2d"), img = ctx.createImageData(p.w, p.h), d = img.data;
    for (let i = 0; i < p.px.length; i++) {
      const k = p.px[i];
      if (k === 255) continue;
      const c = pal[k];
      d[4 * i] = c[0]; d[4 * i + 1] = c[1]; d[4 * i + 2] = c[2]; d[4 * i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
  function build(el) {
    const w = Math.round(el.clientWidth / S), h = Math.min(16000, Math.ceil(el.clientHeight / S));
    const fr = el.parentElement, first = fr.firstElementChild, last = fr.lastElementChild;
    if (!w || !h || !first || !last) return;
    const cap = Math.round(first.offsetHeight / S), base = Math.round(last.offsetHeight / S);
    const key = [w, h, cap, base].join();
    if (el.dataset.k === key) return;
    el.dataset.k = key;
    const side = el.classList.contains("pr") ? "r" : "l";
    const px = Pillar.draw({ w, h, side, seed: hash(location.pathname + side), cap, base });
    let cv = el.querySelector("canvas");
    if (!cv) { cv = document.createElement("canvas"); el.append(cv); }
    cv.style.width = w * S + "px"; cv.style.height = h * S + "px";
    el._pillar = { w, h, px, canvas: cv };
    show(el);
  }
  const pillars = document.querySelectorAll(".pillar");
  pillars.forEach(build);
  if (window.ResizeObserver) {
    const ro = new ResizeObserver((es) => es.forEach((e) => build(e.target)));
    pillars.forEach((el) => ro.observe(el));
  }
  // day and night have their own palettes
  const repaint = () => pillars.forEach(show);
  new MutationObserver(repaint).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", repaint);

  // ── the plates page: each plate as ANSI or as an engraving (the choice is remembered) ──
  let view = "ansi";
  try { view = localStorage.getItem("plate-view") || "ansi"; } catch (e) {}
  document.querySelectorAll(".plate.has-eng").forEach((fig) => {
    const sw = fig.querySelector(".plate-view"), eng = fig.querySelector(".eng");
    if (!sw || !eng) return;
    const set = (v) => {
      fig.classList.toggle("show-eng", v === "eng");
      eng.hidden = v !== "eng";
      sw.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === v)));
    };
    sw.hidden = false;
    sw.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      set(b.dataset.v);
      try { localStorage.setItem("plate-view", b.dataset.v); } catch (e) {}
    });
    set(view);
  });

  // ── the front page's hexdump ─────────────────────────────────────
  function hexdump(el) {
    const bytes = new TextEncoder().encode(el.dataset.text || "");
    const rows = Math.max(+el.dataset.rows || 0, Math.ceil(bytes.length / 16));
    const out = [];
    for (let r = 0; r < rows; r++) {
      let hex = "", asc = "";
      for (let i = 0; i < 16; i++) {
        const k = r * 16 + i, b = k < bytes.length ? bytes[k] : 0;
        hex += b.toString(16).padStart(2, "0") + (i % 2 ? " " : "");
        asc += b >= 32 && b < 127 ? String.fromCharCode(b) : ".";
      }
      out.push((r * 16).toString(16).padStart(8, "0") + ": " + hex + " " + asc);
    }
    el.textContent = out.join("\n");
  }
  document.querySelectorAll(".hexhead").forEach(hexdump);

  // ── code boxes: the language on the left of the lid, a copy button on the right ──
  document.querySelectorAll("pre.z-code, .body pre:not([class])").forEach((pre) => {
    const box = document.createElement("div");
    box.className = "code-box";
    pre.before(box);
    box.append(pre);
    if (pre.dataset.lang) {
      const lang = document.createElement("span");
      lang.className = "lang";
      lang.textContent = pre.dataset.lang;
      box.append(lang);
    }
    const b = document.createElement("button");
    b.type = "button";
    b.className = "copy-code";
    b.textContent = "copy";
    b.setAttribute("aria-label", "copy this code");
    b.addEventListener("click", async () => {
      const code = pre.querySelector("code") || pre;
      const text = code.innerText.replace(/\n$/, "");
      let ok = false;
      try { await navigator.clipboard.writeText(text); ok = true; } catch (e) {}
      if (!ok) {                                   // no clipboard: select it, so ⌘C / ctrl+C works
        const r = document.createRange();
        r.selectNodeContents(code);
        getSelection().removeAllRanges();
        getSelection().addRange(r);
      }
      b.textContent = ok ? "copied" : "now ⌘C";
      clearTimeout(b._t);
      b._t = setTimeout(() => (b.textContent = "copy"), 1600);
    });
    box.append(b);
  });
})();
