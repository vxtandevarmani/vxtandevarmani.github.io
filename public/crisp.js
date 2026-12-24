// keeps the pixel lettering sharp. its glyphs are built from square pixels, but centring,
// grid columns and late font swaps can leave a line of text starting at a fractional
// position (x = 329.85px), which smears every 1px stroke. this nudges each piece of
// lettering so its first line starts on a whole device pixel. it only moves things by
// less than a pixel; without it the text is the same, just a little softer.
(() => {
  "use strict";
  const SEL = ".px";

  function firstText(el) {
    const w = document.createTreeWalker(el, NodeFilter.SHOW_TEXT, {
      acceptNode: (n) => (n.data.trim() ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_SKIP),
    });
    return w.nextNode();
  }

  function snap() {
    const d = window.devicePixelRatio || 1;
    const r = document.createRange();
    const moves = [];
    for (const el of document.querySelectorAll(SEL)) {
      if (el.parentElement && el.parentElement.closest(SEL)) continue;   // moves with its parent
      // very big letters are drawn as outlines from an already-rounded box: nudging them
      // would knock them off the grid instead of onto it
      if (parseFloat(getComputedStyle(el).fontSize) * d >= 200) { if (el.style.translate) el.style.translate = ""; continue; }
      const t = firstText(el);
      if (!t) continue;
      r.selectNodeContents(t);
      const q = r.getClientRects()[0];
      if (!q) continue;
      const x = (q.left + scrollX) * d, y = (q.top + scrollY) * d;
      const dx = (Math.round(x) - x) / d, dy = (Math.round(y) - y) / d;
      if (Math.abs(dx) < 0.01 && Math.abs(dy) < 0.01) continue;
      const [ox, oy] = (el.style.translate || "0px 0px").split(" ").map(parseFloat);
      moves.push([el, (ox || 0) + dx, (oy || 0) + dy]);
    }
    for (const [el, x, y] of moves) el.style.translate = `${x.toFixed(3)}px ${y.toFixed(3)}px`;
  }

  let queued = false;
  const later = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; snap(); });
  };
  document.fonts.ready.then(later);
  addEventListener("load", later);
  addEventListener("resize", later);
  // late layout changes (images, fonts) can move things
  const screen = document.querySelector(".sheet") || document.body;
  if (screen && window.ResizeObserver) new ResizeObserver(later).observe(screen);
})();
