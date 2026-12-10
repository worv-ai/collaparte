// Looping explainers under the movie: what Fermata-hold, Fermata-mask, and Fermata-gate change (2026-12-10).
// Two blocks per card, each on its own time axis shared by every lane in it:
//   train: the demonstration (R reach | grasp, L holds | lifts) and, right under L, the target chunk taken at a frame in the wait;
//   test:  R pauses, L holds and then lifts, and right under L what decides the hold (re-planned chunks or the gate).
(function () {
  const cards = document.querySelectorAll(".fx-card");
  if (!cards.length) return;
  const css = (el, n) => getComputedStyle(el).getPropertyValue(n).trim();
  const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
  const ease = x => x < .5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;
  function mix(a, b, k) {
    const p = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
    try { const A = p(a), B = p(b); return "rgb(" + A.map((v, i) => Math.round(v + (B[i] - v) * k)).join(",") + ")"; } catch (e) { return k > .5 ? b : a; }
  }
  const RED = "#dc2626";
  const XA = 58, XB = 392, H = 13;                       // lanes start after the chips, same x range in both blocks
  // train block: demonstration axis
  const TT = 6, T_HOLD = 1.6, T_CUE = 3.5, F = 2.5, CELL = .25;   // target chunk from frame F: 8 cells, 4 before the cue
  // test block: execution axis
  const TE = 14, E_HOLD = 1.5, E_CUE = 10.6, PAUSE = [2, 10], CHK = 2, STEP = .5;
  const GO = { hold: 11.1, mask: 11.1, gate: 11.4 };
  // both axes are piecewise and share two anchors: the start of the wait (XH) and the cue (XM)
  const XH = XA + .1 * (XB - XA), XM = XA + .6 * (XB - XA);
  const XE = t => { t = clamp(t, 0, TE);
    if (t <= E_HOLD) return XA + t / E_HOLD * (XH - XA);
    if (t <= E_CUE) return XH + (t - E_HOLD) / (E_CUE - E_HOLD) * (XM - XH);
    return XM + (t - E_CUE) / (TE - E_CUE) * (XB - XM); };
  // the train axis is piecewise so that the start of the wait and the cue sit at the same x as in the test block
  const XT = t => { t = clamp(t, 0, TT);
    if (t <= T_HOLD) return XA + t / T_HOLD * (XH - XA);
    if (t <= T_CUE) return XH + (t - T_HOLD) / (T_CUE - T_HOLD) * (XM - XH);
    return XM + (t - T_CUE) / (TT - T_CUE) * (XB - XM); };
  const Y = { tTitle: 9, tR: 14, tL: 30, tC: 46, div: 66, eTitle: 79, eR: 84, eL: 100, eC: 116, note: 146 };
  const LOOP = 10, TRAIN = 1.6, SWEEP = 6.8;

  function draw(card, now) {
    const kind = card.dataset.kind, svg = card.querySelector("svg");
    const C = { acc: css(card, "--accent"), base: css(card, "--base"), fg: css(card, "--fg"), muted: css(card, "--muted"),
      soft: css(card, "--fm-soft"), rbar: css(card, "--fm-r"), track: css(card, "--fm-track") };
    const t = (now / 1000) % LOOP;
    const k = ease(clamp((t - .3) / TRAIN));
    const ph = clamp((t - TRAIN - .4) / SWEEP) * TE;
    const o = [];
    const el = (tag, a, text) => { let s = "<" + tag; for (const n in a) s += " " + n + '="' + a[n] + '"'; o.push(text == null ? s + "/>" : s + ">" + text + "</" + tag + ">"); };
    const txt = (x, y, s, fill, anchor = "start", size = 10, w = 400) => el("text", { x, y, "text-anchor": anchor, "font-size": size, "font-weight": w, fill }, s);
    const chip = (y, s, fill) => { el("rect", { x: 36, y, width: 15, height: H, rx: 3, fill }); txt(43.5, y + 9.8, s, "#fff", "middle", 9, 400); };
    const bar = (X, y, a, b, fill, label, tc, op = 1) => {
      if (b <= a) return;
      el("rect", { x: X(a) + .5, y, width: Math.max(0, X(b) - X(a) - 1), height: H, rx: 3, fill, opacity: op });
      if (label && X(b) - X(a) > label.length * 5.8 + 8) txt((X(a) + X(b)) / 2, y + 9.6, label, tc || "#fff", "middle", 10, 400);
    };
    o.push(`<defs><pattern id="fxH-${kind}" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="5" height="5" fill="${C.track}"/><rect width="1.8" height="5" fill="${C.base}" opacity=".55"/></pattern></defs>`);

    // ---------- train
    txt(4, Y.tTitle + 4, "train", C.muted, "start", 9.5, 400);
    chip(Y.tR, "R", C.rbar); chip(Y.tL, "L", C.acc);
    bar(XT, Y.tR, 0, T_CUE, C.track, "reach", C.muted);
    bar(XT, Y.tR, T_CUE, TT, C.rbar, "grasp");
    bar(XT, Y.tL, 0, T_HOLD, C.track, "", C.muted);
    bar(XT, Y.tL, T_HOLD, T_CUE, C.soft, "holds", C.acc);
    bar(XT, Y.tL, T_CUE, TT, C.acc, "lifts");
    // the target chunk of frame F, on the same axis as L
    const CW = (XB - XM) / (TT - T_CUE) * CELL;          // cell width on the lift side of the axis
    const cx = i => XM + (i - 4) * CW, cw = CW - 1.5;     // 4 cells before the cue, 4 after
    for (let i = 0; i < 4; i++) el("rect", { x: cx(i) + .75, y: Y.tC, width: cw, height: H, rx: 2, fill: C.soft });
    const lx0 = cx(4) + .75, lx1 = cx(7) + .75 + cw;
    if (kind === "hold") {
      for (let i = 4; i < 8; i++) el("rect", { x: cx(i) + .75, y: Y.tC, width: cw, height: H, rx: 2, fill: RED, opacity: 1 - k });
      if (k > 0) el("rect", { x: lx0, y: Y.tC, width: (lx1 - lx0) * k, height: H, rx: 2, fill: C.soft, stroke: C.acc, "stroke-width": 1.2 });
    } else if (kind === "mask") {
      for (let i = 4; i < 8; i++) {
        el("rect", { x: cx(i) + .75, y: Y.tC, width: cw, height: H, rx: 2, fill: RED, opacity: 1 - k });
        el("rect", { x: cx(i) + 1.25, y: Y.tC + .5, width: cw - 1, height: H - 1, rx: 2, fill: "none", stroke: C.base, "stroke-width": 1, "stroke-dasharray": "2.5 2", opacity: k });
      }
    } else for (let i = 4; i < 8; i++) el("rect", { x: cx(i) + .75, y: Y.tC, width: cw, height: H, rx: 2, fill: RED });
    txt(cx(0) - 4, Y.tC + 9.6, "target", C.muted, "end", 10, 400);
    const tag = kind === "hold" ? (k > .5 ? "held pose" : "lift") : kind === "mask" ? (k > .5 ? "no loss" : "lift") : "unchanged";
    txt(lx1 + 5, Y.tC + 9.6, tag, kind === "gate" ? C.muted : k > .5 ? C.acc : RED, "start", 10, 400);
    el("line", { x1: XT(T_CUE), y1: Y.tR - 3, x2: XT(T_CUE), y2: Y.tC + H + 3, stroke: C.fg, "stroke-width": .9, "stroke-dasharray": "2.5 2.5" });

    el("line", { x1: 4, y1: Y.div, x2: XB, y2: Y.div, stroke: C.track, "stroke-width": 1 });

    // ---------- test: R pauses
    txt(4, Y.eTitle + 4, "test", C.muted, "start", 9.5, 400);
    chip(Y.eR, "R", C.rbar); chip(Y.eL, "L", C.acc);
    const lit = (a, b) => [Math.min(b, Math.max(a, ph)), b];
    const run = (y, a, b, fill, label, tc) => { bar(XE, y, a, b, fill, label, tc, .3); const e = Math.min(b, ph); if (e > a) bar(XE, y, a, e, fill, ""); if (label && XE(b) - XE(a) > label.length * 5.8 + 8) txt((XE(a) + XE(b)) / 2, y + 9.6, label, tc || "#fff", "middle", 10, 400); };
    run(Y.eR, 0, PAUSE[0], C.track, "", C.muted);
    run(Y.eR, PAUSE[0], PAUSE[1], `url(#fxH-${kind})`, "paused", C.fg);
    run(Y.eR, PAUSE[1], E_CUE, C.track, "", C.muted);
    run(Y.eR, E_CUE, TE, C.rbar, "grasp");
    const go = GO[kind];
    run(Y.eL, 0, E_HOLD, C.track, "", C.muted);
    run(Y.eL, E_HOLD, go, C.soft, "holds", C.acc);
    run(Y.eL, go, TE, C.acc, "lifts");
    // right under L: what holds it
    if (kind === "gate") {
      txt(XA - 4, Y.eC + 9.6, "gate", C.muted, "end", 10, 400);
      run(Y.eC, E_HOLD, go, C.acc, "wait");
      run(Y.eC, go, TE, C.track, "", C.muted);
    } else {
      txt(XA - 4, Y.eC + 9.6, "chunks", C.muted, "end", 10, 400);
      for (let a = 0; a < E_HOLD; a += CHK) if (a <= ph) el("rect", { x: XE(a) + .5, y: Y.eC + 2, width: Math.max(0, XE(Math.min(E_HOLD, a + CHK)) - XE(a) - 1), height: H - 4, rx: 2, fill: C.base });
      const end = Math.min(ph, go);
      for (let a = E_HOLD; a < end; a += STEP) el("rect", { x: XE(a) + .5, y: Y.eC + 2, width: Math.max(0, XE(Math.min(end, a + STEP)) - XE(a) - 1), height: H - 4, rx: 1.5, fill: C.acc });
      if (ph > E_HOLD && ph < go) el("rect", { x: XE(ph), y: Y.eC + 2, width: XE(ph + CHK) - XE(ph), height: H - 4, rx: 2, fill: "none", stroke: C.base, "stroke-width": .9, "stroke-dasharray": "2.5 2" });
      for (let a = go; a < TE; a += CHK) if (a <= ph) el("rect", { x: XE(a) + .5, y: Y.eC + 2, width: Math.max(0, XE(Math.min(TE, a + CHK)) - XE(a) - 1), height: H - 4, rx: 2, fill: C.acc });
    }
    el("line", { x1: XE(E_CUE), y1: Y.eR - 3, x2: XE(E_CUE), y2: Y.eC + H + 3, stroke: C.fg, "stroke-width": .9, "stroke-dasharray": "2.5 2.5" });
    txt(XE(E_CUE) + 4, Y.eR - 4, "cue", C.fg, "start", 10, 400);
    if (ph > 0 && ph < TE) el("line", { x1: XE(ph), y1: Y.eR - 4, x2: XE(ph), y2: Y.eC + H + 2, stroke: C.fg, "stroke-width": 1.3 });

    let note;
    if (ph <= 0) note = kind === "hold" ? "Training: the lift in the target becomes the held pose" : kind === "mask" ? "Training: the lift in the target gets no loss" : "Training: the targets stay as they are";
    else if (ph < E_HOLD) note = "Before the wait, full chunks run";
    else if (ph < go) note = kind === "gate" ? "The gate predicts a wait and holds the arm" : "The prediction holds: run its first actions, predict again";
    else note = kind === "gate" ? "After the cue, the gate releases the arm" : "After the cue, the prediction moves: run it in full";
    txt(4, Y.note, note, C.muted, "start", 10.5, 400);
    svg.innerHTML = o.join("");
  }

  let raf = 0, visible = false;
  const tick = now => { cards.forEach(c => draw(c, now)); raf = visible ? requestAnimationFrame(tick) : 0; };
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { cards.forEach(c => draw(c, (TRAIN + .4 + SWEEP * .6) * 1000)); return; }
  const box = cards[0].closest(".fx");
  if ("IntersectionObserver" in window) new IntersectionObserver(es => es.forEach(e => { visible = e.isIntersecting; if (visible && !raf) raf = requestAnimationFrame(tick); }), { threshold: .2 }).observe(box);
  else { visible = true; raf = requestAnimationFrame(tick); }
  cards.forEach(c => draw(c, 0));
})();
