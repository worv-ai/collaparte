// Looping explainers in the Method section: what Fermata-hold, Fermata-mask, and Fermata-gate change (trajectory version, 2026-12-10).
// Each card draws the height of the learned arm L over time in two small charts:
//   train: the demo trajectory rises at the cue; the target window crosses the cue, and the remedy changes the rise inside it
//          (hold: the rise becomes the held pose, mask: the rise gets no loss, gate: unchanged);
//   test:  the partner R pauses for long; the policy w/o Fermata (grey dashes) rises before the cue, the remedy (accent) waits.
//          A dot runs along the remedy's curve, and the dotted path ahead of it is the chunk predicted at that moment.
(function () {
  const cards = document.querySelectorAll(".fx-card");
  if (!cards.length) return;
  const css = (el, n) => getComputedStyle(el).getPropertyValue(n).trim();
  const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
  const ease = x => x < .5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;
  const smooth = x => { x = clamp(x); return x * x * (3 - 2 * x); };

  const W = 400, H = 126, LO = 90, HI = 46, AX = 106;
  // train chart
  const TA = 8, TB = 150, TCUE = 92, TRISE = 136, WIN = [62, 128];
  // test chart
  const XA = 186, XB = 392, XP = XA + 30, XC = XA + .7 * (XB - XA), XE = 232, EARLY = 30, LATE = 34;
  const yUp = (x, x0, len) => LO - (LO - HI) * smooth((x - x0) / len);
  const poly = (x0, x1, f, step = 2) => { let d = ""; for (let x = x0; x <= x1 + .01; x += step) d += (d ? " L" : "M") + x.toFixed(1) + " " + f(Math.min(x, x1)).toFixed(1); return d; };
  const LOOP = 10, TRAIN = [.3, 1.9], SWEEP = [2.3, 8.3];

  function draw(card, now) {
    const kind = card.dataset.kind, svg = card.querySelector("svg");
    const C = { acc: css(card, "--accent"), base: css(card, "--base"), fg: css(card, "--fg"), muted: css(card, "--muted"),
      soft: css(card, "--fm-soft"), r: css(card, "--fm-r"), track: css(card, "--fm-track"), line: css(card, "--line") };
    const t = (now / 1000) % LOOP;
    const k = ease(clamp((t - TRAIN[0]) / (TRAIN[1] - TRAIN[0])));
    const u = clamp((t - SWEEP[0]) / (SWEEP[1] - SWEEP[0]));
    const px = XA + u * (XB - XA);
    const testOn = t >= SWEEP[0] - .2;
    const o = [];
    const el = (tag, a, text) => { let s = "<" + tag; for (const n in a) s += " " + n + '="' + a[n] + '"'; o.push(text == null ? s + "/>" : s + ">" + text + "</" + tag + ">"); };
    const txt = (x, y, s, fill, anchor = "start", size = 10.5, w = 400) => el("text", { x, y, "text-anchor": anchor, "font-size": size, "font-weight": w, fill }, s);
    const path = (d, a) => el("path", Object.assign({ d, fill: "none", "stroke-linecap": "round", "stroke-linejoin": "round" }, a));
    o.push(`<defs><pattern id="fxH-${kind}" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="5" height="5" fill="${C.track}"/><rect width="1.6" height="5" fill="${C.base}" opacity=".5"/></pattern>`
      + `<clipPath id="fxC-${kind}"><rect x="0" y="0" width="${(u > 0 ? px : 0).toFixed(1)}" height="${H}"/></clipPath></defs>`);

    // ---------- train
    txt(TA, 12, "train", testOn ? C.muted : C.fg, "start", 10.5, testOn ? 400 : 600);
    el("line", { x1: TA, y1: AX, x2: TB, y2: AX, stroke: C.line });
    el("rect", { x: WIN[0], y: 26, width: WIN[1] - WIN[0], height: AX - 26, rx: 5, fill: C.soft, opacity: .55 });
    txt((WIN[0] + WIN[1]) / 2, 22, "target", C.muted, "middle", 10);
    el("line", { x1: TCUE, y1: 30, x2: TCUE, y2: AX, stroke: C.fg, "stroke-width": .9, "stroke-dasharray": "2.5 2.5" });
    const demo = x => yUp(x, TCUE, TRISE - TCUE);
    if (kind === "hold") {
      path(poly(TA, TB, demo), { stroke: C.base, "stroke-width": 1.6, opacity: .35 });
      path(poly(TA, WIN[1], x => x <= TCUE ? LO : LO + (demo(x) - LO) * (1 - k)), { stroke: k > 0 ? C.acc : C.fg, "stroke-width": 2.4 });
      path(poly(WIN[1], TB, demo), { stroke: C.fg, "stroke-width": 2, opacity: 1 - k * .65 });
    } else if (kind === "mask") {
      path(poly(TA, TCUE, () => LO), { stroke: C.fg, "stroke-width": 2 });
      path(poly(TCUE, TB, demo), { stroke: C.fg, "stroke-width": 2, opacity: 1 - k });
      path(poly(TCUE, TB, demo), { stroke: C.base, "stroke-width": 1.6, "stroke-dasharray": "1.5 3.5", opacity: k });
    } else path(poly(TA, TB, demo), { stroke: C.fg, "stroke-width": 2 });
    const tag = kind === "hold" ? "lift → held pose" : kind === "mask" ? "lift → no loss" : "unchanged";
    txt((WIN[0] + WIN[1]) / 2, AX + 14, tag, kind === "gate" ? C.muted : C.acc, "middle", 10.5, kind === "gate" ? 400 : 600);
    el("path", { d: `M${TB + 10} 66 H${TB + 24} M${TB + 20} 62 L${TB + 24} 66 L${TB + 20} 70`, fill: "none", stroke: C.base, "stroke-width": 1.2, "stroke-linecap": "round" });

    // ---------- test
    txt(XA, 12, "test, long pause", testOn ? C.fg : C.muted, "start", 10.5, testOn ? 600 : 400);
    txt(XA, 26, "R", C.muted, "start", 10);
    el("rect", { x: XA + 12, y: 19, width: XP - XA - 13, height: 8, rx: 2, fill: C.track });
    el("rect", { x: XP, y: 19, width: XC - 6 - XP, height: 8, rx: 2, fill: `url(#fxH-${kind})` });
    el("rect", { x: XC - 5, y: 19, width: 4, height: 8, rx: 1.5, fill: C.track });
    el("rect", { x: XC, y: 19, width: XB - XC, height: 8, rx: 2, fill: C.r });
    if (u > 0 && u < 1) el("rect", { x: px, y: 19, width: XB - px, height: 8, fill: "#fff", opacity: .55 });
    el("line", { x1: XA, y1: AX, x2: XB, y2: AX, stroke: C.line });
    el("line", { x1: XC, y1: 16, x2: XC, y2: AX, stroke: C.fg, "stroke-width": .9, "stroke-dasharray": "2.5 2.5" });
    txt(XC + 4, 40, "cue", C.fg, "start", 10);
    // w/o Fermata the policy rises before the cue, the remedy waits; both drawn up to the moving dot
    const base = x => yUp(x, XE, EARLY), ours = x => yUp(x, XC + 3, LATE);
    o.push(`<g clip-path="url(#fxC-${kind})">`);
    path(poly(XA, XB, base), { stroke: C.base, "stroke-width": 1.6, "stroke-dasharray": "4 3" });
    path(poly(XA, XB, ours), { stroke: C.acc, "stroke-width": 2.4 });
    o.push("</g>");
    if (px > XE + EARLY) txt(XE + EARLY + 4, HI + 15, "w/o Fermata", C.muted, "start", 10);   // as in the paper figure (2026-12-10)
    txt(XA, LO - 8, kind === "hold" ? "+ hold" : kind === "mask" ? "+ mask" : "+ gate", C.acc, "start", 10.5, 600);
    // the chunk predicted at the dot, shown while R pauses
    const inWait = u > 0 && px >= XP && px < XC + 3;
    if (inWait) {
      const ahead = Math.min(40, XB - px);
      if (kind === "hold") path(`M${px} ${LO} H${px + ahead}`, { stroke: C.acc, "stroke-width": 2.4, "stroke-dasharray": "1.5 3.5" });
      else if (kind === "mask") {
        path(`M${px} ${LO} H${px + 10}`, { stroke: C.acc, "stroke-width": 2.4, "stroke-dasharray": "1.5 3.5" });
        path(poly(px + 10, px + ahead, x => LO - 10 * smooth((x - px - 10) / 30)), { stroke: C.base, "stroke-width": 1.4, "stroke-dasharray": "1.5 3", opacity: .7 });
      } else {
        path(poly(px, px + ahead, x => yUp(x, px + 6, 26)), { stroke: C.base, "stroke-width": 1.4, "stroke-dasharray": "1.5 3", opacity: .8 });
        el("rect", { x: px + 5, y: LO - 15, width: 4, height: 21, rx: 1.5, fill: C.acc });
      }
    }
    if (u > 0 && u < 1) el("circle", { cx: px, cy: ours(px), r: 3.6, fill: "#fff", stroke: C.acc, "stroke-width": 2 });
    const legend = kind === "gate" ? "bar: the gate holds the arm until the cue" : kind === "hold" ? "dotted: the predicted chunk holds too" : "dotted: run its first actions, re-plan";
    txt(XA, AX + 14, legend, C.acc, "start", 10.5);
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = o.join("");
  }

  let raf = 0, visible = false;
  const tick = now => { cards.forEach(c => draw(c, now)); raf = visible ? requestAnimationFrame(tick) : 0; };
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { cards.forEach(c => draw(c, (SWEEP[0] + (SWEEP[1] - SWEEP[0]) * .55) * 1000)); return; }
  const box = cards[0].closest(".fx");
  if ("IntersectionObserver" in window) new IntersectionObserver(es => es.forEach(e => { visible = e.isIntersecting; if (visible && !raf) raf = requestAnimationFrame(tick); }), { threshold: .2 }).observe(box);
  else { visible = true; raf = requestAnimationFrame(tick); }
  cards.forEach(c => draw(c, (SWEEP[0] + (SWEEP[1] - SWEEP[0]) * .55) * 1000));
})();
