(function () {
  const root = document.getElementById("fm");
  if (!root) return;
  const vid = root.querySelector("video"), fade = root.querySelector(".fm-fade"), top = root.querySelector(".fm-top"), title = root.querySelector(".fm-title"), badges = root.querySelector(".fm-badges"), svg = root.querySelector(".fm-card > svg"),
    cap = root.querySelector(".fm-cap"), bar = root.querySelector(".fm-bar"), fill = root.querySelector(".fm-fill"),
    btn = root.querySelector(".fm-play"), chapBox = root.querySelector(".fm-chaps");
  const css = n => getComputedStyle(root).getPropertyValue(n).trim();
  const speedChip = root.querySelector(".fm-speed");

  const TL = {
    orig: { axis: [8, 17.4], hold: 12.47, cue: 12.5, lift: 14.6, pause: null, err: false },
    pause: { axis: [9, 20.8], hold: 12.47, cue: 20.3, lift: 15.1, pause: [10.8, 18.0], err: true },
    ferm: { axis: [8, 24.6], hold: 9.3, cue: 18.4, lift: 21.1, pause: [10.9, 18.2], err: false },
    demo: { axis: [0, 100], hold: 15, cue: 55, lift: 55, pause: null, err: false },
  };
  const META = {
    "Original timing": { tl: "orig",
      cap: "With the original timing, π0.5 holds its handle until R grasps the other one, and [[both arms lift the pot]].",
      badges: [[12.5, 14.6, "R grasps", "r"], [14.6, 99, "both lift", "acc"]] },
    "Leaked departure": { anim: "leak",
      cap: "Each training target is the next chunk of demonstrated actions. Near the end of a wait, that chunk {{already contains the lift}}." },
    "Partner pause": { tl: "pause",
      cap: "So π0.5 learns when to lift from its own pose, not from R. When R pauses for 8 s, {{it lifts anyway and the pot tilts}}.",
      badges: [[10.8, 18.0, "R paused", "r"], [15.1, 99, "L lifts early", "red"], [17.1, 99, "pot tilts", "red"]] },
    "Held-pose targets": { anim: "held",
      cap: "Fermata replaces the lift inside these targets with the held pose, so [[the target during a wait is to stay]]." },
    "Hold check": { tl: "ferm", mode: "check",
      cap: "While the first actions of each prediction stay at the held pose, Fermata [[executes only those and predicts again]].",
      badges: [[9.3, 18.4, "L holds", "acc"], [10.9, 18.2, "R paused", "r"]] },
    "Lift together": { tl: "ferm", mode: "go",
      cap: "Once R grasps, the prediction moves, Fermata executes the whole chunk, and [[both arms lift the pot together]].",
      badges: [[18.4, 21.1, "R grasps", "r"], [21.1, 99, "both lift", "acc"]] },
  };
  const SC = (window.FM_SCENES || []).map(s => Object.assign({}, s, META[s.name]));
  const TOTAL = window.FM_TOTAL || 1;
  function clipAt(s, t) {
    let g = s.segs[s.segs.length - 1];
    for (const x of s.segs) if (t < x.v1) { g = x; break; }
    return { ct: clamp(g.c0 + (t - g.v0) * g.speed, g.c0, g.c1), speed: g.speed };
  }
  const capHtml = c => c
    .replace(/\[\[(.+?)\]\]/g, '<em class="k">$1</em>').replace(/\{\{(.+?)\}\}/g, '<em class="k bad">$1</em>')
    .replace(/(^|[\s>])([LR])(?=[\s.,;<]|$)/g, (m, p, w) => `${p}<b class="fm-chip ${w === "L" ? "l" : "r"}">${w}</b>`);
  const capText = c => c.replace(/\[\[|\]\]|\{\{|\}\}/g, "");

  const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
  const ease = x => x < .5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;
  const lerp = (a, b, x) => a + (b - a) * x;
  let out = [];
  const el = (tag, a, text) => { let s = "<" + tag; for (const k in a) s += " " + k + '="' + a[k] + '"'; out.push(text == null ? s + "/>" : s + ">" + text + "</" + tag + ">"); };
  function mix(a, b, k) {
    const p = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
    try { const A = p(a), B = p(b); return "rgb(" + A.map((v, i) => Math.round(v + (B[i] - v) * k)).join(",") + ")"; } catch (e) { return k > .5 ? b : a; }
  }

  const CHK = 64 / 30, STEP = 8 / 30;
  const GX0 = 96, GX1 = 744, YL = 26, YR = 58, YC = 98, RH = 24, CHH = 26;
  const pal = () => ({ acc: css("--accent"), base: css("--base"), fg: css("--fg"), muted: css("--muted"), red: "#dc2626", soft: css("--fm-soft"), rbar: css("--fm-r"), track: css("--fm-track") });
  function chip(y, letter, fill) {
    el("rect", { x: 40, y, width: 24, height: 24, rx: 6, fill });
    el("text", { x: 52, y: y + 16.5, "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: "#fff" }, letter);
  }
  function phase(X, y, a, b, ph, fill, label, tc) {
    if (b <= a) return;
    const x0 = X(a), x1 = X(b);
    if (x1 - x0 < 1) return;
    el("rect", { x: x0 + 1, y, width: x1 - x0 - 2, height: RH, rx: 6, fill, opacity: .32 });
    const e = Math.min(b, ph);
    if (e > a) el("rect", { x: x0 + 1, y, width: Math.max(0, X(e) - x0 - 2), height: RH, rx: 6, fill });
    if (label && x1 - x0 > label.length * 7 + 16) el("text", { x: (x0 + x1) / 2, y: y + 16.5, "text-anchor": "middle", "font-size": 12, "font-weight": 600, fill: tc || "#fff", opacity: ph > a ? 1 : .5 }, label);
  }
  function chunkBlock(X, C, a, b, style) {
    const x0 = X(a), x1 = X(b), w = x1 - x0 - 2;
    if (w < 1) return;
    const f = { run: C.acc, base: C.base, bad: C.red, faint: C.base }[style];
    if (style === "drop") el("rect", { x: x0 + 1, y: YC + 3, width: w, height: CHH - 6, rx: 4, fill: "none", stroke: C.base, "stroke-width": 1.2, "stroke-dasharray": "3 3" });
    else el("rect", { x: x0 + 1, y: YC + 3, width: w, height: CHH - 6, rx: 4, fill: f, opacity: style === "faint" ? .28 : 1 });
    if (style !== "drop" && w > 40) for (let i = 1; i < 8; i++) { const x = x0 + 1 + w * i / 8; el("line", { x1: x, y1: YC + 6, x2: x, y2: YC + CHH - 6, stroke: "#fff", "stroke-opacity": .5, "stroke-width": 1 }); }
  }
  function laneNote(text, color) {
    el("text", { x: GX0, y: YC + CHH + 19, "font-size": 12.5, "font-weight": 600, fill: color }, text);
  }
  function drawTimeline(tl, ph, lane) {
    const C = pal();
    const [A, B] = tl.axis, X = u => GX0 + (clamp(u, A, B) - A) / (B - A) * (GX1 - GX0);
    out = [`<defs><pattern id="fmHatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="7" height="7" fill="${C.track}"/><rect width="2.6" height="7" fill="${C.base}" opacity=".55"/></pattern></defs>`];
    chip(YL, "L", C.acc); chip(YR, "R", C.rbar);
    el("text", { x: 64, y: YC + 17.5, "text-anchor": "end", "font-size": 12, "font-weight": 600, fill: C.muted }, "chunk");
    phase(X, YL, A, tl.hold, ph, C.track, "reach", C.muted);
    phase(X, YL, tl.hold, tl.lift, ph, C.soft, "hold", C.acc);
    phase(X, YL, tl.lift, B, ph, tl.err ? C.red : C.acc, tl.err ? "lifts early" : "lift");
    if (tl.pause) {
      phase(X, YR, A, tl.pause[0], ph, C.track, "reach", C.muted);
      phase(X, YR, tl.pause[0], tl.pause[1], ph, "url(#fmHatch)", "paused 8 s", C.fg);
      phase(X, YR, tl.pause[1], tl.cue, ph, C.track, "", C.muted);
    } else phase(X, YR, A, tl.cue, ph, C.track, "reach", C.muted);
    phase(X, YR, tl.cue, B, ph, C.rbar, "grasp, lift");
    el("rect", { x: GX0, y: YC, width: GX1 - GX0, height: CHH, rx: 7, fill: C.track, opacity: .5 });
    if (lane) lane(X, C, A, B);
    const xc = X(tl.cue);
    el("line", { x1: xc, y1: 15, x2: xc, y2: YC + CHH + 3, stroke: C.fg, "stroke-width": 1.3, "stroke-dasharray": "3 3" });
    el("circle", { cx: xc, cy: 15, r: 4, fill: C.fg });
    el("text", { x: xc, y: 9, "text-anchor": "middle", "font-size": 12, "font-weight": 650, fill: C.fg }, "R grasps");
    if (ph > A && ph < B) {
      const xp = X(ph);
      el("line", { x1: xp, y1: YL - 4, x2: xp, y2: YC + CHH + 3, stroke: C.fg, "stroke-width": 2 });
      el("path", { d: `M${xp - 5} ${YL - 9} h10 l-5 6 z`, fill: C.fg });
    }
    svg.innerHTML = out.join("");
  }
  function laneFull(X, C, A, B, ph, tl) {
    let bad = false;
    for (let a = A; a < B; a += CHK) {
      const b = Math.min(B, a + CHK), hit = tl.err && tl.lift >= a && tl.lift < b;
      chunkBlock(X, C, a, b, a > ph ? "faint" : hit ? "bad" : "base");
      if (hit && a <= ph) bad = true;
    }
    laneNote(bad ? "The chunk predicted during the wait already contains the lift, and π0.5 executes all 64 actions" : "π0.5 executes all 64 actions of every chunk", bad ? C.red : C.muted);
  }
  function laneFermata(X, C, A, B, ph, f, mode) {
    const firstGo = f.hold + Math.ceil((f.cue - f.hold) / STEP) * STEP;
    for (let a = A; a < f.hold; a += CHK) chunkBlock(X, C, a, Math.min(f.hold, a + CHK), a > ph ? "faint" : "base");
    const end = Math.min(ph, firstGo);
    if (end > f.hold) {
      el("rect", { x: X(f.hold) + 1, y: YC + 3, width: Math.max(0, X(end) - X(f.hold) - 1), height: CHH - 6, rx: 4, fill: C.acc });
      for (let a = f.hold + STEP; a < end; a += STEP) el("line", { x1: X(a), y1: YC + 6, x2: X(a), y2: YC + CHH - 6, stroke: "#fff", "stroke-opacity": .55, "stroke-width": 1 });
    }
    if (ph >= f.hold && ph < firstGo) {
      const n = Math.floor((ph - f.hold) / STEP), a = f.hold + n * STEP;
      chunkBlock(X, C, a + STEP, a + CHK, "drop");
      laneNote(`Hold check passes: execute 8 of 64 actions and predict again (prediction ${n + 1})`, C.acc);
    } else if (ph >= firstGo) {
      for (let a = firstGo; a < B; a += CHK) chunkBlock(X, C, a, Math.min(B, a + CHK), a > ph ? "faint" : "run");
      laneNote("The prediction moves: execute all 64 actions", C.acc);
    } else laneNote("Before the wait, Fermata executes full chunks", C.muted);
  }
  function laneTarget(X, C, a, held) {
    const cell = 3.75, end = a + 30, cue = TL.demo.cue;
    const m = Math.max(1, Math.ceil((cue - a) / cell));          // groups before the cue (hold)
    const s0 = a + (m - 1) * cell, grow = (end - s0 - cell) * held;  // the last hold group stretches by `grow`
    out.push(`<clipPath id="fmWin"><rect x="${X(a)}" y="${YC}" width="${X(end) - X(a)}" height="${CHH}" rx="6"/></clipPath><g clip-path="url(#fmWin)">`);
    for (let i = 0; i < 8; i++) {
      const t0 = a + i * cell;
      if (i < m - 1) el("rect", { x: X(t0) + 1.5, y: YC + 3, width: X(t0 + cell) - X(t0) - 3, height: CHH - 6, rx: 3, fill: C.soft });
      else if (i >= m) el("rect", { x: X(t0 + grow) + 1.5, y: YC + 3, width: X(t0 + cell) - X(t0) - 3, height: CHH - 6, rx: 3, fill: "#dc2626", opacity: 1 - held });
    }
    const x0 = X(s0) + 1.5, x1 = X(s0 + cell + grow) - 1.5;
    el("rect", { x: x0, y: YC + 3, width: x1 - x0, height: CHH - 6, rx: 3, fill: mix(C.soft, C.acc, held) });
    out.push("</g>");
    const sign = clamp((held - .55) / .45);
    if (sign > 0) {
      const cx = (x0 + x1) / 2, cy = YC + CHH / 2 + 3;
      out.push(`<g opacity="${sign}" transform="translate(${cx},${cy})"><path d="M-10 3 C -7 -9, 7 -9, 10 3" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round"/><circle cx="0" cy="0.5" r="2" fill="#fff"/></g>`);
    }
    el("rect", { x: X(a) - 1, y: YC, width: X(end) - X(a) + 2, height: CHH, rx: 6, fill: "none", stroke: C.fg, "stroke-width": 1.4 });
  }

  let lastI = -1;
  let badgeHtml = "";
  function setBadges(h) { if (h !== badgeHtml) { badgeHtml = h; badges.innerHTML = h; } }
  const pill = (arm, word, kind) => `<span class="fm-b ${kind} ${arm === "L" ? "l" : arm === "R" ? "rt" : "c"}">${arm ? `<b>${arm}</b>` : ""}${word === "paused" ? '<span class="pz"><i></i><i></i></span>' : ""}${word}</span>`;
  const eventHtml = b => {
    const m = /^([LR]) (.+)$/.exec(b[2]);
    if (b[2] === "both lift") return pill("L", "lifts", "acc") + pill("R", "lifts", "r");
    if (m) return pill(m[1], m[2], b[3] === "red" ? "red" : m[1] === "L" ? "acc" : "r");
    return pill("", b[2], b[3]);
  };
  function render(mediaTime) {
    if (!SC.length) return;
    const t = mediaTime != null ? mediaTime : (vid.currentTime || 0);
    let i = SC.length - 1; for (let k = 0; k < SC.length; k++) if (t < SC[k].v1) { i = k; break; }
    const s = SC[i];
    if (i !== lastI) {
      if (lastI !== -1) { fade.classList.remove("go"); void fade.offsetWidth; fade.classList.add("go"); }
      lastI = i;
      top.innerHTML = `<div class="fm-msg">${capHtml(s.cap)}</div>`;
      top.classList.remove("swap"); void top.offsetWidth; top.classList.add("swap");
      cap.classList.remove("in"); void cap.offsetWidth; cap.textContent = capText(s.cap); cap.classList.add("in");
      chapBox.querySelectorAll("button").forEach((b, k) => b.setAttribute("aria-current", k === i ? "true" : "false"));
      root.classList.remove("dim"); title.textContent = "";
    }
    let speed = 1;
    if (!s.anim) {
      const at = clipAt(s, t), ct = at.ct; speed = at.speed;
      const tl = TL[s.tl];
      drawTimeline(tl, ct, (X, C, A, B) => s.mode ? laneFermata(X, C, A, B, ct, TL.ferm, s.mode) : laneFull(X, C, A, B, ct, tl));
      setBadges((s.badges || []).filter(b => ct >= b[0] && ct < b[1]).map(eventHtml).join(""));
    } else {
      const k = clamp((t - s.v0) / (s.v1 - s.v0)), tl = TL.demo;
      drawTimeline(tl, 100, (X, C) => {
        const a = s.anim === "leak" ? lerp(16, 49, ease(clamp((k - .1) / .7))) : 49;
        const held = s.anim === "held" ? ease(clamp((k - .12) / .58)) : 0;
        laneTarget(X, C, a, held);
        const leak = Math.max(0, Math.min(8, Math.ceil((a + 30 - tl.cue) / 3.75)));
        laneNote(held > .5 ? "Held-pose target: all 64 actions hold the pose until R grasps" : leak ? `Training target taken during the wait: ${leak * 8} of its 64 actions already lift` : "Training target of 64 actions: all hold", held > .5 ? C.acc : leak ? C.red : C.muted);
      });
      setBadges("");
    }
    const sp = speed > 1 ? `${speed}×` : "";
    if (speedChip && speedChip.dataset.v !== sp) { speedChip.dataset.v = sp; speedChip.innerHTML = sp ? `<i></i><i></i>${sp}` : ""; speedChip.classList.toggle("on", !!sp); }
    fill.style.width = (t / TOTAL * 100) + "%";
    const tt = Math.floor(t);
    if (timeEl && timeEl.dataset.t !== String(tt)) { timeEl.dataset.t = tt; timeEl.textContent = `${fmt(t)} / ${fmt(TOTAL)}`; }
  }
  const timeEl = root.querySelector(".fm-time"), big = root.querySelector(".fm-big");
  const fmt = x => `${Math.floor(x / 60)}:${String(Math.floor(x % 60)).padStart(2, "0")}`;
  const ticks = root.querySelector(".fm-ticks");
  if (ticks) ticks.innerHTML = SC.slice(1).map(s => `<i style="left:${s.v0 / TOTAL * 100}%"></i>`).join("");

  let raf = 0, vfc = 0;
  const hasVFC = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
  const onFrame = (now, md) => { render(md.mediaTime); vfc = vid.requestVideoFrameCallback(onFrame); };
  const loop = () => { render(); raf = requestAnimationFrame(loop); };
  const start = () => { stop(); if (hasVFC) vfc = vid.requestVideoFrameCallback(onFrame); else raf = requestAnimationFrame(loop); };
  const stop = () => { if (hasVFC && vfc) vid.cancelVideoFrameCallback(vfc); cancelAnimationFrame(raf); vfc = raf = 0; };
  const playState = () => {
    const on = !vid.paused;
    btn.classList.toggle("on", on); btn.setAttribute("aria-label", on ? "Pause" : "Play");
    root.classList.toggle("paused", !on);
  };
  vid.addEventListener("play", () => { playState(); start(); });
  vid.addEventListener("pause", () => { playState(); stop(); render(); });
  vid.addEventListener("seeked", () => render());
  vid.addEventListener("loadedmetadata", () => { vid.playbackRate = 1; render(); });
  vid.loop = true;
  let userPaused = false;
  const play = () => { userPaused = false; vid.playbackRate = 1; const p = vid.play(); if (p) p.catch(() => {}); };
  const toggle = () => { if (vid.paused) play(); else { userPaused = true; vid.pause(); } };
  btn.addEventListener("click", toggle);
  vid.addEventListener("click", toggle);
  if (big) big.addEventListener("click", play);
  playState();
  const snd = root.querySelector(".fm-sound");
  if (snd && window.FM_HAS_AUDIO) {
    snd.hidden = false;
    const sync = () => { snd.classList.toggle("on", !vid.muted); snd.setAttribute("aria-label", vid.muted ? "Turn sound on" : "Mute"); };
    snd.addEventListener("click", () => { vid.muted = !vid.muted; vid.volume = 1; if (!vid.muted && vid.paused) play(); sync(); });
    vid.addEventListener("volumechange", sync);
    sync();
  }
  SC.forEach(s => { const b = document.createElement("button"); b.type = "button"; b.textContent = s.name; b.addEventListener("click", () => { vid.currentTime = s.v0 + .02; play(); }); chapBox.appendChild(b); });
  const seek = e => { const r = bar.getBoundingClientRect(); vid.currentTime = clamp((e.clientX - r.left) / r.width) * TOTAL; render(vid.currentTime); };
  bar.addEventListener("pointerdown", e => { bar.setPointerCapture(e.pointerId); seek(e); bar.onpointermove = seek; });
  bar.addEventListener("pointerup", () => { bar.onpointermove = null; });
  bar.addEventListener("keydown", e => { if (e.key === "ArrowRight") vid.currentTime = Math.min(TOTAL, vid.currentTime + 2); if (e.key === "ArrowLeft") vid.currentTime = Math.max(0, vid.currentTime - 2); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => render());

  render();
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if ("IntersectionObserver" in window && !reduce) new IntersectionObserver(es => es.forEach(e => e.isIntersecting ? (userPaused || play()) : vid.pause()), { threshold: .4 }).observe(root);
})();
