// touch.js: touch-first interaction for the light page, &interact=1 only (jack 2026-12-24, jason). One finger on the cat: stroke = pet (by zone, as
// runtime/src/interact.js), hold still 0.35 s = pick up (kim's hold.js, when present); one finger off the cat: tap = call him there (the mind snaps the
// point to seen, clear floor), drag = pan when zoomed in (main.js); two fingers: pinch (main.js). The Toy button puts a wand toy on the floor in front of
// him; with it out, a finger (or the mouse) drags the toy. The mouse does the same as one finger. Brain events go to the mind (mind.js EVQ), which feeds
// them on the next step. &touchdot=1: a soft dot under each finger (recordings). __light.catScreen(): head / back / tail in client px (scripted touches).
const ZONES = [ // [from bone, to bone, radius m, part]: runtime/src/interact.js ZONES
  ["neck", "head", 0.045, "liked"], ["head", "head", 0.06, "liked"],
  ["pelvis", "spine2", 0.075, "back"], ["spine2", "spine4", 0.08, "back"], ["spine4", "chest", 0.08, "back"], ["chest", "neck", 0.065, "back"],
  ["tail0", "tail2", 0.03, "tail"], ["tail2", "tail5", 0.022, "tail"], ["tail5", "tail8", 0.018, "tail"],
  ["fl_shoulder", "fl_paw", 0.025, "leg"], ["fr_shoulder", "fr_paw", 0.025, "leg"], ["bl_hip", "bl_paw", 0.03, "leg"], ["br_hip", "br_paw", 0.03, "leg"],
];
const PET_ZONE = { liked: "liked", back: "neutral", leg: "neutral", belly: "belly", tail: "disliked" };
const HOLD_MS = 350, MOVE_PX = 8, SLOP_PX = 12, PET_MS = 150;

export async function initTouch(c) {
  const cv = c.cv, now = () => performance.now();
  // client px -> room picture px (the drawn window of the current view); k = room px per client px
  const toRoom = (X, Y) => { const r = cv.getBoundingClientRect(), [x0, y0, s] = c.win(); return [x0 + (X - r.left) / r.width * c.W * s, y0 + (Y - r.top) / r.height * c.H * s, c.W * s / r.width]; };
  const toClient = (rx, ry) => { const r = cv.getBoundingClientRect(), [x0, y0, s] = c.win(); return [r.left + (rx - x0) / s * r.width / c.W, r.top + (ry - y0) / s * r.height / c.H]; };
  const toCanvas = (rx, ry) => { const [x0, y0, s] = c.win(); return [(rx - x0) / s, (ry - y0) / s]; };
  const ray = (X, Y) => { const v = c.view(), [rx, ry] = toRoom(X, Y), a = (rx - c.SW / 2) / v.f, b = (ry - c.SH / 2) / v.f, d = [0, 1, 2].map((k) => v.z[k] + a * v.x[k] + b * v.y[k]), l = Math.hypot(...d); return { o: v.o, d: d.map((t) => t / l) }; };
  const floorAt = (X, Y, y = 0) => { const { o, d } = ray(X, Y); if (Math.abs(d[1]) < 1e-6) return null; const t = (y - o[1]) / d[1]; return t > 0 ? [o[0] + t * d[0], y, o[2] + t * d[2]] : null; };
  const depthAt = (v, rx, ry) => { if (!v.dz) return Infinity; const w = c.SW >> 1, ix = Math.max(0, Math.min(w - 1, Math.round(rx) >> 1)), iy = Math.max(0, Math.min((c.SH >> 1) - 1, Math.round(ry) >> 1)); return v.dz[iy * w + ix]; };
  const joint = (n) => { const p = c.pose(), N = c.names(); if (!p?.joints || !N) return null; const i = N.indexOf(n); return i < 0 ? null : [p.joints[3 * i], p.joints[3 * i + 1], p.joints[3 * i + 2]]; };
  // the cat under a client point: the bone capsules of interact.js projected into the view (+ finger slop), not behind the room's depth; nearest first,
  // but a head or tail hit within 4 cm behind it wins (interact.js: aim). { zone, part, point, z } or null
  const hit = (X, Y) => {
    const v = c.view(), [rx, ry, k] = toRoom(X, Y), slop = SLOP_PX * k, T0 = joint("tail0"), hits = [];
    for (const [a, b, r, part0] of ZONES) {
      const A = joint(a), B = joint(b); if (!A || !B) continue;
      const pa = c.project(v, A), pb = c.project(v, B); if (pa[2] < 0.2 || pb[2] < 0.2) continue;
      const ux = pb[0] - pa[0], uy = pb[1] - pa[1], L = ux * ux + uy * uy, s = L > 1e-6 ? Math.max(0, Math.min(1, ((rx - pa[0]) * ux + (ry - pa[1]) * uy) / L)) : 0;
      const qx = pa[0] + s * ux, qy = pa[1] + s * uy, z = pa[2] + s * (pb[2] - pa[2]), rr = v.f * r / z, dd = Math.hypot(rx - qx, ry - qy);
      if (dd > rr + slop || depthAt(v, rx, ry) < z - r - 0.06) continue;
      const point = [0, 1, 2].map((t) => +(A[t] + s * (B[t] - A[t])).toFixed(3));
      let part = part0;
      if (part === "back" && T0 && Math.hypot(point[0] - T0[0], point[1] - T0[1], point[2] - T0[2]) < 0.07) part = "tail";
      else if (part === "back" && ry - qy > 0.25 * rr) part = "belly";
      hits.push({ part, zone: PET_ZONE[part], point, z: z - r, inside: dd <= rr });
    }
    if (!hits.length) return null;
    const inside = hits.filter((h) => h.inside), pool = inside.length ? inside : hits;   // a capsule the finger is really on beats one only within the slop
    pool.sort((x, y) => x.z - y.z); const near = pool[0];
    return pool.find((h) => (h.part === "liked" || h.part === "tail") && h.z < near.z + 0.04) ?? near;
  };
  c.ray = ray; c.floorAt = floorAt; c.hit = hit; c.toClient = toClient;
  // __light.interact.log: the last 200 events sent (> name) and the brain's answers (< events_out), with the step count (checks, pepe's clips)
  const LOG = [], logN = (s) => { LOG.push(s); if (LOG.length > 200) LOG.shift(); }; let stepN = 0;
  let perchNow = null; c.onMind.push((m) => { perchNow = m.perch ?? null; });
  c.onMind.push((m) => { stepN++; if (m.bev?.length) logN(`${stepN} < ${m.bev.join(" ")}`); });
  let lastTouch = null, callAt = null;
  const ev = (name, data) => { c.post({ ev: [name, data] }); lastTouch = name === "pet" ? "stroke" : name === "call" ? "call" : name.startsWith("toy_") ? "wand" : name; if (name === "call") callAt = [data.pos[0], data.pos[2]]; if (name !== "toy_move" || data.motion !== "static") logN(`${stepN} > ${name}${data?.zone ? " " + data.zone : ""}${data?.motion ? " " + data.motion : ""}`); };
  // kim's hold (press-and-hold pick-up), optional: makeHold(ctx) -> { down(e, hit), move(e), up(e), cancel(), busy }
  c.colliders = []; try { c.colliders = (await (await fetch("sim/scene.json")).json()).colliders ?? []; } catch { c.colliders = []; }
  let H = null; try { const m = await import("./hold.js"); H = m.makeHold?.(c) ?? null; } catch (e) { if (!/Failed to fetch|Cannot find|404|Importing a module/i.test(e.message)) console.warn("hold: " + e.message); H = null; }
  c.ev = ev; c.hold = H; if (H?.tick) c.onMind.push((m) => H.tick(m));   // once per simulated step (drawn or resting)
  // ---- the wand toy (Toy button): a ball on a string, eased toward the finger's floor point; the mind gets toy_add / toy_move / toy_remove (interact.js)
  let wand = null; const wandBtn = document.createElement("button"); wandBtn.textContent = "Toy"; wandBtn.setAttribute("aria-label", "Toy on a string"); wandBtn.setAttribute("aria-pressed", "false");
  const setWand = (on) => {
    if (!on) { if (wand) ev("toy_remove", { name: "wand" }); wand = null; c.post({ wand: null }); }
    else if (!wand) { const r = c.pose()?.root ?? [0, 0, 0], v = c.view(), d = [v.o[0] - r[0], v.o[2] - r[2]], l = Math.hypot(...d) || 1, p = [r[0] + 0.4 * d[0] / l, 0, r[2] + 0.4 * d[1] / l];
      wand = { pos: p, target: p.slice(), prev: p.slice(), n: 0 }; ev("toy_add", { name: "wand", pos: p, motion: "static" }); c.post({ wand: p }); }
    wandBtn.setAttribute("aria-pressed", String(!!wand)); for (const f of c.onToy) f(!!wand); };
  // tim's ui.js controls: c.toy.{on, set, toggle}; c.onToy callbacks get the new state whenever the toy goes on or off
  c.onToy = []; c.toy = { on: () => !!wand, set: (b) => setWand(!!b), toggle: () => setWand(!wand) };
  wandBtn.onclick = () => setWand(!wand); c.bar?.append(wandBtn); wandBtn.id = "toy";
  const A = c.room.area; const inArea = (p) => !A || [Math.max(A[0] + 0.05, Math.min(A[2] - 0.05, p[0])), p[1], Math.max(A[1] + 0.05, Math.min(A[3] - 0.05, p[2]))];
  c.onMind.push((m) => { if (!wand || !m.root) return;   // one mind message per step (30 Hz)
    for (let k = 0; k < 3; k += 2) wand.pos[k] += (wand.target[k] - wand.pos[k]) * 0.35; c.post({ wand: wand.pos.map((v) => +v.toFixed(3)) });
    if (++wand.n % 4) return;   // ~8 per second, as interact.js
    const v = [0, 2].map((k) => (wand.pos[k] - wand.prev[k]) * 7.5), sp = Math.hypot(...v), tc = [m.root[0] - wand.pos[0], m.root[2] - wand.pos[2]], tl = Math.hypot(...tc), dot = v[0] * tc[0] + v[1] * tc[1];
    const motion = sp < 0.15 ? "static" : dot < -0.2 * sp * tl ? "away" : dot > 0.6 * sp * tl ? "toward" : "erratic";
    ev("toy_move", { name: "wand", pos: wand.pos.map((x) => +x.toFixed(3)), motion }); wand.prev = wand.pos.slice(); });
  // ---- gestures
  const P = new Map(); let g = null, ring = null;
  c.finger = () => (g && P.has(g.id) ? P.get(g.id) : null);   // the active finger, client px (main.js edge-scroll while carrying)
  c.busy = () => !!g && (g.mode === "cat" || g.mode === "wand") || !!H?.busy;
  c.touching = () => (!!g && g.mode === "cat") || !!H?.busy;   // tim's purr: in the hand
  cv.addEventListener("pointerdown", (e) => {
    P.set(e.pointerId, [e.clientX, e.clientY]);
    if (P.size > 1) { if (g?.mode === "cat") H?.cancel?.(); g = null; return; }   // a second finger: pinch (main.js)
    const h = hit(e.clientX, e.clientY), t = now();
    g = { id: e.pointerId, x0: e.clientX, y0: e.clientY, t0: t, mode: h ? "cat" : wand ? "wand" : "floor", stroke: false, lastPet: t, lx: e.clientX, ly: e.clientY };
    if (g.mode === "cat") H?.down?.(e, h);
    if (g.mode === "wand") { const p = floorAt(e.clientX, e.clientY); if (p) wand.target = inArea(p); } });
  cv.addEventListener("pointermove", (e) => {
    if (P.has(e.pointerId)) P.set(e.pointerId, [e.clientX, e.clientY]);
    if (!g || e.pointerId !== g.id) return; const t = now(), moved = Math.hypot(e.clientX - g.x0, e.clientY - g.y0);
    if (g.mode === "wand") { const p = floorAt(e.clientX, e.clientY); if (p) wand.target = inArea(p); return; }
    if (g.mode !== "cat") return;
    if (H?.held) { H.move?.(e); return; }
    if (!g.stroke && moved > MOVE_PX) { g.stroke = true; H?.cancel?.(); } else if (!g.stroke) H?.move?.(e);
    if (g.stroke && t - g.lastPet > PET_MS && Math.hypot(e.clientX - g.lx, e.clientY - g.ly) > 4) { const h = hit(e.clientX, e.clientY);
      if (h) ev("pet", { zone: h.zone, dt: Math.min(0.3, (t - g.lastPet) / 1000), part: h.part, speed: +(Math.hypot(e.clientX - g.lx, e.clientY - g.ly) / ((t - g.lastPet) / 1000)).toFixed(1), point: h.point });
      g.lastPet = t; g.lx = e.clientX; g.ly = e.clientY; } });
  const up = (e) => {
    P.delete(e.pointerId); if (!g || e.pointerId !== g.id) return; const G = g; g = null;
    if (G.mode === "cat") { if (H?.held) H.up?.(e); else H?.cancel?.(); return; }
    if (G.mode === "floor" && e.type === "pointerup" && now() - G.t0 < HOLD_MS && Math.hypot(e.clientX - G.x0, e.clientY - G.y0) < MOVE_PX) {
      const p = floorAt(e.clientX, e.clientY); if (p) { const q = inArea(p); ev("call", { pos: [+q[0].toFixed(3), 0, +q[2].toFixed(3)], snap: true }); ring = { p: q, t: now() }; } } };
  cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);
  // ---- drawing on top of the frame (main.js onDraw): the call ring, the toy, finger dots
  const dots = c.q.get("touchdot") === "1";
  c.onDraw.push((x) => {
    const v = c.view();
    if (ring) { const a = (now() - ring.t) / 1000; if (a > 1) ring = null; else { const pr = c.project(v, ring.p); if (pr[2] > 0.2) { const [px, py] = toCanvas(pr[0], pr[1]), [, , s] = c.win(), rad = v.f * (0.08 + 0.06 * a) / pr[2] / s;
      x.save(); x.globalAlpha = 0.6 * Math.sin(Math.PI * Math.min(1, a)); x.strokeStyle = "#fff"; x.lineWidth = 2; x.beginPath(); x.ellipse(px, py, rad, rad * 0.45, 0, 0, 2 * Math.PI); x.stroke(); x.restore(); } } }
    if (wand) { const b = [wand.pos[0], 0.03, wand.pos[2]], top = [wand.pos[0], 0.9, wand.pos[2]], pb = c.project(v, b), pt = c.project(v, top);
      if (pb[2] > 0.2) { const [bx, by] = toCanvas(pb[0], pb[1]), [tx, ty] = pt[2] > 0.2 ? toCanvas(pt[0], pt[1]) : [bx, by - 400], [, , s] = c.win(), rad = Math.max(3, v.f * 0.025 / pb[2] / s), hid = depthAt(v, pb[0], pb[1]) < pb[2] - 0.05;
        x.save(); x.strokeStyle = "rgba(235,230,220,.75)"; x.lineWidth = 1; x.beginPath(); x.moveTo(tx, ty); x.quadraticCurveTo(bx + 6, (by + ty) / 2, bx, by - rad); x.stroke();
        if (!hid) { x.fillStyle = "#c8453b"; x.beginPath(); x.arc(bx, by, rad, 0, 2 * Math.PI); x.fill(); x.fillStyle = "rgba(255,255,255,.35)"; x.beginPath(); x.arc(bx - rad * 0.35, by - rad * 0.35, rad * 0.35, 0, 2 * Math.PI); x.fill(); }
        x.restore(); } }
    if (dots && P.size) { const r = cv.getBoundingClientRect(); x.save(); x.fillStyle = "rgba(255,255,255,.35)"; for (const [X, Y] of P.values()) { x.beginPath(); x.arc((X - r.left) / r.width * c.W, (Y - r.top) / r.height * c.H, 14, 0, 2 * Math.PI); x.fill(); } x.restore(); } });
  // scripted touches (pepe's clips): where the head, back and tail are on screen now
  const L = (window.__light ??= {}); L.catScreen = () => { const v = c.view(), o = {}; for (const [k, n] of [["head", "head"], ["back", "spine2"], ["tail", "tail2"], ["root", "pelvis"]]) { const j = joint(n); if (j) { const p = c.project(v, j); o[k] = toClient(p[0], p[1]).map((t) => +t.toFixed(1)); } } return o; };
  // pepe's perch clips: the seats the home view sees, with their client point now (null outside the crop)
  L.perches = () => (c.perches ?? []).map((p) => { const v = c.view(), q = c.project(v, [p.seat[0], p.seat[1] + 0.05, p.seat[2]]), [x, y] = toClient(q[0], q[1]), r = cv.getBoundingClientRect(); return { name: p.name, seat: p.seat, takeoff: p.takeoff, screen: q[2] > 0.2 && x > Math.max(0, r.left) && x < Math.min(innerWidth, r.right) && y > Math.max(0, r.top) && y < Math.min(innerHeight, r.bottom) ? [+x.toFixed(1), +y.toFixed(1)] : null }; });
  L.screen = (p) => { const v = c.view(), q = c.project(v, p); return q[2] > 0.2 ? toClient(q[0], q[1]).map((t) => +t.toFixed(1)) : null; };
  // tommy's touch soak: joints (head / spine-mid / tail base, world m) and the interaction state of the current step
  L.interact = { joints: () => Object.fromEntries([["head", "head"], ["back", "spine2"], ["tail", "tail0"], ["root", "pelvis"]].map(([k, n]) => [k, joint(n)])),
    state: () => ({ perch: perchNow, pose: c.pose()?.tag ?? null, held: !!H?.held, landing: H?.land ?? null, holding: !!H?.busy, wand: !!wand, call: callAt, lastTouch, gesture: g?.mode ?? null }),
    log: () => LOG.slice(), ev: (name, data) => ev(name, data), win: () => c.win().slice(), view: () => c.view().name, home: () => c.homeView?.().name, hit, floorAt, wand: () => wand && wand.pos.slice(), setWand };
}
