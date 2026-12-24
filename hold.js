// harry light: pick up / hold (kim 2026-12-24, jason; the light port of runtime/src/interact.js LIFT). Only with &interact=1: jack's touch.js
// calls makeHold(ctx) and routes a 1-finger press on the cat here (down / move / up / cancel; a move > 8 px before 0.35 s is a stroke: cancel).
//   press and hold still on the cat 0.35 s -> pick_up; the cat hangs from the finger at hand height (the sim controller's input.hold_point:
//   grip between the shoulders, the held pose + dangling-leg springs + squirm); release -> set_down, or drop if the finger moved > 1.6 m/s.
//   Hand point: the finger's ray at HOLD_Y, pulled toward the camera to FRONT m before the baked room depth, then kept so the hanging body stays
//   out of every collider below its top, inside the area and the current view, >= NEAR m from the camera (fix / ok below; it slides along edges). Landing: the nearest floor point inside the living box
//   (0.15 m in), >= 0.25 m from every box taller than 3 cm (jack's spot rule) and seen by the CURRENT view; the controller slides / drops
//   him there from where the hand left him. mind.js gets {hold: {p, land}} each step while held (its holdP slot; the ci line uses it).
export function makeHold(ctx) {
  const { cv, room, SW, SH, post } = ctx, send = (n, d) => (ctx.ev ? ctx.ev(n, d) : post({ ev: [n, d] })), HOLD_Y = 0.6, PRESS_MS = 350, FAST = 1.6, SPAN = 0.4, FRONT = 0.2, NEAR = 0.9, TOP = 0.9, FLICK = 0.9, FLICK_PX = 600;   // FLICK: finger m/s at the hand's depth (drags 0.1-0.45, test flicks 0.96-1.41)
  const tall = (ctx.colliders ?? []).filter((c) => !c.walk_under && c.max[1] > 0.05), A = room.area ?? null, E = 0.15, CL = 0.25, boxes = (ctx.colliders ?? []).filter((c) => !c.walk_under && c.max[1] - c.min[1] > 0.03);
  // HV: the view every constraint uses: the room's one default view when touch.js gives it (ctx.homeView, jason 12-24: one view per room, the camera
  // follows him; he can never be carried or set down where that view cannot see him), else the view on screen. The finger's ray stays on ctx.view().
  // FLICK_PX: a fling in screen px/s also drops him (portrait phones: a fast finger crosses little room, fm stayed 0.51 in a short test flick; fv is eased: drags peaked 249, phone flicks 850-910)
  const HV = () => ctx.homeView?.() ?? ctx.view();
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  let fin = null, fv = 0, lastEv = null, nEv = 0, press = null, held = false, hand = null, goal = null, last = null, vel = [0, 0, 0], pickAt = null, land = null, steps = 0;
  // the hanging body: a column from BODY m below the hand to 2 cm above it, MB m round it (body, the sway, the facing turn: facing the camera his
  // rump / tail base hangs ~0.18 m behind the hand point). tommy's 409f939 soak had the
  // held body inside room B box21 / box03 / box16 / box06 / box18 and the room1 armchair (seen edge-on or behind: the view's depth alone let him in), and
  // the root up to 0.18 m outside the area and off the view for 7-8 s; jason: keep the whole body out of every collider below its top, inside the area
  // and the current view, sliding along those edges rather than freezing
  const MB = 0.24, AM = 0.25, BODY = 0.5, cl = (x, a, b) => Math.max(a, Math.min(b, x));
  const boxHit = (p) => tall.find((c) => p[0] > c.min[0] - MB && p[0] < c.max[0] + MB && p[2] > c.min[2] - MB && p[2] < c.max[2] + MB && p[1] - BODY < c.max[1] && p[1] + 0.02 > c.min[1]);
  const inBox = (p) => !!boxHit(p);
  // fix(p): into the area (AM in), then out of each box's column the shorter way: sideways past its nearest face, or up over its top if that stays <= TOP
  function fix(p) { p = p.slice();
    for (let pass = 0; pass < 4; pass++) { if (A) { p[0] = cl(p[0], A[0] + AM, A[2] - AM); p[2] = cl(p[2], A[1] + AM, A[3] - AM); }
      const c = boxHit(p); if (!c) break;
      const opts = [[c.min[0] - MB - 1e-3 - p[0], 0, 0], [c.max[0] + MB + 1e-3 - p[0], 0, 0], [0, 0, c.min[2] - MB - 1e-3 - p[2]], [0, 0, c.max[2] + MB + 1e-3 - p[2]]], up = c.max[1] + BODY + 1e-3 - p[1];
      if (p[1] + up <= TOP) opts.push([0, up, 0]);
      opts.sort((a, b) => Math.hypot(...a) - Math.hypot(...b)); p = p.map((u, k) => u + opts[0][k]); }
    return p; }
  // ok(p): a hand point he may hang from: >= NEAR m from the camera (camera depth), 0.35..TOP m high, in the area, out of every box column, the hand and the
  // body's bottom inside the current view's picture, and FRONT m before the room depth over the column the body covers on screen
  function ok(p) { const v = HV(), z = dot([p[0] - v.o[0], p[1] - v.o[1], p[2] - v.o[2]], v.z);
    if (z < NEAR || p[1] > TOP + 1e-6 || p[1] < 0.35 - 1e-6) return false;
    if (A && (p[0] < A[0] + AM - 1e-6 || p[0] > A[2] - AM + 1e-6 || p[2] < A[1] + AM - 1e-6 || p[2] > A[3] - AM + 1e-6)) return false;
    if (inBox(p)) return false;
    const [sx, sy] = ctx.project(v, p), [bx, by] = ctx.project(v, [p[0], p[1] - 0.4, p[2]]), [hx, hy] = ctx.project(v, [p[0], p[1] + 0.2, p[2]]);
    // the head too (it hangs ~0.2 m above the hand: kim's v3 run top_s4 had it 1-22 px over the top edge for 6 s)
    for (const [x, y] of [[sx, sy], [bx, by], [hx, hy]]) if (!(x > SW * 0.05 && x < SW * 0.95 && y > SH * 0.05 && y < SH * 0.97)) return false;
    if (v.dz) { const w = SW >> 1, h = SH >> 1, i = cl(Math.round((sx + bx) / 4), 0, w - 1), j0 = cl(Math.round(sy / 2), 0, h - 1), j1 = cl(Math.round(by / 2), 0, h - 1); let dm = 1e9;
      for (let j = j0; j <= j1; j++) for (let di = -3; di <= 3; di++) dm = Math.min(dm, v.dz[j * w + cl(i + di, 0, w - 1)]);
      if (z > dm - FRONT) return false; }
    return true; }
  // the finger's raw point: its ray at HOLD_Y (or at the hand's camera depth when the ray does not come down), pulled toward the camera to FRONT m before
  // the room depth there, 0.35..TOP m high
  function raw(e) { const v = ctx.view(), { o, d } = ctx.ray(e.clientX, e.clientY), cz = dot(d, v.z);
    let t = d[1] < -1e-3 ? (HOLD_Y - o[1]) / d[1] : hand ? dot([hand[0] - o[0], hand[1] - o[1], hand[2] - o[2]], v.z) / cz : 1.5 / cz;
    if (v.dz) { const [sx, sy] = ctx.project(v, [0, 1, 2].map((k) => o[k] + t * d[k])), w = SW >> 1, h = SH >> 1, i = cl(sx >> 1, 0, w - 1), j0 = cl(sy >> 1, 0, h - 1), j1 = Math.min(h - 1, j0 + Math.ceil(v.f * SPAN / Math.max(t * cz, 0.3) / 2)); let dm = 1e9;
      for (let j = j0; j <= j1; j++) for (let di = -3; di <= 3; di++) dm = Math.min(dm, v.dz[j * w + cl(i + di, 0, w - 1)]);
      if (t * cz > dm - FRONT) t = (dm - FRONT) / cz; }
    const p = [0, 1, 2].map((k) => o[k] + t * d[k]); p[1] = cl(p[1], 0.35, TOP); return p; }
  // the hand point: the raw point fixed (area, boxes: slides along them); if it still fails ok() (picture edge, room depth, too near), the furthest point
  // toward it from the last good one (bisection), so he follows along the edge; null at pick-up when nothing works
  function handAt(e) { const c = fix(raw(e)); if (ok(c)) return c; if (!goal) return null;
    let lo = 0, hi = 1; for (let k = 0; k < 10; k++) { const m = (lo + hi) / 2; if (ok(goal.map((u, i) => u + (c[i] - u) * m))) lo = m; else hi = m; }
    return goal.map((u, i) => u + (c[i] - u) * lo); }
  // landing: nearest valid floor point (3 cm grid, rings out to 1.8 m), else where he stood
  const okP = (x, z) => (!A || (x >= A[0] + E && x <= A[2] - E && z >= A[1] + E && z <= A[3] - E)) && boxes.every((c) => Math.hypot(Math.max(c.min[0] - x, 0, x - c.max[0]), Math.max(c.min[2] - z, 0, z - c.max[2])) >= CL)
    && ctx.sees(HV(), [x, 0.14, z]) > 0 && ctx.sees(HV(), [x, 0.04, z]) > 0 && inVis(x, z);
  // inVis: the page's vis grid (interact: home view only, 10-90 % width / 12-86 % height, jack 86ed0dd), so set_down lands where his own spots may be
  const inVis = (x, z) => { const g = ctx.vis; if (!g) return true; const i = Math.round((x - g.x0) / g.st), j = Math.round((z - g.z0) / g.st); return i >= 0 && j >= 0 && i < g.nx && j < g.nz && g.bits[j * g.nx + i] === 1; };
  const OFF = []; for (let i = -60; i <= 60; i++) for (let j = -60; j <= 60; j++) if (Math.hypot(i, j) <= 60) OFF.push([i * 0.03, j * 0.03, Math.hypot(i, j)]); OFF.sort((u, w) => u[2] - w[2]);
  function landAt(x, z) { if (A) { x = Math.max(A[0], Math.min(A[2], x)); z = Math.max(A[1], Math.min(A[3], z)); } for (const [dx, dz] of OFF) if (okP(x + dx, z + dz)) return [+(x + dx).toFixed(3), +(z + dz).toFixed(3)];
    const r = ctx.pose()?.root; return r ? [r[0], r[2]] : [x, z]; }
  // touch (jason 12-24: on a phone the head is ~20 px, so a gentle stroke within 8 px turned into a pick-up): the press must stay < 6 px for 0.45 s, and a
  // press starting within 0.4 s of a pet never picks him up (it is the same petting). Mouse / pen: 8 px, 0.35 s as before. Pets seen through ctx.post.
  let petT = -1e9; { const P0 = ctx.post; ctx.post = (m) => { if (m?.ev?.[0] === "pet") petT = performance.now(); return P0(m); }; }
  // the end of a petting stroke (finger up < 1 s after a pet) counts as its last pet: pets fire every 150 ms, so the last one can be 250 ms before the lift
  // so does a stroke that began on him (the press dropped for moving), even if no pet fired (the finger slid off him)
  let stroking = false; for (const k of ["pointerup", "pointercancel"]) cv.addEventListener(k, () => { const t = performance.now(); if (stroking || t - petT < 1000) petT = t; stroking = false; });
  function down(e) { if (held || press) return; const t = performance.now(), tch = e.pointerType === "touch";
    press = { t, id: e.pointerId, e, x0: e.clientX, y0: e.clientY, ms: tch ? 450 : PRESS_MS, tch, pet: tch && t - petT < 400 }; }
  function move(e) { if (!press || e.pointerId !== press.id) return;
    // before the press time: >= 6 px (touch) / > 8 px (mouse) from the press start is a stroke (busy drops, touch.js pets; tim 12-24: busy swallowed every stroke into a pick-up)
    if (!held) { press.e = e; const m = Math.hypot(e.clientX - press.x0, e.clientY - press.y0); if (press.tch ? m >= 6 : m > 8) { stroking = true; petT = performance.now(); press = null; } return; }
    const now = performance.now();
    // finger speed (client px/s, eased): the flick is judged on the finger, so a flick toward furniture (no hand point there) still drops him
    if (fin) { const dt = Math.max(1e-3, (now - fin.t) / 1000); fv += (Math.hypot(e.clientX - fin.x, e.clientY - fin.y) / dt - fv) * Math.min(1, dt / 0.06); }
    fin = { x: e.clientX, y: e.clientY, t: now };
    const p = handAt(e); if (!p) return; goal = p;
    if (last) { const dt = Math.max(1e-3, (now - last.t) / 1000), k = Math.min(1, dt / 0.06); vel = vel.map((u, i) => u + ((p[i] - last.p[i]) / dt - u) * k); }
    last = { p, t: now }; }
  function up(e) { if (!press || e.pointerId !== press.id) return; if (!held) { press = null; return; } release(); }
  // let go: set_down, or drop after a fast move (also on cancel while held: a second finger / pointercancel must not leave him in the hand)
  function release() { const v = ctx.view(), r = cv.getBoundingClientRect(), [, , s] = ctx.win(), h1 = hand ?? goal, z = Math.max(0.3, dot([h1[0] - v.o[0], h1[1] - v.o[1], h1[2] - v.o[2]], v.z)),
      fm = fv * (ctx.W * s / r.width) * z / v.f, now = performance.now();   // finger m/s at the hand's depth
    const fast = (now - (last?.t ?? 0) < 120 && Math.hypot(...vel) > FAST) || (now - (fin?.t ?? 0) < 120 && (fm > FLICK || fv > FLICK_PX)), h0 = h1, L = landAt(h0[0], h0[2]);
    const S = fast ? null : seatAt(h0);
    if (S) { const T = L; post({ hold: { p: null, land: T, perch: S.name } }); lastEv = { ev: "set_down", perch: S.name, seat: S.seat.slice(), via: S.via, fp: S.fp, fm: +fm.toFixed(2), fv: Math.round(fv), n: ++nEv, t: performance.now(), land: T, from: h0.map((u) => +u.toFixed(3)) }; send("set_down", { perch: S.name, pos: [T[0], 0, T[1]] }); end(); return; }
    post({ hold: { p: null, land: L } }); lastEv = { ev: fast ? "drop" : "set_down", fm: +fm.toFixed(2), fv: Math.round(fv), hv: +Math.hypot(...vel).toFixed(2), n: ++nEv, t: performance.now(), land: L, from: h0.map((u) => +u.toFixed(3)) }; send(fast ? "drop" : "set_down", { pos: [L[0], 0, L[1]], height_m: +Math.max(0.05, h0[1] - 0.3).toFixed(3) }); end(); }
  // perch (jason 12-24, user): a set-down (not a fling) with the finger on a seat's cushion, or the hand within 0.45 m of the seat, sets him down as
  // usual (the floor spot under the hand) with set_down {perch}: the mind then has him walk to the seat's takeoff, hop up (the brain's perch jump) and
  // rest there. (Setting him down at the takeoff glided him up to 1.4 m when the hand could not follow the finger to the seat.)
  // (Landing straight on the seat needs the hand over it: with the home views' ~1.26 m cameras his head left the picture, and gliding from the hand
  // in front read as flying.)
  // ctx.perches (jack: the curated seats the home view sees, {name, seat [x, y, z], takeoff, box}); the finger's point is the room depth under it
  // (what the user sees there), so a seat hidden behind a table never takes him. Nearest seat wins; null without perches.
  function seatAt(h) { const P = ctx.perches; if (!P?.length) return null; let fp = null;
    const v = ctx.view(); if (fin && v.dz) { const { o, d } = ctx.ray(fin.x, fin.y), [sx, sy] = ctx.project(v, [o[0] + d[0], o[1] + d[1], o[2] + d[2]]), w = SW >> 1, i = sx >> 1, j = sy >> 1;
      if (i >= 0 && j >= 0 && i < w && j < SH >> 1) { const t = v.dz[j * w + i] / dot(d, v.z); fp = [0, 1, 2].map((k) => o[k] + t * d[k]); } }
    let best = null;
    for (const s of P) { const df = fp && Math.abs(fp[1] - s.seat[1]) < 0.15 ? Math.hypot(fp[0] - s.seat[0], fp[2] - s.seat[2]) : 1e9, dh = Math.hypot(h[0] - s.seat[0], h[2] - s.seat[2]);
      const c = df < 0.3 ? { d: df, via: "finger" } : dh < 0.45 ? { d: dh, via: "hand" } : null; if (c && (!best || c.d < best.d)) best = { ...s, ...c }; }
    if (best && fp) best.fp = fp.map((u) => +u.toFixed(3));
    return best; }
  function end() { held = false; press = null; hand = goal = last = pickAt = land = fin = null; fv = 0; vel = [0, 0, 0]; steps = 0; cv.style.cursor = ""; }
  // every simulated step (1/30 s; m = that step's mind answer): the press timer, the eased hand, the landing spot (3 Hz)
  function tick(m) { const dt = 1 / 30;
    if (press && !held && performance.now() - press.t > press.ms) { if (press.pet) { press = null; return; } const P = ctx.pose(), nk = P?.names?.indexOf("neck") ?? -1;
      pickAt = P?.root ? [P.root[0], HOLD_Y, P.root[2]] : null; goal = handAt(press.e) ?? (P?.root ? [0.6, 0.55, 0.5].map((y) => fix([P.root[0], y, P.root[2]])).find(ok) ?? fix([P.root[0], 0.45, P.root[2]]) : null); if (!goal) { press = null; return; } held = true; cv.style.cursor = "grabbing";
      hand = P?.joints && nk >= 0 ? P.joints.slice(nk * 3, nk * 3 + 3) : goal.slice(); last = { p: goal, t: performance.now() }; lastEv = { ev: "pick_up", n: ++nEv, t: performance.now(), root: P?.root ?? null }; send("pick_up", {}); }
    if (!held) return; if (m?.action === "HELD") steps = Math.max(steps, 0) + 1; else if (steps > 0 || --steps < -30) { lastEv = { ev: "left_held", n: ++nEv, t: performance.now(), land }; post({ hold: { p: null, land } }); end(); return; }   // steps < 0: waiting for HELD (pick_up lands next step); the brain left HELD by itself: the ci line lands him on `land`
    // eased hand; a step into a box column slides instead (x or z held, else rise only): freezing whole steps stuck him at neck height for a whole hold
    // when the neck started at a shelf's margin (tommy v3 t333, room B box51). Already inside at pick-up: let it ease out.
    const k = 1 - Math.exp(-dt * 6), nh = hand.map((u, i) => u + (goal[i] - u) * k);
    if (inBox(hand)) hand = nh; else hand = [nh, [nh[0], nh[1], hand[2]], [hand[0], nh[1], nh[2]], [hand[0], nh[1], hand[2]]].find((c) => !inBox(c)) ?? hand;
    if (!land || steps % 10 === 0) land = landAt(hand[0], hand[2]);
    post({ hold: { p: hand.map((u) => +u.toFixed(4)), land } }); }
  // test hook (tommy's touch soak): window.__light.hold.{held, land, hand, last}; last = {ev: pick_up | set_down | drop | left_held (the brain left HELD
  // by itself), n (count), t (performance.now ms), land [x, z] (release events), from (hand point at release), root (pick_up)}
  const api = { down, move, up, tick, cancel: () => { if (held) release(); else if (press) { stroking = true; petT = performance.now(); press = null; } }, landAt, handAt, get held() { return held; }, get busy() { return held || !!press; }, get hand() { return hand; }, get land() { return land; }, get last() { return lastEv; } };
  if (globalThis.window?.__light) window.__light.hold = api; return api;
}
