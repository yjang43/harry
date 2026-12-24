// harry behavior layer (M1): utility AI over drives, after damian's docs/behavior.md.
// Pure JS (no three.js) so it runs in the viewer and in the headless sim (runtime/tools/sim_behavior.mjs).
//
//   const brain = createBrain(config, { spots, seed, startHour, mode });
//   const out = brain.update(dtSeconds, { position: [x, y, z] });   // -> BehaviorOutput (docs/runtime.md)
//
// Wall-clock dt is multiplied by brain.timeScale; mode "demo" shortens long rest bouts (config.demo).

// habituate (see the viewer startle): half-life of the startle count (s), fear scale per recent startle, floor
const HAB_HALF_S = 600, HAB_K = 0.65, HAB_MIN = 0.25;
// restful (see utility): loaf bonus, catnap bonus, catnap bout (s)
// unstall: no 0.1 m gain toward the walk goal for STALL_S -> arrived if within STALL_NEAR, else give the goal up; its spot is avoided STALL_AVOID_S
const BAT_SHORT_S = 4, BOUT_POUNCE_P = 0.9, BOUT_POUNCE_MAX_M = 0.95, BOUT_POUNCE_MIN_M = 0.62;   // (bout: a pounce only within the capped leap 0.6 m + fore paw reach ~0.28 m + the reference offset, damian)   // ?variety=batshort: longest bat phase (s); the config bout is median 4 / p90 10 / max 20
const STALL_S = 3, STALL_NEAR = 0.5, STALL_AVOID_S = 120, STALL_FINAL = 0.6;
// ?variety=unstall2 (jack 2026-12-19, jason after sadie QA #148 "stuffed toy posed on the rug": a viewer-call / ball walk walked in place for
// 4-8 s against the black speaker). Cause (pepe s5c): avoid() put the slippers' detour corner (max x + pad, min z - pad) = (0.53, -1.30) on the
// subwoofer's face (it checked the corner only against the box it avoided), and every 3 s stall there counted as "arrived" at a duplicate of it.
// unstall2: (1) a detour corner must clear every OTHER box by U2_CLEAR (else the next-best corner; else a wider corner; else the old pick);
// (2) consecutive waypoints closer than 3 cm are merged, and a waypoint within 10 cm of a point that stalled in the last U2_MEM_S is skipped;
// (3) the FIRST stall ends the walk: the pending action starts where the cat stands if its target is within U2_NEAR, else the walk is given
// up (pending dropped, spot avoided) and the cat looks at where it was going (1.5 s). In-place start only within U2_NEAR AND with the snout
// clear of furniture (snoutFree). Off = unchanged.
const U2_CLEAR = 0.12, U2_MEM_S = 30, U2_NEAR = 0.6, U2_STALL_S = 2, U2_SNOUT_S = 0.5;   // (U2_STALL_S, jason: 3 s of walk-in-place still read at kit distance; sweep 3 / 2 / 1.5: 2 s = 0 unblocked walks cut, walk-in-place 1.5 s per 150 min, furniture at base level)
const U2_ENV = typeof process !== "undefined" ? process.env ?? {} : {};   // (headless sweeps only: U2_STALL_S, U2_LOG)   // (v2: 1.0 started a LOAF at a slippers' edge, head over them: the in-place start also needs a clear snout)
const REST_LOAF = 0.15, REST_NAP = 0.25, REST_NAP_BOUT = { median_s: 120, p90_s: 300, min_s: 45, max_s: 600 }, REST_LOAF_BOUT = { median_s: 240, p90_s: 600, min_s: 60, max_s: 1200 }, REST_HUNGER = 0.5;
export const ACTIONS_ORDER = ["SLEEP", "LOAF", "SIT_WATCH", "STAND_ALERT", "LOCOMOTE", "GROOM", "STRETCH", "EAT", "DRINK", "EXPLORE", "SOCIAL", "HIDE", "HELD", "PLAY"];

// ---------------------------------------------------------------- small utils
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(rng) {
  let u = 0;
  while (u === 0) u = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const dist2d = (a, b) => Math.hypot(a[0] - b[0], a[2] - b[2]);

// Log-normal bout from (median, p90): sigma = ln(p90/median) / z90.
export function sampleBout(rng, { median_s, p90_s, min_s, max_s }) {
  const sigma = Math.log(p90_s / median_s) / 1.2815515655;
  const x = median_s * Math.exp(sigma * gauss(rng));
  return clamp(x, min_s ?? median_s / 10, max_s ?? p90_s * 3);
}

// Response curve of a drive value d in [0,1].
function curve(c, d) {
  switch (c.type) {
    case "logistic": return 1 / (1 + Math.exp(-c.slope * (d - c.mid)));
    case "linear": return clamp((c.a ?? 0) + (c.b ?? 1) * d, 0, 1);
    default: throw new Error(`unknown curve type ${c.type}`);
  }
}

// Circadian multiplier: Gaussian bumps at peak hours, mapped to [min, max].
export function circadian(cfg, hour) {
  let bump = 0;
  for (const p of [...cfg.peaks_h, ...(cfg.extra_h ?? [])]) {
    const d = Math.min(Math.abs(hour - p), 24 - Math.abs(hour - p));
    bump = Math.max(bump, Math.exp(-0.5 * (d / cfg.sigma_h) ** 2));
  }
  return cfg.min + (cfg.max - cfg.min) * bump;
}

// ---------------------------------------------------------------- brain
export function createBrain(config, opts = {}) {
  const rng = mulberry32(opts.seed ?? 1);
  const spots = opts.spots ?? config.spots;
  const drives = {};
  for (const [k, d] of Object.entries(config.drives)) drives[k] = d.init;

  const b = {
    config, drives, spots, rng,
    timeScale: opts.timeScale ?? 1,
    mode: opts.mode ?? "realistic", // "realistic" | "demo"
    greetPending: (opts.greet ?? true) && (opts.mode === "demo") && !!config.demo?.greet, // demo: greet the viewer on load
    greetActive: false, vocalAt: {}, lookBack: { next_s: null, lastUser: null, blinkAt: null },
    clock_s: (opts.startHour ?? config.start_hour ?? 8) * 3600,
    simTime_s: 0,
    current: null,        // { action, spot, goal, boutLeft_s, started_s, target }
    pending: null,        // { action, spot } to start after a LOCOMOTE to its spot
    novelty: {},          // per-spot novelty 0..1 (EXPLORE); a visit uses it up, it regrows slowly
    user: null,           // user position [x,y,z] when present (sense.user_pos), else null
    eventBonus: {},       // action -> { v, at_s }: one-off utility bonuses from interaction events (decay like follow-ups)
    fx: { slowBlinkUntil: -1, narrowUntil: -1, purrUntil: -1, lookUntil: -1, lookTarget: null, headTiltUntil: -1, begUntil: -1, lastSquirm: -1e9 },
    outEvents: [],        // events_out, drained by each output()
    toys: [],             // { name, pos, motion, h (habituation 0..1), lastEnd_s, cutShort }
    surface: null,        // perch spot the cat is on (null = floor); see perch spots { perch: { y, takeoff } }
    jumpT: 0,             // time in the current jump waypoint (stand-in fallback when no controller reports)
    lastEnded: null,      // { action, at_s } for follow-up bonuses
    repeat: { action: null, n: 0 },
    recent: {},           // demo: share of recent time per action (EMA, config.demo.variety.tau_s)
    tickAcc: 0,
    utilities: {},
    position: [0, 0, 0],
    events: [],           // inbound events (later: petting, name call ...)
    noise: {},            // per-action noise, drawn once per selection and held for the bout (damian)
    onBout: opts.onBout ?? null, // optional callback({action, start_s, dur_s, end_reason, ...}) when a bout ends
  };

  // ?legible=1 (jason/tim 2026-11-19, opt-in until sadie rates it): demo-only legibility pass, config.demo.legible
  b.legible = opts.legible && b.mode === "demo" ? config.demo?.legible ?? null : null;
  const L = b.legible, uni = (r) => r[0] + (r[1] - r[0]) * rng();
  for (const t of config.toys ?? []) b.toys.push({ ...t, pos: [...t.pos], h: 0, lastEnd_s: -1e9, cutShort: false });
  const hour = () => (b.clock_s / 3600) % 24;
  const actionCfg = (a) => config.actions[a];
  const boutScale = (a) => (b.mode === "demo" && config.demo.actions.includes(a) ? config.demo.bout_scale : 1);

  // Context inputs usable in response curves besides drives.
  const context = {
    novelty: () => Math.max(0, ...spots.filter(explorable).map((s) => b.novelty[s.name] ?? 0)),
    toy_appeal: () => Math.max(0, ...b.toys.map(toyAppeal)),
  };
  // Toy appeal = (1 - habituation) x motion factor (erratic / moving away = high; behavior.md §5.4)
  function toyAppeal(t) { return (1 - t.h) * (config.play.motion_factor[t.motion] ?? 0.4); }
  const explorable = (s) => s.kinds.includes("poi") || s.kinds.includes("novel");
  // GROOM off by default (user via jason, 2026-11-21: "no paw-licking motion, it reads badly"): the only groom pose is the forepaw
  // raised to the mouth (both its tags, groom_paw_face and groom_flank, play it), so GROOM is never chosen; its time goes to whatever
  // scores next (sit / loaf / look around). opts.groom = true or ?groom=1 brings it back (nothing deleted)
  // ?pet=1 / opts.pet (kim 2026-11-21, jason: "petting that reads"): pet {zone, dt, speed?, point?, part?} from interact.js; stroke
  // speed scales tolerance / annoyance, content strokes raise the tail (and arch the back for part "back"), skin twitches are
  // rate-limited and counted, and after the second twitch further petting walks the cat off (instead of bat_hand). Off = as before
  const petOn = !!(opts.pet ?? (typeof location !== "undefined" && new URLSearchParams(location.search).get("pet") !== "0"));   // browser default on since 2026-11-21 (tim for jason, sadie QA #11); headless runs need opts.pet
  const groomOn = opts.groom ?? (typeof location !== "undefined" && new URLSearchParams(location.search).get("groom") === "1");
  // ?variety= (kim 2026-11-23, jason: the variety audit, brain_loop BOUTS): comma list; opt-in until it passes, then default
  //   nostutter  a walk arriving at its spot starts the pending action only if nothing else already outscores it (viewer mode:
  //              back-off walks ended in a ~0.27 s STAND_ALERT that HIDE interrupted on the next tick, 337 times in 3 h: stutter)
  //   pace       idle pacing: no STAND_ALERT right after a sit (-0.3 for 20 s; sit -> stand -> sit was the top sequence), EXPLORE +0.1
  //              and a spontaneous STRETCH (+0.12 within 30 s of a rest; 1 % / ~0 % of idle time). (v1 also capped demo LOAF at 150 s and
  //              gave EXPLORE +0.25: fatigue then went to multi-minute SLEEPs and a walk <-> explore loop, longest still 42 -> 254 s)
  //   followups  eat / stretch / loaf lead to more than a walk (EAT -> LOCOMOTE and STRETCH -> LOCOMOTE were 100 %)
  //   (pace + followups PARKED 2026-11-23, jason's targets LOAF <= 30 %, longest still <= 45 s, EXPLORE 5-10 %: v2 LOAF 45 % / 80 s;
  //   v3 = LOAF utility -1.5 x (rest share - 0.45): LOAF 42 %, still 144 s. EXPLORE 9-10 % met. EAT -> LOCOMOTE is the walk to the
  //   followup's spot, not an ignored followup)
  const VAR_FOLLOW = { EAT: { SIT_WATCH: 0.3, EXPLORE: 0.3 }, STRETCH: { SIT_WATCH: 0.25, EXPLORE: 0.25 }, LOAF: { STRETCH: 0.3, EXPLORE: 0.15 } };
  // defaults: nostutter (jason 2026-11-23: viewer bouts/min 10.4 -> 5.2, 0-s stands 325 -> 0, skating 8.4 -> 6.8 %, root jerk 130 -> 101;
  // idle per-action quality flat); "-name" turns a default off (?variety=-nostutter = the old behaviour)
  // unstall default 2026-11-27 (jason, tim's variety kit: the walk-in-place stall was live in the demo); ?variety=-unstall = before
  const VAR = new Set(["nostutter", "sniffbreak", "unstall"]), VAR_USER = new Map();   // sniffbreak default 2026-11-23 (jason, sadie #22 picked it): ?variety=-sniffbreak = before
  for (const x of String(opts.variety ?? (typeof location !== "undefined" ? new URLSearchParams(location.search).get("variety") ?? "" : "")).split(",").map((y) => y.trim()).filter(Boolean)) { if (x[0] === "-") { VAR.delete(x.slice(1)); VAR_USER.set(x.slice(1), false); } else { VAR.add(x); VAR_USER.set(x, true); } }
  // the QA #59 play package's varieties follow the wand (tim 2026-11-27, jason: wand-scoped flip; kim: never mid-phase): sense.wand sets the wish,
  // applied at the next phase start or while not in PLAY. ?variety= choices (on or -off) win. Wand off -> exactly the ?variety= set
  const WAND_VAR = ["bout", "boutfast", "follow"];
  // ?variety=handplay follows the HAND-HELD wand (tim 2026-11-28, jason after sadie QA #64, handplay won 4/4 with an equal fixed camera; the
  // QA #62 loss was the follow camera): sense.handwand sets the wish, applied like the package's (phase start / outside PLAY); ?variety= wins
  // (?variety=-handplay = the old hand-held cat). Hand wand off -> exactly the ?variety= set
  const MANUAL_VAR = ["handplay"];
  const SWAT_HELD = ["cock", "hold", "strike", "press", "drag", "set"];   // (swatslow bat-exit latch: the controller swat phases that hold a bat exit)
  function applyWandVar() { if (b.wandWant != null) for (const x of WAND_VAR) { if (VAR_USER.has(x)) continue; if (b.wandWant) VAR.add(x); else VAR.delete(x); }
    if (b.handWant != null) for (const x of MANUAL_VAR) { if (VAR_USER.has(x)) continue; if (b.handWant) VAR.add(x); else VAR.delete(x); } }
  function utility(a, { forSwitch }) {
    const c = actionCfg(a);
    if (a === "GROOM" && !groomOn) return -Infinity;
    if (c.followup_only && !(b.lastEnded && followupBonus(a) > 0)) return -Infinity;
    if (c.spot && !spots.some((s) => s.kinds.includes(c.spot))) return -Infinity; // precondition: e.g. EAT needs a bowl
    if (c.needs_user && !b.user) return -Infinity;
    if (c.needs_toy && !b.toys.length) return -Infinity;
    for (const [d, lim] of Object.entries(c.requires_above ?? {})) if (drives[d] <= lim) return -Infinity;
    if (c.event_only) return -Infinity; // e.g. HELD: only entered through an event
    let u = c.base;
    for (const [d, cv] of Object.entries(c.curves ?? {})) u *= curve(cv, d in drives ? drives[d] : context[d]());
    const prof = c.circ_profile ? config.circadian_profiles[c.circ_profile] : config.circadian;
    u *= Math.pow(circadian(prof, hour()), c.circ_k ?? 0);
    u += followupBonus(a);
    if (VAR.has("pace") && b.lastEnded) { const ago = b.simTime_s - b.lastEnded.at_s;
      if (a === "STAND_ALERT" && b.lastEnded.action === "SIT_WATCH" && ago < 20) u -= 0.3;
      if (a === "STRETCH" && ["LOAF", "SIT_WATCH", "SLEEP"].includes(b.lastEnded.action) && ago < 30) u += 0.12; }
    if (VAR.has("pace") && a === "EXPLORE") u += 0.1;
    if (a === "PLAY") { // short-gap rebound (Hall et al.): a session the user cut short < 10 min ago
      const t = b.toys.find((t) => t.cutShort && b.simTime_s - t.lastEnd_s < config.play.rebound_window_s);
      if (t) u += config.play.rebound_bonus;
    }
    const eb = b.eventBonus[a];
    if (eb) u += eb.v * Math.exp(-(b.simTime_s - eb.at_s) / config.followup_decay_s);
    u += b.noise[a] ?? 0;
    if (b.current && b.current.action === a && forSwitch) u += config.commitment;
    if (b.repeat.action === a && b.repeat.n >= config.max_repeats) u -= 1; // "no action repeats >3x without context change"
    // demo only: an action that filled most of the last ~10 min loses appeal, so the first minutes a viewer
    // watches show variety (soak: SIT_WATCH <-> STAND_ALERT alternation took 53-95% of the first 30 min)
    const vr = b.mode === "demo" && config.demo.variety;
    if (vr && a !== "LOCOMOTE") u -= vr.k * Math.max(0, (b.recent[a] ?? 0) - vr.free_share);
    // ?variety=restful (kim 2026-11-23, jason: the calm-viewer mix was SIT 54 %, walk 30 %, loaf 3-5 %, sleep 2 %: fatigue rises 0.15 / h, so
    // SLEEP's curve (mid 0.5) never got going within a session): left undisturbed (no user event for a while, fear low), loafing gets more
    // attractive and a catnap is allowed (short SLEEP bouts below; stretch follows through the existing followups). No grooming (user)
    // (v2, jason: EAT must keep its share; v1 lost it in idle: a hungry cat skips the rest bonuses, and its loafs are shorter, below)
    if (VAR.has("restful") && (drives.fear ?? 0) < 0.15 && (drives.hunger ?? 0) < REST_HUNGER) { const q = b.simTime_s - (b.lastUserEvent_s ?? 0);
      if (a === "LOAF") u += REST_LOAF * clamp((q - 60) / 120, 0, 1);
      if (a === "SLEEP") u += REST_NAP * clamp((q - 120) / 180, 0, 1); }
    // while the user is interacting, the cat stays engaged: no wandering off to patrol (critique #10)
    if (b.simTime_s - (b.lastUserEvent_s ?? -1e9) < 30) { if (a === "LOCOMOTE") u *= 0.25; if (a === "SIT_WATCH" || a === "SOCIAL") u += 0.1; }
    return u;
  }
  function followupBonus(a) {
    if (!b.lastEnded) return 0;
    const f = (actionCfg(b.lastEnded.action).followups?.[a] ?? 0) + (VAR.has("followups") ? VAR_FOLLOW[b.lastEnded.action]?.[a] ?? 0 : 0);
    if (!f) return 0;
    return f * Math.exp(-(b.simTime_s - b.lastEnded.at_s) / config.followup_decay_s);
  }

  function choose() {
    for (const a of ACTIONS_ORDER) b.noise[a] = config.noise_sigma * gauss(rng);
    const scored = ACTIONS_ORDER.filter((a) => config.actions[a])
      .map((a) => ({ a, u: utility(a, { forSwitch: false }) }))
      .filter((x) => Number.isFinite(x.u))
      .sort((x, y) => y.u - x.u)
      .slice(0, config.softmax_top);
    const m = scored[0].u;
    const w = scored.map((x) => Math.exp((x.u - m) / config.softmax_T));
    let r = rng() * w.reduce((s, x) => s + x, 0);
    for (let i = 0; i < scored.length; i++) if ((r -= w[i]) <= 0) return scored[i].a;
    return scored[0].a;
  }

  // ?variety=unstall: a spot whose walk stalled (see the LOCOMOTE tick) is not picked again for STALL_AVOID_S
  // ... and the action that follows a walk ended near its goal by a stall starts where the cat stands (else coco re-walked to the rug
  // spot every 3 s: the pending SIT_WATCH saw itself > arrive_m away and began a fresh walk to the same goal)
  const arrM = () => VAR.has("unstall") && b.stallNear && b.simTime_s - b.stallNear.t < 0.5 && dist2d(b.stallNear.p, b.position) < 0.05 ? STALL_NEAR : config.arrive_m;
  const stallOk = (s) => !VAR.has("unstall") || !(b.simTime_s - (b.stallSpot?.[s?.name] ?? -1e9) < STALL_AVOID_S);
  function pickSpot(kind, exclude = null) {
    const cands = spots.filter((s) => (!kind || s.kinds.includes(kind)) && s !== exclude && (kind || !s.perch) && stallOk(s)); // wander: floor spots only
    if (!cands.length) return null;
    // weight by comfort/attachment; avoid the spot we're standing on
    const w = cands.map((s) => (s.weight ?? 1) * (dist2d(s.pos, b.position) > 0.3 ? 1 : 0.05));
    let r = rng() * w.reduce((x, y) => x + y, 0);
    for (let i = 0; i < cands.length; i++) if ((r -= w[i]) <= 0) return cands[i];
    return cands[0];
  }

  // Rooms and doors: a goal in another room is reached through the connecting door (no navmesh yet).
  function roomOf(p) {
    const rooms = config.rooms ?? [];
    const r = rooms.find((r) => p[0] >= r.min[0] && p[0] <= r.max[0] && p[2] >= r.min[1] && p[2] <= r.max[1]);
    return r?.name ?? null;
  }
  function floorPath(target, from) {
    const ra = roomOf(from), rb = roomOf(target);
    if (ra && rb && ra !== rb) {
      const door = (config.doors ?? []).find((d) => d.rooms.includes(ra) && d.rooms.includes(rb));
      if (door) return [...avoid(from, door.pos), ...avoid(door.pos, target)];
    }
    return avoid(from, target);
  }
  // Obstacle avoidance on the floor: furniture boxes (config.obstacles, from the scene colliders) padded by `pad`;
  // a straight segment that crosses a box gets a detour through the box corner giving the shortest route.
  function segHitsBox(a, b, o, pad) {
    const x0 = o.min[0] - pad, x1 = o.max[0] + pad, z0 = o.min[2] - pad, z1 = o.max[2] + pad;
    let t0 = 0, t1 = 1;
    for (const [p, d, lo, hi] of [[a[0], b[0] - a[0], x0, x1], [a[2], b[2] - a[2], z0, z1]]) {
      if (Math.abs(d) < 1e-9) { if (p < lo || p > hi) return false; continue; }
      let ta = (lo - p) / d, tb = (hi - p) / d; if (ta > tb) [ta, tb] = [tb, ta];
      t0 = Math.max(t0, ta); t1 = Math.min(t1, tb); if (t0 > t1) return false;
    }
    return t1 > 0.001 && t0 < 0.999;
  }
  // forepaws clear of low furniture (kim 2026-11-23, sadie #26: "feet sinking into the slippers"): the forepaws stand ~15 cm ahead
  // of the body point, so a cat stopped at the slippers' spot put them inside the 9 cm box. frontClear(p, f): the body point backed off
  // along -f until the forepaw point is 3 cm clear of every box taller than 3 cm (up to 25 cm), else p unchanged
  // (snoutclear) the snout point, config.front_reach ahead of p along f, 3 cm clear of every box taller than 8 cm
  function snoutFree(p, f) {
    const R = config.front_reach ?? 0.3, x = p[0] + R * f[0], z = p[2] + R * f[1];
    return !(config.obstacles ?? []).some((o) => (o.max?.[1] ?? 1) > 0.08 && x > o.min[0] - 0.03 && x < o.max[0] + 0.03 && z > o.min[2] - 0.03 && z < o.max[2] + 0.03);
  }
  function frontClear(p, f) {
    if (!f) return p;
    const hit = (q) => (config.obstacles ?? []).some((o) => (o.max?.[1] ?? 1) > 0.03 && q[0] > o.min[0] - 0.03 && q[0] < o.max[0] + 0.03 && q[2] > o.min[2] - 0.03 && q[2] < o.max[2] + 0.03);
    for (let back = 0; back <= 0.25; back += 0.02) {
      const q = [p[0] - back * f[0], 0, p[2] - back * f[1]];
      if (!hit([q[0] + 0.15 * f[0], 0, q[2] + 0.15 * f[1]])) return back ? clampToRooms(q) : p;
    }
    return p;
  }
  // (unstall2 v6, jack 2026-12-19, pepe's unstall5 recordings: the opening walk to the window ping-ponged between the footstool corner and a
  // slippers-side point, path [A, B, A, B, target], ~3 s of walking back and forth) the unstall2 corner rules can make the recursion revisit a
  // corner; a top-level route that comes back within 3 cm of an earlier waypoint (not its neighbour) is replaced by the old (live) route
  let u2Avoid = true;
  function avoid(from, to, depth = 0, reject = null) {
    if (depth > 0 || !VAR.has("unstall2")) return avoid0(from, to, depth, reject);
    const r = avoid0(from, to, 0, reject), pts = [from, ...r];
    const loop = pts.some((a, i) => pts.some((b, j) => j > i + 1 && Math.hypot(a[0] - b[0], a[2] - b[2]) < 0.03));
    if (!loop) return r;
    u2Avoid = false; try { return avoid0(from, to, 0, reject); } finally { u2Avoid = true; }
  }
  function avoid0(from, to, depth = 0, reject = null) {
    const U2 = VAR.has("unstall2") && u2Avoid;
    const pad0 = config.obstacle_pad ?? 0.15;
    // (kim 2026-11-21, tim's pet7: coco sat 5 cm from the slippers, and a box whose pad held the start was skipped, so the
    // walk-off ran along its edge, head and body over it) a start / end inside the pad shrinks that box's pad to its own
    // clearance (>= 7 cm, half a body width + margin) instead of ignoring the box; only a point inside the box itself skips it
    const gap = (q, o) => Math.hypot(Math.max(o.min[0] - q[0], 0, q[0] - o.max[0]), Math.max(o.min[2] - q[2], 0, q[2] - o.max[2]));
    const padOf = (o) => Math.min(pad0, Math.max(0.07, Math.min(gap(from, o), gap(to, o)) - 0.01));
    const obs = (config.obstacles ?? []).find((o) => gap(from, o) > 0 && gap(to, o) > 0 && segHitsBox(from, to, o, padOf(o) - 0.02));
    if (!obs || depth > 3) return [to];
    const pad = padOf(obs), p = pad + 0.02;
    const corners = [[obs.min[0] - p, obs.min[2] - p], [obs.max[0] + p, obs.min[2] - p], [obs.min[0] - p, obs.max[2] + p], [obs.max[0] + p, obs.max[2] + p]]
      .map(([x, z]) => [x, 0, z]).filter((c) => !roomOf(from) || roomOf(c));
    let best = null, bestL = Infinity;
    // (unstall2) a corner on / near another box is unreachable for the body: skip it (then try 10 / 20 cm wider corners)
    const otherHit = (c) => U2 && (config.obstacles ?? []).some((o) => o !== obs && (o.max?.[1] ?? 1) > 0.03 && gap(c, o) < U2_CLEAR);
    for (const widen of U2 ? [0, 0.1, 0.2] : [0]) {
      if (best) break;
      const cs = widen ? [[obs.min[0] - p - widen, obs.min[2] - p - widen], [obs.max[0] + p + widen, obs.min[2] - p - widen], [obs.min[0] - p - widen, obs.max[2] + p + widen], [obs.max[0] + p + widen, obs.max[2] + p + widen]]
        .map(([x, z]) => [x, 0, z]).filter((c) => !(config.rooms ?? []).length || roomOf(c)) : corners;
    for (const c of cs) {
      if (segHitsBox(from, c, obs, pad - 0.03) || (reject && reject(c)) || otherHit(c)) continue;
      const L = Math.hypot(c[0] - from[0], c[2] - from[2]) + Math.hypot(to[0] - c[0], to[2] - c[2]);
      if (L < bestL) { bestL = L; best = c; }
    }
    }
    if (!best && U2) {   // every corner blocked: the old pick (unchanged behaviour) rather than no detour
      for (const c of corners) { if (segHitsBox(from, c, obs, pad - 0.03) || (reject && reject(c))) continue; const L = Math.hypot(c[0] - from[0], c[2] - from[2]) + Math.hypot(to[0] - c[0], to[2] - c[2]); if (L < bestL) { bestL = L; best = c; } }
    }
    if (!best) return [to];
    return [best, ...avoid0(best, to, depth + 1, reject)];
  }
  // Path to a target, with jumps (kim's contract): a perched cat first jumps down to its perch's takeoff point;
  // a perch target is reached by walking to its takeoff point and jumping up. Jump waypoints: { p, jump: [x,y,z] }.
  function pathTo(target, from = b.position, targetSpot = null) {
    const out = [];
    let start = from;
    const onSame = b.surface && targetSpot && targetSpot.name === b.surface.name;
    if (b.surface && !onSame) {
      const tk = b.surface.perch.takeoff;
      out.push({ p: [...b.surface.pos], jump: [tk[0], 0, tk[2]], down: true });
      start = tk;
    }
    if (onSame) return [target];
    if (targetSpot?.perch) {
      const tk = targetSpot.perch.takeoff;
      out.push(...floorPath(tk, start).map((p) => ({ p, stop: false })));
      out.push({ p: [...tk], jump: [targetSpot.pos[0], targetSpot.perch.y, targetSpot.pos[2]], perch: targetSpot });
      return out;
    }
    out.push(...floorPath(target, start).map((p) => ({ p, stop: false })));
    return out;
  }

  function start(a) {
    const c = actionCfg(a);
    // Actions tied to a kind of spot walk there first (if not already there).
    if (c.spot) {
      const here = spots.find((s) => s.kinds.includes(c.spot) && dist2d(s.pos, b.position) < arrM());
      if (!here) {
        const s = pickSpot(c.spot);
        if (s) { b.pending = { action: a, spot: s }; beginWalk(s, pathTo(s.pos, b.position, s), a); if (c.approach_speed_mps) b.current.speed = c.approach_speed_mps; return; }
      }
    }
    if (a === "SOCIAL") {
      // walk up to the user (approach point short of them), then rub / sit near
      // (kim 2026-11-20, jason / tim: with the closer free-camera start the cat walked toward the camera and past it, out of view:
      // stop approach_m (0.7 at the pelvis: the head ~0.5 m) in front of the camera's floor point on the cat's side, inside the rooms, facing it, never routed
      // through or behind that point; the arrival is held hold_s against the utility re-check)
      const u = b.user, p = b.position;
      const dx = p[0] - u[0], dz = p[2] - u[2], d = Math.hypot(dx, dz) || 1;
      const k = c.approach_m ?? 0.35;
      const target = clampToRooms([u[0] + (dx / d) * k, 0, u[2] + (dz / d) * k]);
      const spot = { name: "user", kinds: ["user"], pos: target, facing: [-dx / d, -dz / d], ...(c.hold_s ? { holdFor: c.hold_s } : {}) };
      if (dist2d(target, p) >= arrM()) { b.pending = { action: a, spot }; beginWalk(spot, userSafePath(pathTo(target), u, k, target), a); b.current.speed = c.approach_speed_mps; return; }
      return begin(a, spot);
    }
    if (a === "PLAY") {
      // play with the most appealing toy: walk up to it, then the predatory sequence
      const toy = b.toys.reduce((x, y) => (toyAppeal(y) > toyAppeal(x) ? y : x), b.toys[0]);
      const spot = { name: toy.name, kinds: ["toy"], pos: toy.pos, toy };
      // legible (tim's strike kit): the approach already carries the plan; a cat that means to pounce stops at the stand-off
      // (~0.65 m), else in paw reach. Walking up to the toy put every bout at ~0.34 m, so a pounce could only hop in place
      if (L) spot.plan = rng() < (VAR.has("bout") ? BOUT_POUNCE_P : L.pounce_plan_p) ? "pounce" : "bat";
      const stop = L ? (spot.plan === "pounce" ? L.pounce_standoff_m : L.bat_standoff_m) : c.reach_m * 0.7;
      if (dist2d(toy.pos, b.position) >= Math.max(c.reach_m, stop + 0.1)) {
        // stop short of the toy, on the line from the cat
        const dx = b.position[0] - toy.pos[0], dz = b.position[2] - toy.pos[2], d = Math.hypot(dx, dz) || 1;
        const near = [toy.pos[0] + (dx / d) * stop, 0, toy.pos[2] + (dz / d) * stop];
        b.pending = { action: a, spot }; beginWalk({ ...spot, pos: near }, pathTo(near), a); return;
      }
      return begin(a, spot);
    }
    if (a === "EXPLORE") {
      // go to the most novel explorable spot (sampled ∝ novelty² × weight), then sniff/look/paw there
      const cands = spots.filter((s) => explorable(s) && stallOk(s));
      const w = cands.map((s) => (b.novelty[s.name] ?? 0) ** 2 * (s.weight ?? 1));
      let r = rng() * w.reduce((x, y) => x + y, 0), s = cands[0];
      for (let i = 0; i < cands.length; i++) if ((r -= w[i]) <= 0) { s = cands[i]; break; }
      if (s && dist2d(s.pos, b.position) >= arrM()) { const ad = [s.pos[0] - b.position[0], s.pos[2] - b.position[2]], al = Math.hypot(ad[0], ad[1]) || 1;
        // (no spot facing: the approach direction)
        const tp = frontClear(s.pos, s.facing ?? [ad[0] / al, ad[1] / al]); const s2 = tp === s.pos ? s : { ...s, pos: tp };
        b.pending = { action: a, spot: s2 }; return beginWalk(s2, pathTo(s2.pos), a); }
      return begin(a, s);
    }
    if (a === "LOCOMOTE") {
      // wander/patrol: 1..patrol_max spots, pausing to look at each
      const n = 1 + Math.floor(rng() * (c.patrol_max ?? 1));
      const path = [];
      let from = b.position, last = null;
      for (let k = 0; k < n; k++) {
        const s = pickSpot(c.wander_kind ?? null, last);
        if (!s) break;
        path.push(...pathTo(s.pos, from, s).map((p) => (Array.isArray(p) ? { p, stop: false } : p)));
        path[path.length - 1].stop = true;
        from = s.pos; last = s;
      }
      return beginWalk(last, path, null);
    }
    return begin(a);
  }
  // a path toward the user must not pass through or behind them (the camera's floor point): waypoints within 0.9 x stop of it,
  // or past it along the cat -> user line, are dropped (then the walk goes straight to the stop point)
  function userSafePath(path, u, stop, target) {
    const p0 = b.position, ax = u[0] - p0[0], az = u[2] - p0[2], al = Math.hypot(ax, az) || 1;
    const bad = (q) => { const x = Array.isArray(q) ? q : q.p; return Math.hypot(x[0] - u[0], x[2] - u[2]) < 0.9 * stop || ((x[0] - p0[0]) * ax + (x[2] - p0[2]) * az) / al > al - 0.9 * stop; };
    const out = path.filter((q, i) => i === path.length - 1 || !bad(q));
    if (!out.length || bad(out[out.length - 1])) return [target];
    if (out.length === path.length) return out;
    // (kim 2026-11-21, tim's pet7) a dropped waypoint was often a furniture-avoidance corner (the slippers' near corner sat by the
    // user): re-plan the legs around the furniture with corners that are not user-bad
    const res = []; let a = p0;
    for (const q of out) { const x = Array.isArray(q) ? q : q.p; for (const c of avoid(a, x, 0, bad).slice(0, -1)) res.push(Array.isArray(q) ? c : { p: c, stop: false }); res.push(q); a = x; }
    return res;
  }
  // every walk keeps clear of the user's (camera's) floor point (kim 2026-11-20, jason / tim: wander / patrol paths crossed it and
  // the cat walked past the closer free camera, out of view): a segment passing within user_clear_m gets a detour waypoint at
  // user_clear_m + 0.1 on the side nearer the room centre (the camera looks into the room), unless the walk ends near the user
  const roomC = (() => { const P = spots.map((s) => s.pos); return P.length ? [P.reduce((a, q) => a + q[0], 0) / P.length, 0, P.reduce((a, q) => a + q[2], 0) / P.length] : [0, 0, 0]; })();
  function pushOut(q, m) {   // a floor point moved out of any obstacle box (+ m), along the shorter axis
    let x = [...q];
    for (const o of config.obstacles ?? []) {
      if (x[0] <= o.min[0] - m || x[0] >= o.max[0] + m || x[2] <= o.min[2] - m || x[2] >= o.max[2] + m) continue;
      const c = [[o.min[0] - m - x[0], 0], [o.max[0] + m - x[0], 0], [0, o.min[2] - m - x[2]], [0, o.max[2] + m - x[2]]].reduce((a, b2) => (Math.hypot(...b2) < Math.hypot(...a) ? b2 : a));
      x = [x[0] + c[0], 0, x[2] + c[1]];
    }
    return x;
  }
  function avoidUser(path) {
    const u = b.user, R = config.user_clear_m ?? 0.5; if (!u || !path.length) return path;
    const end_ = path[path.length - 1].p; if (Math.hypot(end_[0] - u[0], end_[2] - u[2]) < R + 0.15) return path;
    const out = []; let a = b.position;
    for (const w of path) {
      const q = w.p, sx = q[0] - a[0], sz = q[2] - a[2], L2 = sx * sx + sz * sz;
      const tt = L2 > 1e-9 ? clamp(((u[0] - a[0]) * sx + (u[2] - a[2]) * sz) / L2, 0, 1) : 0, cx = a[0] + sx * tt, cz = a[2] + sz * tt;
      if (!w.jump && tt > 0 && tt < 1 && Math.hypot(cx - u[0], cz - u[2]) < R) {
        const L = Math.sqrt(L2), nx = -sz / L, nz = sx / L, side = ((roomC[0] - u[0]) * nx + (roomC[2] - u[2]) * nz) >= 0 ? 1 : -1;
        // (kim 2026-11-21, tim's pet7) the detour point must not sit on furniture (it landed on the slippers' edge): take the
        // side whose point clears every obstacle by 9 cm, else push it out of the nearest box
        const at = (sd) => clampToRooms([u[0] + nx * sd * (R + 0.1), 0, u[2] + nz * sd * (R + 0.1)]);
        const clr = (q) => Math.min(Infinity, ...(config.obstacles ?? []).map((o) => Math.hypot(Math.max(o.min[0] - q[0], 0, q[0] - o.max[0]), Math.max(o.min[2] - q[2], 0, q[2] - o.max[2]))));
        let d = at(side);
        if (clr(d) < 0.09) d = clr(at(-side)) >= 0.09 ? at(-side) : pushOut(d, 0.09);
        // (kim 2026-11-21, tim's pet7) the detour legs keep the furniture avoidance (the waypoint ran the walk-off over the slippers)
        for (const c of avoid(a, d).slice(0, -1)) out.push({ p: c, stop: false });
        out.push({ p: d, stop: false });
        for (const c of avoid(d, q).slice(0, -1)) out.push({ p: c, stop: false });
      }
      out.push(w); a = q;
    }
    return out;
  }
  function beginWalk(spot, path, why) {
    if (!path.length) return begin("STAND_ALERT"); // nowhere to go
    path = avoidUser(path.map((x) => (Array.isArray(x) ? { p: x, stop: false } : x)));
    if (VAR.has("unstall2")) {   // (unstall2) merge consecutive waypoints < 3 cm apart (never a jump / perch point)
      const dd = []; for (const w of path) { const q = dd[dd.length - 1]; if (q && !q.jump && !w.jump && !w.perch && dist2d(q.p, w.p) < 0.03) { dd[dd.length - 1] = w; continue; } dd.push(w); }
      path = dd;
    }
    // ?variety=snoutclear (tim 2026-11-27, jason: steer the face clear): the walk's last point is backed off along the approach
    // (or the spot's facing) until the snout point, config.front_reach ahead (coco ~0.5 m, r2 ~0.35 m from the body point), is
    // 3 cm clear of every box taller than 8 cm and the body point 5 cm clear of all boxes (up to 0.4 m back; else unchanged)
    if (VAR.has("snoutclear") && !path[path.length - 1].jump) {
      const E = path[path.length - 1], g = E.p, pr = path.length > 1 ? path[path.length - 2].p : b.position;
      let f = spot?.facing ?? [g[0] - pr[0], g[2] - pr[2]]; const fl = Math.hypot(f[0], f[1]);
      if (fl > 1e-6) { f = [f[0] / fl, f[1] / fl]; const R = config.front_reach ?? 0.3, obs = config.obstacles ?? [];
        const inB = (x, z, o, m) => x > o.min[0] - m && x < o.max[0] + m && z > o.min[2] - m && z < o.max[2] + m;
        for (let back = 0; back <= 0.4; back += 0.02) {
          const q = [g[0] - back * f[0], g[1] ?? 0, g[2] - back * f[1]], nz = [q[0] + R * f[0], q[2] + R * f[1]];
          if (obs.some((o) => inB(q[0], q[2], o, 0.05)) || (roomOf(g) && !roomOf(q))) break;
          if (!obs.some((o) => (o.max?.[1] ?? 1) > 0.08 && inB(nz[0], nz[1], o, 0.03))) { if (back) path[path.length - 1] = { ...E, p: q }; break; }
        }
      }
    }
    if (!path[path.length - 1].jump) path[path.length - 1].stop = !why; // no arrival pause when walking to a pending action
    begin("LOCOMOTE", spot, why);
    b.current.path = path;
    b.current.goal = path[0].p;
  }
  // the arrival bout's posture, decided while still walking there (kim's rolling walk -> sit needs it ahead of time):
  // same draws as begin() (tag, then the spot variant); pre: the bout opens with an embedded pre-phase (e.g. stand)
  function decideArrival(a, spot) {
    const c = actionCfg(a);
    let tag = pickTag(c), cls;
    for (const v of c.variants ?? []) {
      if ((!v.spot_kinds || (spot && v.spot_kinds.some((k) => spot.kinds.includes(k)))) && rng() < v.p) { tag = v.motion_tag; cls = v.class; break; }
    }
    return { tag, cls, pre: !!c.pre_phase };
  }
  function begin(a, spot = null, why = null, dec = null) {
    const c = actionCfg(a);
    let bout = a === "LOCOMOTE" ? Infinity : sampleBout(rng, VAR.has("restful") && a === "SLEEP" && (drives.fatigue ?? 0) < 0.5 ? REST_NAP_BOUT : VAR.has("restful") && a === "LOAF" ? REST_LOAF_BOUT : c.bout) * boutScale(a);   // (restful: a catnap, not a night's sleep; loafs of minutes, not 15)
    b.repeat = b.repeat.action === a ? { action: a, n: b.repeat.n + 1 } : { action: a, n: 1 };
    b.current = { action: a, spot, goal: spot?.pos ?? null, path: null, boutLeft_s: bout, bout_s: bout, started_s: b.simTime_s,
      start_hour: hour(), tag: dec ? dec.tag : pickTag(c), why, prev: b.lastEnded?.action ?? null, phase: null, sub: {} };
    if (spot?.holdFor && a !== "LOCOMOTE") b.current.holdUntil = b.simTime_s + spot.holdFor[0] + rng() * (spot.holdFor[1] - spot.holdFor[0]);   // (arrival hold)
    // legible (jason 2026-11-19, option 2): the cap no longer ENDS a sit / loaf. Ending it re-chose every ~18 s, and the
    // sit -> stand_alert -> sit ping-pong tripled the switches, where jerk / skating live (brain_loop split: switch frames
    // ~10x the skating of steady ones). Now every cap window brings a bigger visible change in the same posture
    // (sit -> look-around + shift -> sit); the bout still ends at its own planned length.
    if (L?.sit_cap_s && L.cap_actions.includes(a)) b.current.capNext = b.simTime_s + L.sit_cap_s * (0.8 + 0.4 * rng());
    if (a === "EAT" && bowlMeow()) { b.current.boutLeft_s = b.current.bout_s = 2 + 2 * rng(); } // look at the empty bowl, then go ask
    if (a === "SOCIAL" && b.greetActive) { // demo greeting on arrival: sniff -> cheek rub -> sit angled -> slow blink
      b.greetActive = false;
      const g = config.demo.greet;
      b.current.greet = { t0: b.simTime_s, blinked: false };

      b.current.boutLeft_s = b.current.bout_s = g.total_s;
      b.current.tag = "stand";
    }
    if (a === "SOCIAL" && b.simTime_s < b.fx.begUntil) { // begging approach at feeding time (damian §5.6)
      b.current.tag = "beg_tail_up"; b.current.boutLeft_s = b.current.bout_s = 8 + 10 * rng();
      b.eventBonus.EAT = { v: 0.8, at_s: b.simTime_s + b.current.bout_s };
    }
    // Posture variant for the whole bout, e.g. SIT_WATCH as stand_watch at a window (damian (c)).
    if (dec) { if (dec.cls) b.current.cls = dec.cls; }
    else for (const v of c.variants ?? []) {
      if ((!v.spot_kinds || (spot && v.spot_kinds.some((k) => spot.kinds.includes(k)))) && rng() < v.p) {
        b.current.tag = v.motion_tag; b.current.cls = v.class; break;
      }
    }
    // Recurring in-bout phases (posture shifts while watching, resettles during long rest); the bout clock keeps running.
    if (c.mid_phase) b.current.nextMid_s = sampleBout(rng, c.mid_phase.every) * boutScale(a);
    // Embedded pre-phase, e.g. the settle before lying down (stand, sniff, turn) - logs as its own posture.
    // pre-phase (e.g. SLEEP's stand-sniff-turn settle): skip it when the cat is already lying (loaf/sleep -> sleep),
    // otherwise a loafing cat stood up for 5-20 s before falling asleep (sadie: "stood up mid-sleep")
    const lyingAlready = ["LOAF", "SLEEP"].includes(b.lastEnded?.action) && b.simTime_s - (b.lastEnded?.at_s ?? -1e9) < 1;
    // kim (sadie #3, "6 s standing stall"): a sitting cat goes straight down into the loaf/sphinx with the controller's direct
    // sit -> loaf link, without standing up for the settle first
    const sittingAlready = (b.lastEnded?.action === "SIT_WATCH" || /sit/.test(b.lastEnded?.tag ?? "")) && b.simTime_s - (b.lastEnded?.at_s ?? -1e9) < 1
      && (a === "LOAF" || a === "SLEEP");
    if (c.pre_phase && !lyingAlready && !sittingAlready) startPhase(c.pre_phase);
    // Looping phase sequence inside the bout (PLAY: watch -> stalk -> wiggle -> pounce -> bat); bout clock runs.
    else if (c.sequence) { b.current.seq = 0; startPhase(c.sequence[0], true); }
  }
  // the motion tag the cat will take on arriving at the pending spot, when the walk's last leg ends there heading
  // within ~100 deg of the way the spot faces (else it stops, turns, then sits); null otherwise
  function thenAction(c, moving) {
    const pend = b.pending;
    if (!moving || !pend || ["SOCIAL", "EAT", "PLAY", "HELD"].includes(pend.action) || pend.greet) return null;
    const wp = c.path?.[0];
    if (!wp || c.path.length !== 1 || wp.jump || wp.stop) return null;
    if (!pend.dec) pend.dec = decideArrival(pend.action, pend.spot);
    if (pend.dec.pre) return null;
    const f = pend.spot?.facing;
    if (f) {
      const dx = wp.p[0] - b.position[0], dz = wp.p[2] - b.position[2];
      // up to ~100 deg: the controller curves the last strides round to the spot's facing (then_facing)
      if (Math.hypot(dx, dz) > 0.05 && Math.abs(Math.atan2(Math.sin(Math.atan2(dx, dz) - Math.atan2(f[0], f[1])), Math.cos(Math.atan2(dx, dz) - Math.atan2(f[0], f[1])))) > 1.75) return null;
    }
    return pend.dec.tag;
  }
  // ?variety=bout (tim 2026-11-27, damian docs/play_sequence.md / jason): the minimum believable bout wiggle -> pounce -> 2-4 bats -> watch. With
  // the wand keeping its distance (?toy=bout) the cat plans and makes the pounce (p BOUT_POUNCE_P instead of 0.5 / 0.6), every pounce is followed by
  // the bat phase, and a fresh bat lasts 2-4 swipes (0.9-1.8 s; includes batburst)
  function startPhase(ph, concurrent = false) {
    // ?variety=swatslow bat-exit latch (tim 2026-11-27, damian / kim): leaving bat while the controller reports the swat in strike / press /
    // drag (sense.swat) is held until the swat leaves those phases or 0.6 s; later requests update the pending phase. A pounce is never held;
    // an action change (fear, a walk-off, the toy removed) never comes through here
    // (tim 2026-11-28, kim after swattease: B's bat exits during the cock / hold dropped the raised paw 8 cm at ~2.2 m/s) the latch holds through EVERY
    // phase with the paw off its rest spot (cock, hold, strike, press, drag, set), up to 0.8 s (swatknock's longest swat ~0.67 s); the controller
    // reports "wait" while swatknock's gate keeps the paw home, which is not held
    if (VAR.has("swatslow") && b.current?.phase?.name === "bat" && ph.name !== "bat" && ph.name !== "pounce" && SWAT_HELD.includes(b.ctlSwat?.phase)) {
      if (!b.swDefer) b.swDefer = { t0: b.simTime_s }; b.swDefer.ph = ph; b.swDefer.concurrent = concurrent; return; }
    b.swDefer = null;
    applyWandVar();
    // ?variety=batshort (tim 2026-11-27, jason / sadie QA #48: the bat crouch held up to 20 s and read as a frozen statue): a bat phase lasts
    // at most BAT_SHORT_S, then the play sequence moves on (reset: a stand / look-away, then the next stalk)
    let left = VAR.has("batshort") && ph.name === "bat" ? Math.min(sampleBout(rng, ph.bout), BAT_SHORT_S) : sampleBout(rng, ph.bout);
    // ?variety=boutfast (with bout; tim 2026-11-27, damian's holds after QA #52 / R8_02 ~2.8 s fixate -> pounce): a fixate of 0.5-1.5 s
    if (VAR.has("boutfast") && ph.name === "watch") left = 0.5 + rng();
    b.current.phase = { name: ph.name, tag: ph.motion_tag, cls: ph.class, left_s: left, concurrent };
  }
  function pickTag(c) {
    const t = c.motion_tags;
    return t[Math.floor(rng() * t.length)];
  }
  // reason: "bout" (timer), "arrived", "interrupt:<ACTION>", "threshold:<drive>", "event:<name>"
  function finish(reason) {
    const c = b.current;
    b.onBout?.({ action: c.action, tag: c.tag, prev: c.prev, start_s: c.started_s, start_hour: c.start_hour,
      dur_s: b.simTime_s - c.started_s, planned_s: c.bout_s, end_reason: reason, spot: c.spot?.name ?? null,
      walk_for: c.why, mode: b.mode, standing_sub_s: c.sub.standing ?? 0 });
    if (c.action === "EXPLORE" && c.spot) b.novelty[c.spot.name] = (b.novelty[c.spot.name] ?? 0) * (1 - actionCfg("EXPLORE").novelty_use);
    if (c.action === "PLAY" && c.spot?.toy) {
      const toy = c.spot.toy;
      toy.h = Math.min(1, toy.h + config.play.habituation_per_bout);
      toy.lastEnd_s = b.simTime_s;
      toy.cutShort = reason.startsWith("event:"); // ended by the user (toy taken away, called, picked up ...)
    }
    b.lastEnded = { action: c.action, at_s: b.simTime_s, tag: c.phase ? c.phase.tag : c.tag };
    b.current = null;
  }
  // Demo greeting on load (damian 2026-11-17): tail-up approach on a gentle curve to ~0.5 m from the viewer's
  // floor point, then (on arrival, see begin) sniff, cheek rub, sit angled 30-45 deg, glance + slow blink.
  function startGreet() {
    const g = config.demo.greet, u = b.user, p = b.position;
    const dx = p[0] - u[0], dz = p[2] - u[2], d = Math.hypot(dx, dz) || 1;
    const target = clampToRooms([u[0] + (dx / d) * g.approach_m, 0, u[2] + (dz / d) * g.approach_m]);
    const side = rng() < 0.5 ? 1 : -1, mid = clampToRooms([(p[0] + target[0]) / 2 + side * (-dz / d) * g.curve_m, 0, (p[2] + target[2]) / 2 + side * (dx / d) * g.curve_m]);
    const spot = { name: "user", kinds: ["user"], pos: target, facing: [-dx / d, -dz / d] };
    b.pending = { action: "SOCIAL", spot, greet: true }; b.greetActive = true;
    beginWalk(spot, [...pathTo(mid), ...pathTo(target, mid)], "SOCIAL");
    b.current.speed = actionCfg("SOCIAL").approach_speed_mps;
  }
  // Window look-backs (damian): rare timed glances back at the viewer (every 30-90 s) plus event-led ones that
  // dominate (the viewer/camera moved, a call); 1-2 s each, a slow blink on ~20% when the mood is good.
  function windowLookBacks(sense) {
    const lb = config.interaction.look_back, c = b.current, t = b.simTime_s, L = b.lookBack;
    if (!lb || !c || c.action !== "SIT_WATCH" || !c.spot?.kinds?.includes("window") || !b.user) { L.next_s = null; L.lastUser = b.user ? [...b.user] : null; return; }
    const U = (r) => r[0] + rng() * (r[1] - r[0]);
    if (L.next_s === null) L.next_s = t + U(lb.every_s);
    if (L.lastUser && Math.hypot(b.user[0] - L.lastUser[0], b.user[2] - L.lastUser[2]) > lb.camera_move_m) { // the viewer moved
      L.next_s = Math.min(L.next_s, t + U(lb.react_s));
      L.lastUser = [...b.user];
    }
    if (!L.lastUser) L.lastUser = [...b.user];
    if (t >= L.next_s && t >= b.fx.lookUntil) {
      const dur = U(lb.dur_s);
      b.fx.lookTarget = [b.user[0], 0.9, b.user[2]]; b.fx.lookUntil = t + dur;
      if (rng() < lb.blink_p && drives.annoyance < 0.2 && drives.fear < 0.3) L.blinkAt = t + Math.min(0.7, dur * 0.5);
      L.next_s = t + dur + U(lb.every_s); L.lastUser = [...b.user];
    }
    if (L.blinkAt !== null && t >= L.blinkAt) { b.fx.narrowUntil = Math.max(b.fx.narrowUntil, t + 1.5); L.blinkAt = null; }
  }
  // begging (damian §6b): meows every 5-15 s while begUntil runs and the user is near, max 4, rising contour
  // (audio raises the pitch per repeat); solicitation purr while begging within ~1 m of the user
  function begSequence() {
    const t = b.simTime_s;
    if (t >= b.fx.begUntil || !b.user) return;
    if ((b.begCount ?? 0) < 4 && t >= (b.begNext ?? 0)) {
      if (vocal(`meow_beg`, config.vocal?.beg_p ?? 0)) b.begCount = (b.begCount ?? 0) + 1;
      b.begNext = t + 5 + 10 * rng();
    }
    if (dist2d(b.position, b.user) < 1.2) b.fx.purrUntil = Math.max(b.fx.purrUntil, t + 1);
  }
  // food-bowl meow (damian §6b): at the bowl, bowl empty (no feed for bowl_empty_h), hungry, user present -> meow, go to the user
  function bowlMeow() {
    const V = config.vocal; if (!V || !b.user || drives.hunger <= 0.7) return false;
    if (b.simTime_s - (b.lastFed_s ?? -1e9) < (V.bowl_empty_h ?? 4) * 3600) return false;
    if (!vocal("meow_bowl", V.bowl_meow_p ?? 0)) return false;
    b.fx.begUntil = b.simTime_s + 60; b.begCount = 1; b.begNext = b.simTime_s + 6; bonus("SOCIAL", 0.8);
    return true;
  }
  function end(reason) {
    const pend = b.pending;
    finish(reason);
    b.pending = null;
    if (pend && reason === "arrived" && VAR.has("nostutter") && actionCfg(pend.action).interruptible === true) {
      const u = {}; for (const a of ACTIONS_ORDER) if (config.actions[a]) u[a] = utility(a, { forSwitch: true });
      let best = null; for (const a of ACTIONS_ORDER) if (a !== pend.action && u[a] > u[pend.action] && (!best || u[a] > u[best])) best = a;
      if (best) { start(best); return; }
    }
    if (pend && reason === "arrived") begin(pend.action, pend.spot, null, pend.dec ?? null); else start(choose());
  }

  function integrateDrives(dt) {
    const c = b.current;
    const a = c?.phase ? null : c?.action; // embedded phases use baseline drive rates
    const scale = a ? 1 / boutScale(a) : 1; // demo: shorter rest bouts recover as much
    for (const [k, d] of Object.entries(config.drives)) {
      let rate = d.rise_per_h; // baseline
      const eff = a ? actionCfg(a).effects?.[k] : undefined;
      if (eff !== undefined) rate = eff * scale;
      drives[k] = clamp(drives[k] + rate * dt / 3600, 0, 1);
      if (d.half_life_h) drives[k] *= Math.pow(0.5, dt / 3600 / d.half_life_h); // e.g. fear, annoyance
    }
    for (const t of b.toys) t.h *= Math.exp(-dt / (config.play.habituation_tau_min * 60));
    if (b.mode === "demo" && config.demo.variety && b.current) { // EMA of time share per action
      const w = Math.min(1, dt / config.demo.variety.tau_s);
      for (const k of Object.keys(b.recent)) b.recent[k] *= 1 - w;
      b.recent[b.current.action] = (b.recent[b.current.action] ?? 0) + w;
    }
    const nv = config.novelty;
    if (nv) for (const s of spots) if (explorable(s)) {
      const v = b.novelty[s.name] ?? s.novelty ?? nv.init;
      b.novelty[s.name] = Math.min(1, v + nv.regen_per_h * dt / 3600);
    }
  }

  // Returns true if the bout ended this step.
  function step(dt, sense) {
    const cur = b.current;
    const ccfg = actionCfg(cur.action);
    if (cur.phase) { // embedded phase: its own timer; the macro bout clock waits unless the phase is concurrent
      cur.phase.left_s -= dt;
      cur.sub[cur.phase.cls] = (cur.sub[cur.phase.cls] ?? 0) + dt;
      if (cur.phase.concurrent) {
        cur.boutLeft_s -= dt;
        if (cur.boutLeft_s <= 0) { end("bout"); return true; }
      }
      if (cur.phase.left_s > 0) return false;
      const was = cur.phase.name;
      cur.phase = null;
      if (cur.seq !== undefined) {
        cur.seq = (cur.seq + 1) % ccfg.sequence.length;
        if (cur.seq === 0 && ccfg.sequence_restart !== undefined) cur.seq = ccfg.sequence_restart; // e.g. re-stalk, skip the long watch
        // variety (kim/damian pass 3): optional phases are skipped at random (wiggle, pounce vs bat), and the
        // "reset" phase (stand, look away) separates cycles
        for (let guard = 0; guard < ccfg.sequence.length; guard++) {
          const ph = ccfg.sequence[cur.seq];
          if (ph.p === undefined || (VAR.has("bout") && ph.name === "bat" && was === "pounce") || rng() < ph.p) break;   // (bout: a pounce is always followed by the bat flurry)
          cur.seq = (cur.seq + 1) % ccfg.sequence.length;
          if (cur.seq === 0 && ccfg.sequence_restart !== undefined) cur.seq = ccfg.sequence_restart;
        }
        startPhase(ccfg.sequence[cur.seq], true);
        if (ccfg.sequence[cur.seq].event) b.outEvents.push(ccfg.sequence[cur.seq].event);
        return false;
      }
      if (cur.action === "LOCOMOTE" && was === "look") {
        cur.path.shift();
        if (!cur.path.length) { end("arrived"); return true; }
        cur.goal = cur.path[0].p;
      }
      return false;
    }
    if (cur.action === "LOCOMOTE") {
      if (!cur.path?.length) { end("arrived"); return true; } // a LOCOMOTE without a path has nowhere to go
      const wp0 = cur.path[0];
      if (wp0?.jump) { // jump waypoint: done when the controller reports arrived after its "jump" tag, else after 1 s
        b.jumpT += dt;
        if (sense.tag === "jump") wp0.seenJump = true;
        const done = sense.arrived !== undefined ? (wp0.seenJump && sense.arrived) || b.jumpT > 4 : b.jumpT > 1.0;
        if (!done) return false;
        b.jumpT = 0;
        emit(wp0.down ? "land_floor" : "land_perch"); // soft paw thud (audio)
        b.surface = wp0.down ? null : wp0.perch;
        if (sense.arrived === undefined) b.position = [...wp0.jump];
        cur.path.shift();
        if (!cur.path.length) { end("arrived"); return true; }
        cur.goal = cur.path[0].p;
        return false;
      }
      // The controller reports arrival when it has settled (kim); fall back to distance without one.
      // The controller's flag can still be true from the previous (stationary) bout on the first frame of a new walk,
      // which ended walks instantly (showcase: debug_go window after the greeting sat in place) -> also require being near.
      // (kim 2026-11-21, tim's pet7) ... and a stale flag also skipped a NEAR first waypoint (< 0.4 m) at once: the slippers' avoidance
      // corner 0.38 m away was dropped and the walk-off cut straight over them. Trust the flag only once the cat has moved 5 cm
      // since an intermediate waypoint became the goal (or within arrive_m of it)
      if (VAR.has("unstall2") && cur.path.length > 1 && !cur.path[0].jump && (b.stallPts ?? []).some((s) => b.simTime_s - s.t < U2_MEM_S && dist2d(s.p, cur.goal) < 0.1)) {
        cur.path.shift(); cur.goal = cur.path[0].p;   // (2) a waypoint that just stalled is skipped (intermediate waypoints only)
      }
      if (cur.wpGoal !== cur.goal) { cur.wpGoal = cur.goal; cur.wpFrom = [...b.position]; }
      const dg = dist2d(cur.goal, b.position), moved = cur.path.length < 2 || dist2d(cur.wpFrom, b.position) > 0.05;   // (intermediate waypoints only: single-target walks, e.g. viewer back-offs, unchanged)
      const arrived = (sense.arrived !== undefined ? sense.arrived && dg < 0.4 && (moved || dg < config.arrive_m) : dg < config.arrive_m)
        // (unstall2 v5, s5c 9 s / the 10-seed pocket at (0.11, -1.31): a call goal 3 cm off the footstool; the pelvis stops ~34 cm short while
        // the head is already at the box, so the walk trod in place until the stall gave up) the FINAL goal of a walk counts as reached when the
        // goal lies within 10 cm of a box (or, v5c, the walk has made no 10 cm progress for U2_SNOUT_S) and the snout (front_reach ahead along the facing) is within arrive_m of it
        || (VAR.has("unstall2") && cur.path.length === 1 && !cur.path[0].jump && !!b.facing && dg < 0.6 && (() => {
          const R = config.front_reach ?? 0.3, sx = b.position[0] + R * b.facing[0], sz = b.position[2] + R * b.facing[1], g = cur.goal;
          const nearBox = (config.obstacles ?? []).some((o) => (o.max?.[1] ?? 1) > 0.03 && Math.hypot(Math.max(o.min[0] - g[0], 0, g[0] - o.max[0]), Math.max(o.min[2] - g[2], 0, g[2] - o.max[2])) < 0.1);
          const noProg = cur.stall?.goal === cur.goal && cur.stall.t > U2_SNOUT_S;   // (v5c) or the walk has stopped progressing (2 s stall clock > 0.5 s)
          return (nearBox || noProg) && Math.hypot(sx - g[0], sz - g[2]) < config.arrive_m; })());
      // ?variety=unstall (kim 2026-11-26, tim's variety kit / jason): a walk with no progress toward its goal walked in place for
      // 4-5 min in the room (r2: the plant spot lies inside the plant's collider; coco: 11 cm short of the rug spot, never settling).
      // No 0.1 m gain for STALL_S: within STALL_NEAR the goal counts as reached; else it is given up (the next waypoint, or the walk
      // ends, its pending action is dropped and its spot avoided for STALL_AVOID_S)
      let stalled = false;
      if (VAR.has("unstall") && !arrived) {
        const st = cur.stall?.goal === cur.goal ? cur.stall : (cur.stall = { goal: cur.goal, best: dg, t: 0 });
        st.t += dt; if (dg < st.best - 0.1) { st.best = dg; st.t = 0; }
        const stallS = VAR.has("unstall2") ? (+(opts.unstall2StallS ?? U2_ENV.U2_STALL_S ?? U2_STALL_S) || U2_STALL_S) : STALL_S;   // (|| : kim, an empty env gives 0)
        stalled = st.t > stallS;
        if (stalled) { b.outEvents.push("walk_stall"); if (dg < STALL_NEAR) b.stallNear = { t: b.simTime_s, p: [...b.position] }; cur.stallN = (cur.stallN ?? 0) + 1; }
        if (stalled && VAR.has("unstall2") && U2_ENV.U2_LOG) {   // headless diagnostics: was the walk actually blocked?
          const obs_ = (config.obstacles ?? []).filter((o) => (o.max?.[1] ?? 1) > 0.03), gp = (q, o) => Math.hypot(Math.max(o.min[0] - q[0], 0, q[0] - o.max[0]), Math.max(o.min[2] - q[2], 0, q[2] - o.max[2]));
          const blocked = obs_.some((o) => segHitsBox(b.position, cur.goal, o, 0.07)) || obs_.some((o) => gp(cur.goal, o) < 0.1);
          console.error("U2STALL " + JSON.stringify({ t: +b.simTime_s.toFixed(2), pos: b.position.map((v) => +v.toFixed(3)), goal: cur.goal.map((v) => +v.toFixed(3)), dg: +dg.toFixed(3), best: +st.best.toFixed(3), spot: cur.spot?.name ?? null, why: b.pending?.action ?? null, path_left: cur.path.length, blocked, stallN: cur.stallN ?? 0 }));
        }
        // (3, v3) only a BLOCKED stall ends the walk at once: the straight line to the current goal hits a box (7 cm body margin) or the goal
        // sits within 10 cm of one. An unblocked stall near an intermediate waypoint just takes the next waypoint; other unblocked stalls keep
        // the old unstall handling (v2 ended every first stall: 5 / 43 / 79 walks cut short at STALL_S 3 / 2 / 1.5 s in 5 x 30 min, none blocked)
        const u2Blocked = VAR.has("unstall2") && stalled && (() => { const ob = (config.obstacles ?? []).filter((o) => (o.max?.[1] ?? 1) > 0.03), gp = (q, o) => Math.hypot(Math.max(o.min[0] - q[0], 0, q[0] - o.max[0]), Math.max(o.min[2] - q[2], 0, q[2] - o.max[2]));
          return ob.some((o) => segHitsBox(b.position, cur.goal, o, 0.07)) || ob.some((o) => gp(cur.goal, o) < 0.1); })();
        if (stalled && VAR.has("unstall2") && !u2Blocked && cur.path.length > 1 && !cur.path[0].jump && !cur.path[1].jump && dg < STALL_NEAR) {
          cur.path.shift(); cur.goal = cur.path[0].p; cur.stall = null; return false;   // near an intermediate waypoint: take the next one
        }
        if (stalled && VAR.has("unstall2") && u2Blocked) {   // (3) a blocked first stall ends the walk (no more walking in place)
          b.stallPts = (b.stallPts ?? []).filter((q) => b.simTime_s - q.t < U2_MEM_S); b.stallPts.push({ p: [...cur.goal], t: b.simTime_s });
          const fin = cur.path[cur.path.length - 1], pend = b.pending;
          if (fin && !fin.jump && dist2d(fin.p, b.position) < U2_NEAR && snoutFree(b.position, b.facing ?? [0, 1])) { b.stallNear = { t: b.simTime_s, p: [...b.position] }; cur.path.length = 0; end("arrived"); return true; }
          b.fx.lookTarget = fin ? [fin.p[0], 0.05, fin.p[2]] : null; b.fx.lookUntil = b.simTime_s + 1.5;
          if (cur.spot?.name) (b.stallSpot ??= {})[cur.spot.name] = b.simTime_s; b.pending = null; end("stalled"); return true;
        }
        // (v4) coco's viewer-come walk near-stalled on 8 slipper-corner waypoints in turn (each counted as reached, the next one 3 s later):
        // a walk's 2nd stall of any kind ends it, as arrived when its final goal is within STALL_FINAL, else given up
        if (stalled && cur.stallN >= 2) {
          const fin = cur.path[cur.path.length - 1];
          if (!fin.jump && dist2d(fin.p, b.position) < STALL_FINAL) { b.stallNear = { t: b.simTime_s, p: [...b.position] }; cur.path.length = 0; end("arrived"); return true; }
          if (cur.spot?.name) (b.stallSpot ??= {})[cur.spot.name] = b.simTime_s; b.pending = null; end("stalled"); return true;
        }
        if (stalled && dg >= STALL_NEAR) {
          // a 1st far stall: skip to the next waypoint (a 2nd stall ends the walk, above)
          cur.path.shift();
          if (!cur.path.length || cur.path[0].jump) { if (cur.spot?.name) (b.stallSpot ??= {})[cur.spot.name] = b.simTime_s; b.pending = null; end("stalled"); return true; }
          cur.goal = cur.path[0].p; b.jumpT = 0; return false;
        }
      }
      if (!arrived && !stalled) return false;
      const wp = cur.path[0];
      if (wp.stop && ccfg.look_phase) { startPhase(ccfg.look_phase); return false; } // pause-and-look at stops
      cur.path.shift();
      if (!cur.path.length) { end("arrived"); return true; }
      cur.goal = cur.path[0].p;
      b.jumpT = 0;
      return false;
    }
    cur.boutLeft_s -= dt;
    if (cur.boutLeft_s <= 0) { end("bout"); return true; }
    if (L && cur.capNext !== undefined && !cur.phase && b.simTime_s >= cur.capNext) {   // same-posture refresh (see begin)
      const t = b.simTime_s, f = b.facing ?? [0, 1], a0 = Math.atan2(f[0], f[1]) + (rng() < 0.5 ? -1 : 1) * (0.9 + 0.3 * rng());   // < 1.4 rad: no body turn
      b.fx.lookTarget = [b.position[0] + 1.5 * Math.sin(a0), 0.3 + 0.5 * rng(), b.position[2] + 1.5 * Math.cos(a0)]; b.fx.lookUntil = t + 2 + rng();
      if (cur.action === "LOAF") { b.fx.tailSweepAt = t + 0.6; b.outEvents.push("tail_sweep"); } else { b.fx.shiftAt = t + 0.6; b.outEvents.push("weight_shift"); }
      if (cur.micro) cur.micro.next = t + 3 + uni(L.micro_every_s);   // keep the small events from piling onto the refresh
      cur.capNext = t + L.sit_cap_s * (0.8 + 0.4 * rng());
    }
    if (cur.nextMid_s !== undefined && (cur.nextMid_s -= dt) <= 0) {
      startPhase(ccfg.mid_phase, true);
      cur.nextMid_s = sampleBout(rng, ccfg.mid_phase.every) * boutScale(cur.action);
    }
    // Hard drive thresholds end a bout regardless of interruptibility (e.g. fully rested -> wake up).
    for (const [d, lim] of Object.entries(ccfg.exit_below ?? {})) if (drives[d] < lim) { end(`threshold:${d}`); return true; }
    for (const [d, lim] of Object.entries(ccfg.exit_above ?? {})) if (drives[d] > lim) { end(`threshold:${d}`); return true; }
    return false;
  }

  b.update = (dtWall, sense = {}) => {
    if (sense.position) b.position = sense.position;
    b.ctlTag = sense.tag ?? null; b.ctlSwat = sense.swat ?? null;   // (swatslow: the controller's swat phase, for the bat-exit latch)
    if (b.swDefer && (!SWAT_HELD.includes(b.ctlSwat?.phase) || b.simTime_s - b.swDefer.t0 >= 0.8 || b.current?.phase?.name !== "bat")) {
      const d = b.swDefer; b.swDefer = null; (b.swDeferLog ??= []).push(+(b.simTime_s - d.t0).toFixed(3)); if (b.current?.phase?.name === "bat") startPhase(d.ph, d.concurrent); }   // the controller's active tag (e.g. "jump" while a pounce leap is in the air)
    // (the wand: the play package's varieties follow it, applied outside PLAY here or at the next phase start)
    if (sense.wand !== undefined) { b.wandWant = !!sense.wand; if (b.current?.action !== "PLAY") applyWandVar(); }
    if (sense.handwand !== undefined) { b.handWant = !!sense.handwand; if (b.current?.action !== "PLAY") applyWandVar(); }
    if ("user_pos" in sense) b.user = sense.user_pos;
    if (sense.facing) b.facing = sense.facing;
    b.snout = sense.snout ?? null;
    if ("soft" in sense) b.soft = sense.soft; // standing on a rug (viewer: relight rug cells)
    if (b.userOverride && b.simTime_s < b.userOverride.until) b.user = b.userOverride.pos; // the spot the user called from
    if (b.surface && sense.position) b.position = [sense.position[0], b.surface.perch.y, sense.position[2]];
    const dt = dtWall * b.timeScale;
    b.simTime_s += dt;
    b.clock_s += dt;
    // greeting on load: also takes over whatever an early event started (a scene toy_add can reach the brain before its
    // first update when the page loads from cache, which used to skip the greeting entirely)
    if (b.greetPending && b.user && (!b.current || b.simTime_s < 3)) { b.greetPending = false; if (b.current) { finish("event:greet"); b.pending = null; } startGreet(); }
    if (!b.current) start(choose());
    integrateDrives(dt);
    windowLookBacks(sense);
    viewerReact(sense, dt);
    if (b.current?.action === "SIT_WATCH" && b.current.spot?.kinds?.includes("window") && config.vocal && drives.play_drive > 0.5)
      vocal("chatter", (config.vocal.window_chatter_per_min ?? 0) * dt / 60); // no prey event: rare, only when playful
    begSequence();
    if (b.current.action === "HELD" && drives.annoyance > config.interaction.squirm_annoyance && b.simTime_s - b.fx.lastSquirm > 2) {
      b.fx.lastSquirm = b.simTime_s; b.outEvents.push("squirm");
      if (drives.annoyance > (config.vocal?.growl_annoyance ?? 2)) vocal("growl", config.vocal?.growl_p ?? 0);
      else if (drives.annoyance > 0.5) vocal("meow_held", config.vocal?.held_meow_p ?? 0); // falling-contour carrier meow
    }
    if (step(dt, sense)) return output();
    // Re-evaluate interruptible actions every tick_s (sim time).
    b.tickAcc += dt;
    if (b.tickAcc >= config.tick_s) {
      b.tickAcc %= config.tick_s;
      for (const a of ACTIONS_ORDER) if (config.actions[a]) b.utilities[a] = utility(a, { forSwitch: true });
      const c = b.current;
      const beingPetted = b.simTime_s - (b.fx.nicePetAt ?? -1e9) < 1.5; // stroked (liked/neutral) right now: don't wander off mid-stroke
      if (c && !c.phase && !c.greet && !beingPetted && actionCfg(c.action).interruptible === true && !b.pending && !(c.holdUntil > b.simTime_s)) {
        const uc = b.utilities[c.action];
        let best = null;
        for (const a of ACTIONS_ORDER) if (a !== c.action && b.utilities[a] > uc && (!best || b.utilities[a] > b.utilities[best])) best = a;
        if (best) { finish(`interrupt:${best}`); b.pending = null; start(best); }
      }
    }
    return output();
  };

  // ?variety=reachup (kim 2026-11-28, damian play_sequence.md "reachup"; jason: ~60-75 % of in-range raises, per cat, not every one; pairs with
  // the controller's ?legs=reachup): when the play toy is raised past 0.25 m within 0.55 m of the cat, on every raise the
  // play holds still for 0.7 s (motion tag play_watch, no locomotion goal / speed / jump), so the controller's rear-up can fire; the phase
  // timers keep running underneath. No random draws: the brain's rng stream is untouched
  function output() {
    const o = output0();
    if (VAR.has("reachup") && o.action === "PLAY") {
      const c = b.current, toy = b.toys.find((x) => x.name === c?.spot?.toy?.name) ?? c?.spot?.toy ?? null, t = b.simTime_s;
      const R = (b.reachV ??= { wasHigh: false, until: -1, n: 0 });   // (every raise holds: the controller draws whether it becomes a reach, otherwise a watch)
      const high = !!toy && (toy.pos[1] ?? 0) > 0.25 && dist2d(toy.pos, b.position) < 0.55;
      if (high && !R.wasHigh) { R.until = t + 0.7; R.n++; }
      R.wasHigh = high;
      if (t < R.until) { o.motion_tag = "play_watch"; o.locomotion_goal = null; o.desired_speed = 0; o.jump = null; }
    }
    return o;
  }
  function output0() {
    const c = b.current, cfg = actionCfg(c.action);
    const jumpWp = c.action === "LOCOMOTE" && !c.phase && c.path?.[0]?.jump ? c.path[0] : null;
    const moving = c.action === "LOCOMOTE" && !c.phase && !jumpWp;
    const t = b.simTime_s, dtO = Math.min(0.5, Math.max(0, t - (b.lastOutT ?? t))); b.lastOutT = t;
    const events_out = b.outEvents;
    b.outEvents = [];
    if (b.pending?.greet && b.user && !b.pending.trilled && dist2d(b.position, b.user) < 2.2) { // trill on the approach, ~1-2 m out
      b.pending.trilled = true; vocal("trill", config.vocal?.greet_trill_p ?? 0);
    }
    let look = t < b.fx.lookUntil ? b.fx.lookTarget : null;
    // PLAY (sadie: "frozen"): track the toy; stalk = a belly-low creep toward it (kim's controller), stop ~0.35 m short
    // the toy by name: a re-added wand (setWand again, toy_add) replaces the object, and the bout's copy stops updating
    const playToy = c.action === "PLAY" ? b.toys.find((x) => x.name === c.spot?.toy?.name) ?? c.spot?.toy ?? null : null;
    // damian's stalk-follow spec (via kim, spring A/B): react to toy moves by size. Anchor = where the toy was when the cat
    // last lined up on it. small (< 0.3 m and < 30 deg): stay, head tracks; medium: creep re-aim (stalk, slow steps);
    // large (> 0.6 m or > 60 deg): break off, play_watch ~0.5 s, then re-stalk.
    if (playToy && c.phase) {
      const P = c.play ?? (c.play = { anchor: [...playToy.pos], last: [...playToy.pos], stillSince: t, plan: c.spot?.plan, planKept: !!c.spot?.plan });
      if (dist2d(playToy.pos, P.last) > 0.02) {
        const dtm = Math.max(t - (P.lastT ?? t - 0.1), 0.05);
        P.vel = [(playToy.pos[0] - P.last[0]) / dtm, (playToy.pos[2] - P.last[2]) / dtm]; P.lastT = t; P.stillSince = t; P.last = [...playToy.pos];
      } else if (t - (P.lastT ?? t) > 0.3) P.vel = [0, 0];
      const brg = (q) => Math.atan2(q[0] - b.position[0], q[2] - b.position[2]);
      const moved = dist2d(playToy.pos, P.anchor), turn = Math.abs(Math.atan2(Math.sin(brg(playToy.pos) - brg(P.anchor)), Math.cos(brg(playToy.pos) - brg(P.anchor))));
      const far = dist2d(playToy.pos, b.position) > 0.3;   // bearing only counts at range: next to the paws every twitch is a big angle
      P.size = moved > 0.6 || (far && turn > 1.05) ? "large" : moved > 0.3 || (far && turn > 0.52) ? "medium" : "small";
      const seq = actionCfg("PLAY").sequence, idx = (n) => seq.findIndex((ph) => ph.name === n);
      // ?variety=handplay (tim 2026-11-27, damian play_sequence.md ada0544 / 13ffd0f: a person drives the toy): a toy-motion reader. A twitch
      // (1.5-6 cm in the last 0.2 s) with the toy 0.35-0.95 m away fires a fixate -> wiggle -> pounce 0.2 s later (damian's 150-300 ms):
      // after >= 0.5 s of stillness always, with a 0.5 s fixate; during slow movement with p 0.6 and a 0.8 s fixate. At most one per 1 s
      // (kim's review) at most one handplay phase change per tick: each rule below skips once one has fired, and so does the large-motion rule
      let handFired = false;
      if (VAR.has("handplay")) {
        const H = (P.hand ??= { hist: [], trig: null });
        H.hist.push([t, playToy.pos[0], playToy.pos[2]]); while (H.hist.length > 1 && t - H.hist[0][0] > 1.2) H.hist.shift();
        const at = (back) => { for (let k = H.hist.length - 1; k >= 0; k--) if (t - H.hist[k][0] >= back) return H.hist[k]; return H.hist[0]; };
        // (kim) a look-back is only real once the history is that old: at PLAY start at(0.7) returned a younger point and read as stillness
        const hAge = t - H.hist[0][0];
        // (damian 4c3f913, g5 5.5-6.75 pounces/min) bout rest: after 2-3 pounces a watch of >= 3 s; a pounce phase starting inside the rest
        // becomes a watch for the rest of it. Habituation: below, the twitch trigger's p falls with repeats inside 30 s
        H.recent = (H.recent ?? []).filter((x) => t - x < 30);
        // face reflex (damian 4c3f913; g6 face dangle 10-40 %, the bout rest's watch ignored a toy pushed into the face): the toy within 0.25 m of
        // the snout and >= 5 cm closer to it over 0.3 s -> a bat, whatever the rest or habituation. (clean g8: measured from the root it never
        // fired, the root sits ~0.3 m behind the head, a dangle 0.22 m ahead of the face stopped ~0.45 m from the root; snout = sense.snout, else config.front_reach (snoutclear) ahead of the root
        // along the facing; sense.snout when the host gives it: r2 0.31, coco 0.49 m ahead of the root)
        if (["watch", "stalk", "reset", "wiggle"].includes(c.phase.name) && hAge >= 0.3) { const pF = at(0.3), fc = b.facing ?? [0, 1];
          const fR = config.front_reach ?? 0.3, sn = b.snout ?? [b.position[0] + fc[0] * fR, 0, b.position[2] + fc[1] * fR], dF = dist2d(playToy.pos, sn);
          if (dF < 0.25 && Math.hypot(pF[1] - sn[0], pF[2] - sn[2]) - dF >= 0.05) { const kB = idx("bat"); if (kB >= 0) { c.seq = kB; startPhase(seq[kB], true); handFired = true; H.reflex = (H.reflex ?? 0) + 1; } } }
        if (!handFired && c.phase.name === "pounce" && c.phase.handChk === undefined && t < (H.restUntil ?? -1)) {
          const kR = idx("watch"); if (kR >= 0) { c.seq = kR; startPhase(seq[kR], true); handFired = true; c.phase.left_s = H.restUntil - t; H.rested = (H.rested ?? 0) + 1; } }
        if (c.phase.name === "pounce" && c.phase.handCnt === undefined) { c.phase.handCnt = true; H.recent.push(t); H.bout = (H.bout ?? 0) + 1;
          if (H.bout >= (H.boutN ??= 2 + Math.floor(rng() * 2))) { H.restUntil = t + 2.0 + 3.0; H.bout = 0; H.boutN = undefined; } }
        // (g5 follow misses: 26 of 45 sweep-aways started in a bat) a bat ends when the toy runs away: >= 8 cm farther from the cat over 0.3 s
        // and out of paw reach, beyond 0.3 m (damian; 0.45 in g6) -> stalk (prey escaping)
        // (g10 follow misses: the bat exit worked, median 0.49 s, but the stalk that followed made 3.7 cm in 2 s, its goal held the plan's stand-off)
        // escape (damian 5c09e86): the same motion from a bat, watch, reset or stalk -> the cat always orients (looks at the toy 1.5 s) and with
        // p 0.7 chases: a ~1 s trot (0.45 m/s, goal 0.45 m short of the toy, see the output), else stays and watches. At most once per 1.5 s
        // (g12) the chase ends as soon as the toy stops (still >= 0.2 s)
        if ((H.chaseUntil ?? -1) > t && t - P.stillSince >= 0.2) H.chaseUntil = t;
        if (!handFired && ["bat", "watch", "reset", "stalk"].includes(c.phase.name) && hAge >= 0.3 && t - (H.escAt ?? -1e9) > 1.5) { const p03 = at(0.3), dNow = dist2d(playToy.pos, b.position), dThen = Math.hypot(p03[1] - b.position[0], p03[2] - b.position[2]);
          if (dNow - dThen >= 0.08 && dNow > 0.3) { H.escAt = t; b.fx.lookTarget = [...playToy.pos]; b.fx.lookUntil = t + 1.5;
            if (rng() < 0.7) { const kS = idx("stalk"); if (kS >= 0) { c.seq = kS; startPhase(seq[kS], true); handFired = true; H.chaseUntil = t + 1.0; H.chases = (H.chases ?? 0) + 1; } }
            else if (c.phase.name !== "watch") { const kW2 = idx("watch"); if (kW2 >= 0) { c.seq = kW2; startPhase(seq[kW2], true); handFired = true; } } } }
        // (g1: 2-7 still-toy pounces per seed came from the sequence's stalk -> pounce step, which skips the wiggle-end guard: a pounce phase
        // that a twitch didn't fire, at a toy still for > 0.5 s (the motion cue, g8), becomes a bat within reach or a reset)
        if (!handFired && c.phase.name === "pounce" && c.phase.handChk === undefined) { c.phase.handChk = true;
          if (!c.phase.fromWiggle && t - P.stillSince > 0.5) { const kN = idx(dist2d(playToy.pos, b.position) < 0.45 ? "bat" : "reset"); if (kN >= 0) { c.seq = kN; startPhase(seq[kN], true); handFired = true; H.blocked = (H.blocked ?? 0) + 1; } } }
        const p02 = at(0.2), p07 = at(0.7), m02 = Math.hypot(playToy.pos[0] - p02[1], playToy.pos[2] - p02[2]), mPrev = Math.hypot(p02[1] - p07[1], p02[2] - p07[2]);
        const dCat = dist2d(playToy.pos, b.position);
        // (g9a: face-reflex bats hold >= tap_min_s 2 s and the trigger only fired from watch / stalk / reset, so twitch -> leap fell 41 -> 26 %: it
        // also fires from a bat, with the toy out of paw reach, >= 0.35 m, as below)
        // (g2: the last 0.2 s of a long drag settling read as a twitch, so the cat pounced 2-3 s later at a toy that had stopped: a twitch needs
        // < 10 cm of motion in the 0.5 s before it, i.e. stillness or slow movement)
        if (!handFired && !H.trig && hAge >= 0.7 && mPrev < 0.10 && m02 >= 0.015 && m02 <= 0.06 && t - (H.lastTwitch ?? -1e9) > 1.0 && dCat >= 0.35 && dCat <= 0.95 && ["watch", "stalk", "reset", "bat"].includes(c.phase.name)) {
          const strong = mPrev < 0.02; H.lastTwitch = t; H.twitches = (H.twitches ?? 0) + 1;
          // habituation (damian ada0544 / 4c3f913): p 0.85 after stillness, 0.6 during slow movement, x 0.7 per pounce in the last 30 s (x 0.6 in g9b cost
          // twitch and didn't hold the ceiling)
          // (g6: the sequence's own pounces starved the twitches; now they need a motion cue, below)
          // (recovering as they age out); none inside a bout rest
          const pT = (strong ? 0.85 : 0.6) * Math.pow(0.7, H.recent.length);
          if (t >= (H.restUntil ?? -1) && rng() < pT) H.trig = { at: t + 0.2, fix: strong ? 0.5 : 0.8 }; }
        // (dbg r2 s3: with max(default, fixate) the wiggle ran 2-4.5 s after the twitch and the pounce met a toy still for 2-3 s; the fixate sets it)
        if (!handFired && H.trig && t >= H.trig.at) { const kW = idx("wiggle");
          if (kW >= 0 && c.phase.name !== "pounce") { c.seq = kW; startPhase(seq[kW], true); handFired = true; c.phase.handPounce = true; c.phase.handFix = H.trig.fix; c.phase.left_s = H.trig.fix; H.fired = (H.fired ?? 0) + 1; }
          H.trig = null; }
      }
      if (!handFired && P.size === "large" && ["stalk", "wiggle", "pounce", "bat"].includes(c.phase.name) && t - (P.brokeAt ?? -1e9) > 1.5
          && !(c.phase.name === "pounce" && b.ctlTag === "jump")) {   // (never mid-leap: tim, the brain said play_watch in the air)
        c.seq = idx("watch"); startPhase(seq[c.seq], true); c.phase.left_s = 0.5; P.anchor = [...playToy.pos]; P.brokeAt = t;   // then the sequence moves on to stalk
      }
      // ?variety=follow (tim 2026-11-27, QA #52 / #56: sadie's stable rule, "the cat that follows the toy when it leaves wins"; jason): when the
      // toy LEAVES (it was within 0.45 m of the body point < 1 s ago and is now > 0.55 m away), the head tracks it at once and the play
      // sequence goes straight to stalk (whose goal walks the cat after it) instead of finishing a watch / bat / reset / wiggle in place;
      // at most once per 1.5 s, never mid-leap. Default dangle and the owner alike
      if (VAR.has("follow") && b.ctlTag !== "jump") { const dT = dist2d(playToy.pos, b.position);
        if (dT < 0.45) P.nearT = t;
        else if (dT > 0.55 && P.nearT != null && t - P.nearT < 1.0 && t - (P.followAt ?? -1e9) > 1.5 && ["watch", "bat", "reset", "wiggle", "stalk"].includes(c.phase.name)) {
          P.followAt = t; P.followUntil = t + 1.2; P.nearT = null; P.follows = (P.follows ?? 0) + 1; b.fx.lookTarget = playToy.pos; b.fx.lookUntil = t + 1.5;
          if (c.phase.name !== "stalk") { c.seq = idx("stalk"); startPhase(seq[c.seq], true); }
          P.anchor = [...playToy.pos]; P.stalkStill = 0; P.dwell = undefined; } }
      // damian (via kim): a stationary stalk near the toy doesn't hold; after a 1.5-3 s dwell it commits: wiggle (-> pounce)
      // at a still, lined-up toy; bat at a toy moving within reach; else break off (the reset phase)
      if (c.phase.name === "stalk") {
        if (L) {   // legible (tim's 12 s stall): dwell on actual body travel, and a hard commit once a stalk phase has gone ~3 s
          if (P.stalkPhase !== c.phase) { P.stalkPhase = c.phase; P.stalkT = 0; P.stalkFrom = [...b.position]; P.prevPos = null;
            // the approach's plan (tim's strike kit): a cat that means to pounce stops further back, one that means to bat comes
            // into paw reach; half and half
            if (P.planKept) P.planKept = false; else P.plan = rng() < (VAR.has("bout") ? BOUT_POUNCE_P : L.pounce_plan_p) ? "pounce" : "bat"; }   // (the first stalk keeps the approach's plan)
          const sp = P.prevPos && dtO > 0 ? dist2d(b.position, P.prevPos) / dtO : 0; P.prevPos = [...b.position];
          P.stalkStill = sp < L.still_mps ? (P.stalkStill ?? 0) + dtO : 0; P.stalkT += dtO;
          // the stalk phase's own timer advanced to a wiggle 1.3 m from the toy (brain_loop seed 7): out of reach, keep stalking
          // (up to 12 s; a toy that keeps fleeing is the large-move break's job)
          if (dist2d(playToy.pos, b.position) > 0.6 && P.stalkT < 12 && c.phase.left_s < 0.5) c.phase.left_s = 0.5;
        } else P.stalkStill = P.lastStill ? (P.stalkStill ?? 0) + dtO : 0;
        P.dwell = P.dwell ?? (VAR.has("boutfast") ? 0.3 + 0.7 * rng() : 1.5 + 1.5 * rng());   // (boutfast: a 0.3-1.0 s stalk dwell, damian)
        const hard = L && P.stalkT > L.stalk_commit_s && dist2d(b.position, P.stalkFrom) < 0.15;   // a long approach walk is not a stall
        if (P.stalkStill > P.dwell || hard) {
          if (L) { P.anchor = [...playToy.pos]; P.stalkPhase = null; }
          const aF = b.facing ? Math.atan2(b.facing[0], b.facing[1]) : brg(playToy.pos), err = Math.abs(Math.atan2(Math.sin(brg(playToy.pos) - aF), Math.cos(brg(playToy.pos) - aF)));
          const still = t - P.stillSince >= 0.3, near = dist2d(playToy.pos, b.position) < 0.45;
          let next = still && err <= 0.26 ? "wiggle" : !still && near ? "bat" : "reset";
          // legible: a pounce-plan stand-off goes to the wiggle (its wait lines the body up), not a reset
          if (L && next === "reset" && P.plan === "pounce" && dist2d(playToy.pos, b.position) > L.pounce_min_m) next = "wiggle";
          c.seq = idx(next); startPhase(seq[c.seq], true); P.stalkStill = 0; P.dwell = undefined; P.committed = (P.committed ?? 0) + 1;
        }
      }
      // legible: head-down over the toy with nothing happening (tim: 6 s at 35-41 s without a swat): within 0.3 m and no
      // strike for L.swat_idle_s, a watch / stalk / held-back wiggle commits to a bat
      if (L && ["watch", "stalk"].includes(c.phase.name) || (L && c.phase.name === "wiggle" && c.phase.wait)) {
        if (dist2d(playToy.pos, b.position) < L.bat_standoff_m + 0.1 && t - Math.max(P.lastStrikeT ?? -1e9, P.swatArmT ?? (P.swatArmT = t)) > L.swat_idle_s) {   // (follows the bat stand-off)
          c.seq = idx("bat"); startPhase(seq[c.seq], true); c.phase.headDown = true; P.swatArmT = t; P.idleSwats = (P.idleSwats ?? 0) + 1;
        }
      } else P.swatArmT = undefined;
      // wiggle only at a toy that has been still >= 0.5 s with the cat lined up within ~15 deg; else hold the crouch (max 3 s)
      // damian: a pounce without a wiggle (the sequence skipped it, p 0.1) only when the toy moves within 0.25 m; else wiggle first
      if (c.phase.name === "pounce" && !c.phase.fromWiggle && !c.phase.checked) {
        c.phase.checked = true;
        if (!(t - P.stillSince < 0.3 && dist2d(playToy.pos, b.position) < 0.25)) { c.seq = idx("wiggle"); startPhase(seq[c.seq], true); }
      }
      // strikes miss (damian: bats within 1-3 mm read too perfect): per bat / pounce phase, p 0.2 at a still toy rising to
      // ~0.45 at >= 0.5 m/s; the aim (reach_target) lands 3-8 cm off, mostly behind the toy's motion (cats strike where the
      // prey was); the head keeps tracking the real toy. After a miss: a quick re-bat (p 0.5) or a short freeze and re-stalk.
      if ((c.phase.name === "bat" || c.phase.name === "pounce") && c.phase.miss === undefined) {
        const sp = Math.hypot(...(P.vel ?? [0, 0])), pm = 0.2 + 0.25 * Math.min(1, sp / 0.5);
        c.phase.miss = rng() < pm; P.strikes = (P.strikes ?? 0) + 1; P.lastStrikeT = t;
        if (c.phase.miss) {
          P.misses = (P.misses ?? 0) + 1; b.fx.snapFrom = t + 0.25; b.fx.snapUntil = t + 0.9;   // head snaps after the toy as the paw lands
          const m = 0.03 + 0.05 * rng(), a = sp > 0.05 ? Math.atan2(-P.vel[0], -P.vel[1]) + (rng() - 0.5) * 1.0 : rng() * 2 * Math.PI;
          c.phase.missOff = [m * Math.sin(a), m * Math.cos(a)];
          c.phase.left_s = Math.min(c.phase.left_s, 0.7 + 0.4 * rng());   // one swing, then the reaction
        }
      }
      // legible (sadie saw no strikes): a visible gather before a bat: 0.35-0.5 s still in the crouch (motion_tag crouch_gather;
      // never a tag with "pounce" in it: the controller turns those into its own 0.8 s wiggle + leap), then the swat; the camera
      // holds on it (tim). Not before a pounce (the controller always wiggles first), a head-down swat or a quick re-bat
      if (L && c.phase.name === "bat" && c.phase.gatherUntil === undefined) {
        const g = c.phase.headDown || c.phase.rebat ? 0 : uni(L.gather_s);
        c.phase.gatherUntil = t + g; c.phase.left_s += g;
        if (c.phase.miss && g > 0) { b.fx.snapFrom += g; b.fx.snapUntil += g; }   // the miss's head snap follows the (later) paw
      }
      // a pounce lasts until its leap has landed (tim, seed 13 46.4 s: the brain said "stand" mid-air)
      if (c.phase.name === "pounce" && b.ctlTag === "jump" && c.phase.left_s < 0.25) c.phase.left_s = 0.25;
      // legible: a bat waits (<= 1.5 s) until the controller is actually striking (the strike layer's tap comes from a sit, which
      // takes ~1 s to get into); a pounce lasts >= 1.3 s (the strike layer's pin holds) and while the controller is pinning
      if (L && c.phase.name === "bat" && b.ctlTag != null && !["bat", "bat_sit"].includes(b.ctlTag) && (c.phase.ctlWait3 ?? 0) < 1.5) { c.phase.ctlWait3 = (c.phase.ctlWait3 ?? 0) + dtO; c.phase.left_s += dtO; }
      // ... and once the controller is in it, the bat lasts >= tap_min_s: the strike layer's sit-down alone takes ~1 s (tim:
      // the phase ended mid sit-down and the cat stood back up without a tap)
      // strike (the controller taps from a sit: ctag bat_sit): re-approach before tapping a toy that has drifted out of the
      // seated reach (> bat stand-off + reapproach_m for 0.3 s): back to the stalk, which walks in to the stand-off and sits
      // again (tim's s9: hits stopped 6-9 cm short, the dangled toy keeps moving after the cat sits; jason: opt-in via strike)
      if (L && c.phase.name === "bat" && b.ctlTag === "bat_sit") {
        // tap at the toy's PAUSE (jason (a)): a cat watching a dangled lure strikes when it stops; while it moves the seated cat
        // waits (paw home, strike_wait to the controller), the bat extended by up to tap_wait_max_s
        // (tim s14 live: the demo dangle drifts at 0.03-0.15 m/s and almost never reads still, so the cat waited out every bout:
        // wait only for a FLICK (> tap_flick_mps), and at most tap_wait_max_s (jason: the tap fires within ~0.5 s regardless))
        const far = dist2d(playToy.pos, b.position) > L.bat_standoff_m + L.reapproach_m;
        const moving = t - P.stillSince < L.tap_still_s && Math.hypot(...(P.vel ?? [0, 0])) > L.tap_flick_mps;
        const flickWait = moving && (c.phase.waited ?? 0) < L.tap_wait_max_s;
        c.phase.tapWait = flickWait || far;   // (also out of reach: walked up to, never tapped at from the sit)
        if (flickWait) { c.phase.waited = (c.phase.waited ?? 0) + dtO; c.phase.left_s += dtO; }
        // (tim s12: only while the toy is STILL: a swinging toy keeps the cat waiting; one that pauses out of reach is walked up to.
        // Counting while it swung ended most bats in a re-approach before any pause, so few taps reached the screen)
        c.phase.farT = far && !moving ? (c.phase.farT ?? 0) + dtO : 0;
        if (c.phase.farT > 0.3) { c.seq = idx("stalk"); startPhase(seq[c.seq], true); P.reapproach = (P.reapproach ?? 0) + 1; }
      }
      if (L && c.phase.name === "bat" && ["bat_sit", "bat"].includes(b.ctlTag) && !c.phase.tapMin) { c.phase.tapMin = true; c.phase.left_s = Math.max(c.phase.left_s, L.tap_min_s); }
      // ?variety=batburst (tim 2026-11-27, jason / sadie QA #49 "no visible paw swipe": a bat bout was one ~0.45 s swipe, median bout 0.4-0.5 s):
      // once the controller is swatting, a fresh (non-re-bat) bat phase lasts for 2-3 swipes (0.9-1.4 s), a quick volley as real cats bat
      // ?variety=swatslow (tim 2026-11-27, kim / damian, paired with &legs=swatslow: the controller's ~1.0 s swat): a fresh bat phase lasts for
      // 2-3 whole swats (2.0-3.0 s) instead of batburst / bout's 0.9-1.8 s, which cut the second swat mid-cycle; marked as the burst so neither
      // re-budgets it; the phase's exits (the toy leaving, a pounce plan, toy_retreat, fear) are unchanged. Alone (without the leg mode) it
      // only gives 2-3 s bat phases of the default ~0.3 s swats, within the default bat bout (median 4 s)
      if (VAR.has("swatslow") && c.phase.name === "bat" && ["bat_sit", "bat"].includes(b.ctlTag) && !c.phase.burst && !c.phase.rebat && !c.phase.miss) { c.phase.burst = true; c.phase.left_s = (2 + Math.floor(2 * rng())) * 1.0 + 0.05; }
      if ((VAR.has("batburst") || VAR.has("bout")) && c.phase.name === "bat" && ["bat_sit", "bat"].includes(b.ctlTag) && !c.phase.burst && !c.phase.rebat && !c.phase.miss) { c.phase.burst = true; c.phase.left_s = Math.max(c.phase.left_s, VAR.has("bout") ? 0.9 + 0.9 * rng() : 0.9 + 0.5 * rng()); }
      if (L && c.phase.name === "pounce") { if (c.phase.pinMin === undefined) { c.phase.pinMin = true; c.phase.left_s = Math.max(c.phase.left_s, 1.3); }
        if (b.ctlTag === "pin" && c.phase.left_s < 0.2) c.phase.left_s = 0.2; }
      if (c.phase.miss && c.phase.left_s <= dtO + 1e-3) {
        if (rng() < 0.5) { c.seq = idx("bat"); startPhase(seq[c.seq], true); c.phase.left_s = Math.min(c.phase.left_s, 1.2); c.phase.rebat = true; }   // quick re-bat
        else { c.seq = idx("watch"); startPhase(seq[c.seq], true); c.phase.left_s = 0.4 + 0.4 * rng(); }                       // freeze, then re-stalk
      }
      // damian (via kim): the wiggle starts at a still (>= 0.3 s), lined-up toy; what releases the pounce is the prey moving
      // again: toy motion within 0.6 m during the wiggle (0.5-1.5 s) pounces at once; a toy that stays still is pounced at
      // the end of the wiggle (no re-stalk); motion beyond reach is the creep re-aim / break above
      if (c.phase.name === "wiggle") {
        const aF = b.facing ? Math.atan2(b.facing[0], b.facing[1]) : brg(playToy.pos), err = Math.abs(Math.atan2(Math.sin(brg(playToy.pos) - aF), Math.cos(brg(playToy.pos) - aF)));
        c.phase.held = c.phase.held ?? 0;
        // (handplay, g4 == g3: the wait for a settled, faced toy (up to 3 s) and this start's 0.5-1.5 s overrode the fixate; a twitch-fired
        // wiggle starts at once and lasts its fixate)
        if (!c.phase.on && c.phase.handFix != null) { c.phase.on = true; c.phase.wait = false; c.phase.onAt = t; c.phase.left_s = c.phase.handFix; }
        if (!c.phase.on) {
          const unmet = t - P.stillSince < 0.3 || err > 0.26;
          // legible: wait (crouch-freeze) until the controller has reached the crouch, at most 1 s and not counted against the
          // toy's 3 s budget (tim, seed 13 30.8 s: a wiggle that started while the body was still walking never showed)
          const notCrouched = L && b.ctlTag != null && !["crouch_watch", "pounce_wiggle"].includes(b.ctlTag) && (c.phase.ctlWait ?? 0) < 1;
          if (!unmet && notCrouched) { c.phase.ctlWait = (c.phase.ctlWait ?? 0) + dtO; c.phase.left_s += dtO; c.phase.wait = true; }
          // (boutfast: wait <= 1 s for a settled toy, then re-stalk)
          else if (unmet && c.phase.held < (VAR.has("boutfast") ? 1 : 3)) { c.phase.held += dtO; c.phase.left_s += dtO; c.phase.wait = true; }
          else if (unmet) { c.seq = idx("stalk"); startPhase(seq[c.seq], true); }   // kim: never wiggle at a toy that won't settle: re-stalk
          else { c.phase.on = true; c.phase.wait = false; c.phase.onAt = t; c.phase.left_s = VAR.has("boutfast") ? 0.6 + 0.4 * rng() : 0.5 + rng(); }   // (boutfast: the wiggle 0.6-1.0 s; the owner twitch at 0.4-0.8 s releases it sooner)
        } else {
          // legible: the wiggle's clock starts when the controller is actually wiggling (tim's kit: it was still decelerating or
          // blending out of the crouch for most of the brain's wiggle); at most 1 s of waiting
          if (L && b.ctlTag != null && b.ctlTag !== "pounce_wiggle" && (c.phase.ctlWait2 ?? 0) < 1) { c.phase.ctlWait2 = (c.phase.ctlWait2 ?? 0) + dtO; c.phase.left_s += dtO; c.phase.onAt = t; }
          // (boutfast: the twitch releases a pounce anywhere in the bout pounce range; the 0.6 m cap sat below BOUT_POUNCE_MIN_M, so a released pounce became a bat)
          const released = P.stillSince > c.phase.onAt + 0.1 && dist2d(playToy.pos, b.position) < (VAR.has("boutfast") ? BOUT_POUNCE_MAX_M : 0.6) && (!L || t - c.phase.onAt >= L.wiggle_min_s);
          if (released || c.phase.left_s <= dtO + 1e-3) {
            // damian: a toy that stayed still through the wiggle is pounced with p 0.6, else batted (within reach) or left
            let nx = released || rng() < (VAR.has("bout") ? BOUT_POUNCE_P : 0.6) ? "pounce" : dist2d(playToy.pos, b.position) < 0.45 ? "bat" : "reset";
            // legible (tim's strike kit): a pounce from inside paw reach is a hop in place (the leap is the distance minus the
            // fore paws' reach): within 0.5 m the cat bats instead, so the pounces it does make are forward leaps
            // (handplay: a twitch-fired wiggle pounces, a hop-pounce from 0.35 m too; a toy still for > 1 s is never pounced without a twitch)
            if (VAR.has("handplay") && c.phase.handPounce && dist2d(playToy.pos, b.position) >= 0.35 && dist2d(playToy.pos, b.position) <= BOUT_POUNCE_MAX_M) nx = "pounce";
            // (damian 4c3f913 / g6: 12-18 sequence pounces per seed vs 0-2 twitch-fired; with a hand-held wand the user's motion drives the
            // pounce) a sequence pounce needs a motion cue: the toy released during the wiggle or moving in the last 0.5 s
            if (VAR.has("handplay") && nx === "pounce" && !released && !c.phase.handPounce && t - P.stillSince > 0.5) nx = dist2d(playToy.pos, b.position) < 0.45 ? "bat" : "reset";
            const handHop = VAR.has("handplay") && c.phase.handPounce && nx === "pounce";
            if (L && !handHop && nx === "pounce" && dist2d(playToy.pos, b.position) < L.pounce_min_m) nx = "bat";
            // ?variety=bout (damian): beyond the leap's reach a capped leap lands short (a range bug, not a miss): keep stalking instead
            if (VAR.has("bout") && nx === "pounce" && dist2d(playToy.pos, b.position) > BOUT_POUNCE_MAX_M) nx = "stalk";
            if (VAR.has("bout") && !handHop && nx === "pounce" && dist2d(playToy.pos, b.position) < BOUT_POUNCE_MIN_M) nx = "bat";   // (a 0.08 m hop from 0.5 m reads as a twitch, not a pounce)
            c.seq = idx(nx); startPhase(seq[c.seq], true); c.phase.fromWiggle = true; if (handHop) c.phase.fromHand = true;
            if (nx === "pounce") { P.pounces = (P.pounces ?? 0) + 1; P.released = (P.released ?? 0) + (released ? 1 : 0); }
          }
        }
      }
    }
    let stalkGoal = null;
    if (playToy && (c.phase ? c.phase.tag : c.tag) === "stalk") {
      const dx = playToy.pos[0] - b.position[0], dz = playToy.pos[2] - b.position[2], d = Math.hypot(dx, dz);
      // legible: the goal sits 0.35 m short of the toy, so between 0.4 and ~0.45 m it is inside the controller's arrive
      // tolerance: the cat stood still with a goal (no dwell commit, no body re-aim). Within 0.5 m count it as arrived.
      // (stand-off: pounce plan ~0.65 m; bat plan ~0.24 m pelvis-to-toy: the SEATED body sits further back than the crouch, so
      // at 0.31 m the seated paw stopped ~9 cm short (tim v6); at 0.22 m the crouch tap had the toy under the chest)
      const sOff = L ? (c.play?.plan === "pounce" ? L.pounce_standoff_m : L.bat_standoff_m) : 0.35;
      // (follow: for 1.2 s after the toy leaves, a goal 0.45 m short of it, whatever the plan's stand-off; under bout a 0.55-0.80 m toy otherwise
      // latched a hold and the cat stayed put: follow gate g1, package follow rate 23 -> 9 %; with bout only: default play keeps the plan's stand-off and
      // the stalk pace, g2 default follow rate fell 87 -> 62 % with the 0.45 m goal; g1 (v1) default 87 / 70 %, g2 (v2) package 61 / 53 %)
      // (handplay chase, see the escape rule) a goal 0.45 m short of the toy, out of bat range (g11: at 0.30 m the cat arrived and batted, pursue
      // 53 %, bat ticks after a sweep 1289 -> 2043)
      if (VAR.has("handplay") && (c.play?.hand?.chaseUntil ?? -1) > t && d > 0.5) stalkGoal = [playToy.pos[0] - (dx / d) * 0.45, 0, playToy.pos[2] - (dz / d) * 0.45];
      else if (VAR.has("follow") && VAR.has("bout") && (c.play?.followUntil ?? -1) > t && d > 0.5) stalkGoal = [playToy.pos[0] - (dx / d) * 0.45, 0, playToy.pos[2] - (dz / d) * 0.45];
      else if (d > (L ? sOff + (c.play?.plan === "pounce" ? 0.15 : 0.1) : 0.4)) stalkGoal = [playToy.pos[0] - (dx / d) * sOff, 0, playToy.pos[2] - (dz / d) * sOff];
      else if (c.play?.size === "medium" && d > 0.3) {
        // a creep re-aim: 1-3 slow steps toward the new bearing, ended once lined up (< 15 deg), after 0.6 s or 10 cm (kim's
        // review: an unbounded creep walks the cat onto the toy), then re-anchored; never closer than ~0.25 m
        const P = c.play, aF = b.facing ? Math.atan2(b.facing[0], b.facing[1]) : Math.atan2(dx, dz);
        const err = Math.abs(Math.atan2(Math.sin(Math.atan2(dx, dz) - aF), Math.cos(Math.atan2(dx, dz) - aF)));
        if (!P.creep) P.creep = { t0: t, from: [...b.position] };
        if (err > 0.26 && t - P.creep.t0 < 0.6 && dist2d(b.position, P.creep.from) < 0.1)
          stalkGoal = [b.position[0] + (dx / d) * 0.05, 0, b.position[2] + (dz / d) * 0.05];
        else { P.anchor = [...playToy.pos]; P.size = "small"; P.creep = null; }
      }
    }
    // ?variety=bout (tim 2026-11-27): an arrived stalk (no goal) is a HOLD at the stand-off. Sent without a goal, mm_controller's play rule
    // "stalk straight at the toy, stop ~30 cm short" walked the cat from the pounce stand-off (0.65 m) to ~0.35 m, inside pounce_min_m, so
    // the wiggle ended in a bat, never a pounce (owner gate o1: 0.8 pounces / 3 min)
    // (a separate holdGoal: !stalkGoal below still means "arrived / still" for the dwell commit)
    // (kim's review: latched once at arrival, not the body's current position each tick, which would creep with root drift and the foot-plant
    // shuffle; cleared when the stalk ends or a stalk goal returns)
    const inStalk = VAR.has("bout") && playToy && (c.phase ? c.phase.tag : c.tag) === "stalk";
    if (c.play && (!inStalk || stalkGoal)) c.play.holdAt = null;
    if (c.play && inStalk && !stalkGoal && !c.play.holdAt) c.play.holdAt = [b.position[0], 0, b.position[2]];
    const holdGoal = inStalk && !stalkGoal ? c.play?.holdAt ?? null : null;
    if (c.play) c.play.lastStill = !!c.phase && c.phase.name === "stalk" && !stalkGoal;
    if (playToy && c.play && c.play.size !== "large" && !stalkGoal) { c.play.anchor = [...playToy.pos]; c.play.creep = null; }   // lined up again: new anchor
    if (playToy) look = [playToy.pos[0], 0.05, playToy.pos[2]];   // the head tracks the toy every frame (micro caps +-70 deg)
    if (!look && c.action === "SOCIAL" && b.user) look = [b.user[0], 0.9, b.user[2]];
    let facing = !moving && c.spot?.facing ? [...c.spot.facing] : null, greetPhase = null;
    if (c.sitAt !== undefined && t >= c.sitAt && c.tag === "stand") c.tag = "sit_near"; // petted standing -> sits down
    // look target beyond the head's +-80 deg (micro layer): turn the body (kim's controller) to within ~40 deg of it,
    // held while that look lasts; only in upright stationary actions (no turning while lying, held, eating...)
    if (!moving && look && b.facing && ["SIT_WATCH", "STAND_ALERT", "SOCIAL", "EXPLORE"].includes(c.action) && !c.greet) {
      const tx = look[0] - b.position[0], tz = look[2] - b.position[2], tl = Math.hypot(tx, tz);
      if (!b.lookTurn || b.lookTurn.until !== b.fx.lookUntil) {
        const aT = Math.atan2(tx, tz), aF = Math.atan2(b.facing[0], b.facing[1]), err = Math.atan2(Math.sin(aT - aF), Math.cos(aT - aF));
        b.lookTurn = tl > 0.2 && Math.abs(err) > 1.4 ? { until: b.fx.lookUntil, yaw: aT - Math.sign(err) * 0.7 } : { until: b.fx.lookUntil, yaw: null };
      }
      if (b.lookTurn.yaw !== null) c.turnedFacing = [Math.sin(b.lookTurn.yaw), Math.cos(b.lookTurn.yaw)];
    } else if (!look) b.lookTurn = null;
    // once turned, stay turned for the rest of the bout (kim: flipping desired_facing >40 deg makes the cat stand
    // and re-sit each time; a cat that turned to look at you doesn't swivel back when the glance ends)
    if (!moving && c.turnedFacing && !c.greet) facing = c.turnedFacing;
    // PLAY: the body follows the toy (blind review: "toy goes lower left, the cat doesn't turn"); re-aim only when it is
    // > 25 deg off, then hold, so the controller isn't asked to swivel on every twitch of the dangle
    if (playToy && !stalkGoal) {
      const tx = playToy.pos[0] - b.position[0], tz = playToy.pos[2] - b.position[2];
      if (Math.hypot(tx, tz) > 0.12) {
        const aT = Math.atan2(tx, tz), aH = c.playYaw ?? (b.facing ? Math.atan2(b.facing[0], b.facing[1]) : aT);
        if (c.playYaw === undefined || Math.abs(Math.atan2(Math.sin(aT - aH), Math.cos(aT - aH))) > 0.44) c.playYaw = aT;
        // (the controller faces the toy itself during play, so the weathervane fix lives in its crouch pivot: commit time,
        // no pivot onto a toy under the chest; a brain-side deadband here measured bit-identical)
      }
      if (c.playYaw !== undefined) facing = [Math.sin(c.playYaw), Math.cos(c.playYaw)];
    }
    if (c.greet) { // sniff -> rub (standing) -> sit angled to the viewer, slow blink after a moment
      const g = config.demo.greet, el = t - c.greet.t0;
      greetPhase = el < g.sniff_s ? "sniff" : el < g.sniff_s + g.rub_s ? "rub" : "sit";
      c.tag = greetPhase === "sit" ? "sit_near" : greetPhase === "sniff" ? "sniff" : "head_bunt"; // kim's sniff / cheek-rub motions
      if (greetPhase === "sit" && facing) { const a = (g.sit_angle_deg * Math.PI) / 180, [fx, fz] = facing; facing = [fx * Math.cos(a) + fz * Math.sin(a), -fx * Math.sin(a) + fz * Math.cos(a)]; }
      if (!c.greet.blinked && el > g.sniff_s + g.rub_s + g.blink_after_s) { c.greet.blinked = true; b.fx.narrowUntil = Math.max(b.fx.narrowUntil, t + 1.8); }
    }
    // Idle filler (sadie #2: "standing frozen ... a real cat would sit, sniff, look around or wash"). Wherever the brain
    // only says "stand" while stationary (the settle before lying down, SIT_WATCH's stand-up shift, the resettle,
    // STAND_ALERT), the stand becomes a sequence: a beat of standing, then sniffing the floor and looking around in
    // turn (look targets within +-70 deg, so the head turns but the body stays put), then a sit if the stand goes on
    // (not in the settle: lying follows it). Event looks (name call, noises) keep priority. Per bout / phase state.
    // legible: visible micro-life in a sit / loaf every 5-10 s (jason: don't make sits restless; no posture change):
    // a look-around (head only, < 70 deg), a slow blink (at the viewer if present), a tail sweep or a weight shift
    // (b.fx.tailSweepAt / b.fx.shiftAt + events_out, for micro.js)
    if (L && !moving && !c.phase && !c.greet && !playToy && L.micro_actions.includes(c.action)) {
      const M = c.micro ?? (c.micro = { next: t + uni(L.micro_every_s), last: null });
      if (t >= M.next && t >= b.fx.lookUntil) {
        const kinds = c.action === "LOAF" ? ["look", "blink", "tail"] : ["look", "blink", "tail", "shift"];
        let k = kinds[Math.floor(rng() * kinds.length)]; if (k === M.last) k = kinds[(kinds.indexOf(k) + 1) % kinds.length]; M.last = k;
        if (k === "look") {
          const f = b.facing ?? [0, 1], a0 = Math.atan2(f[0], f[1]) + (rng() < 0.5 ? -1 : 1) * (0.5 + 0.7 * rng());
          b.fx.lookTarget = [b.position[0] + 1.5 * Math.sin(a0), 0.3 + 0.6 * rng(), b.position[2] + 1.5 * Math.cos(a0)]; b.fx.lookUntil = t + 1.5 + 1.5 * rng();
        } else if (k === "blink") {
          if (b.user) { b.fx.lookTarget = [b.user[0], 0.9, b.user[2]]; b.fx.lookUntil = t + 2.5; }
          b.fx.narrowUntil = Math.max(b.fx.narrowUntil, t + 2); events_out.push("slow_blink");
        } else if (k === "tail") { b.fx.tailSweepAt = t; events_out.push("tail_sweep"); }
        else { b.fx.shiftAt = t; events_out.push("weight_shift"); }
        M.next = t + uni(L.micro_every_s);
      }
    }
    let tagOut = c.phase ? c.phase.tag : c.tag;
    if (c.phase?.wait) tagOut = "stalk";   // wiggle held back: stay in the crouch
    if (L && c.phase?.gatherUntil !== undefined && t < c.phase.gatherUntil) tagOut = "crouch_gather";   // the strike's gather
    // (kim 2026-11-20, jason: batfront's kit read wiggles as swats): on the tick a bat phase starts its gather isn't decided yet, so a
    // bare "bat" went out for one tick; the controller started swiping on it and played the swat through the whole gather (paw up to
    // 12 cm, right after the wiggle). An undecided gather counts as gathering
    if (L && c.phase?.name === "bat" && c.phase.gatherUntil === undefined && !c.phase.headDown && !c.phase.rebat) tagOut = "crouch_gather";
    if (!moving && !jumpWp && !c.greet && !playToy && c.sitAt === undefined && tagOut === "stand"
        && ["SLEEP", "LOAF", "SIT_WATCH", "STAND_ALERT"].includes(c.action)) {
      const key = c.phase ?? c;
      const I = key.idle ?? (key.idle = { t0: t, seg: "stand", until: t + 1.0 + rng(), look: null });
      if (t >= I.until) {
        const settle = !!c.phase && (c.action === "SLEEP" || c.action === "LOAF"), alert = c.action === "STAND_ALERT";
        if (!settle && t - I.t0 > (alert ? 5 : 7)) { I.seg = "sit"; I.until = Infinity; }
        else {
          const sniff = !alert && I.seg !== "sniff" && rng() < 0.65;
          I.seg = sniff ? "sniff" : "look"; I.until = t + (sniff ? 2.2 + 1.6 * rng() : 1.5 + 1.5 * rng());
          if (!sniff) { const f = b.facing ?? [0, 1], a0 = Math.atan2(f[0], f[1]) + (2 * rng() - 1) * 1.2;
            I.look = [b.position[0] + 1.5 * Math.sin(a0), 0.25 + 0.6 * rng(), b.position[2] + 1.5 * Math.cos(a0)]; }
        }
      }
      if (I.seg === "sniff" || I.seg === "sit") tagOut = I.seg;
      if (I.seg === "look" && !look) look = I.look;
    }
    // ?variety=sniffbreak (kim 2026-11-23, sadie #17 "the slipper sniff reads frozen"; v2 after sadie #20 "no head dips, no steps; a real
    // sniff: the head dips and lifts, small steps forward, ears on the thing"). At the EXPLORE spot the hold becomes a cycle:
    //   sniff 2.5-4 s (the controller's sniff: head down, nose twitches, neck reach; EXPLORE's other hold tag explore_paw has no
    //   controller action and played as a plain stand, so v1's breaks were invisible) -> look up 1-1.5 s at a point 0.6-1 m ahead
    //   (head lifts toward the thing; ear_orient) -> a 6-10 cm step forward (8 cm clear of furniture; skipped if blocked) -> sniff.
    //   The head must stay out of furniture (sadie: head inside the ottoman seat): if the nose point (0.2 m ahead) is over a box
    //   that is taller than 5 cm, the cycle first steps 8 cm back. ?variety=sniffbreak,sniffstill keeps the cat in place
    let stepGoal = null;
    if (VAR.has("sniffbreak") && !moving && c.action === "EXPLORE" && !c.phase && !c.greet && !playToy && (tagOut === "sniff" || tagOut === "explore_paw")) {
      const f = b.facing ?? [0, 1], obs = config.obstacles ?? [];
      const clr = (g) => obs.every((o) => Math.hypot(Math.max(o.min[0] - g[0], 0, g[0] - o.max[0]), Math.max(o.min[2] - g[2], 0, g[2] - o.max[2])) > 0.08)
        && frontClear(g, f) === g;   // (the forepaws, ~15 cm ahead, must stay out of low furniture too)
      const nose = [b.position[0] + 0.2 * f[0], b.position[2] + 0.2 * f[1]];
      const noseIn = obs.some((o) => (o.max[1] ?? 1) > 0.05 && nose[0] > o.min[0] - 0.03 && nose[0] < o.max[0] + 0.03 && nose[1] > o.min[2] - 0.03 && nose[1] < o.max[2] + 0.03);
      const S = c.sb ?? (c.sb = { seg: "sniff", until: t + 2.5 + 1.5 * rng() });
      // (the controller eases to a stop over the last ~5 cm before a goal, so a 6-10 cm goal was barely walked: 0-2 cm per step,
      // timing out. The goal is placed 6 cm beyond the step and the step ends once the cat has moved d)
      // (a forward step blocked by furniture, e.g. sniffing the slippers at their edge (tim's sniffbreak5), tries 45 / 90 deg to
      // either side, nearer side first, so the cat shuffles along the object instead of standing still)
      const stepTo = (d) => {
        const a0 = Math.atan2(f[0], f[1]), sgn = rng() < 0.5 ? 1 : -1;
        // (+-45 deg only: a 90 deg sideways step made the controller turn the body 90 deg at once and the turning clip reared the cat up,
        // pelvis 0.22 -> 0.14 m: sadie #26 "a turn that tips the body nearly vertical, then a fat blob")
        for (const da of d < 0 ? [0] : [0, sgn * 0.79, -sgn * 0.79]) {
          const u = [Math.sin(a0 + da), Math.cos(a0 + da)], g = clampToRooms([b.position[0] + d * u[0], 0, b.position[2] + d * u[1]]);
          if (!(d < 0 || clr(g))) continue;
          // (goal 4 cm past the step, the step ends 2 cm short: the controller decelerates a few cm after the switch back to sniff, and
          // tim's nosedown2 log measured 10-18 cm steps for a 6-10 cm target)
          S.from = [...b.position]; S.d = Math.max(0.03, Math.abs(d) - 0.02); const e = Math.sign(d) * (Math.abs(d) + 0.04);
          return clampToRooms([b.position[0] + e * u[0], 0, b.position[2] + e * u[1]]);
        }
        return null; };
      if (noseIn && S.seg === "sniff" && !S.backed) { const g = stepTo(-0.08); S.backed = true; if (g) { S.seg = "step"; S.goal = g; S.until = t + 1.5; } }
      if (t >= S.until || (S.seg === "step" && S.from && dist2d(b.position, S.from) >= S.d)) {
        if (S.seg === "sniff") {
          const a0 = Math.atan2(f[0], f[1]) + (2 * rng() - 1) * 0.5, d = 0.6 + 0.4 * rng();
          S.seg = "look"; S.until = t + 1 + 0.5 * rng(); S.look = [b.position[0] + d * Math.sin(a0), 0.15 + 0.2 * rng(), b.position[2] + d * Math.cos(a0)]; events_out.push("ear_orient");
        } else if (S.seg === "look" && !VAR.has("sniffstill") && rng() < 0.7) {
          const g = noseIn ? null : stepTo(0.06 + 0.04 * rng());
          if (g) { S.seg = "step"; S.goal = g; S.until = t + 1.5; } else { S.seg = "sniff"; S.until = t + 2.5 + 1.5 * rng(); }
        } else { S.seg = "sniff"; S.until = t + 2.5 + 1.5 * rng(); S.backed = false; }
      }
      tagOut = S.seg === "look" ? "stand" : S.seg === "step" ? "walk" : "sniff";
      if (S.seg === "look" && !look) look = S.look;
      if (S.seg === "step") stepGoal = [...S.goal];
    }
    return {
      action: c.action,
      motion_tag: tagOut,
      locomotion_goal: stalkGoal ?? holdGoal ?? stepGoal ?? (moving && c.goal ? [...c.goal] : null),
      desired_speed: stalkGoal ? (VAR.has("handplay") && (c.play?.hand?.chaseUntil ?? -1) > t ? 0.45 : VAR.has("follow") && VAR.has("bout") && (c.play?.followUntil ?? -1) > t ? 0.35 : c.play?.size === "medium" && dist2d(playToy.pos, b.position) <= 0.4 ? 0.1 : 0.15) : stepGoal ? 0.12 : moving ? c.speed ?? cfg.speed_mps : 0,
      desired_facing: facing,
      strike_wait: !!(c.phase?.name === "bat" && c.phase.tapWait),   // (strike: hold the seated tap until the toy pauses)
      turn_first: c.action === "LOCOMOTE" && t - (b.fx.walkOffAt ?? -1e9) < 4,   // kim: the pet walk-off turns round first, then goes (sadie "sprawled legs as it bolts")
      then_action: thenAction(c, moving),  // kim: the arrival posture, so a sit / lie can start in the last strides
      then_facing: moving && b.pending?.spot?.facing ? [...b.pending.spot.facing] : null, // ... and the facing it ends in
      greeting: !!(c.greet || b.pending?.greet), // viewer: hold the camera still while the cat comes to say hello
      look_target: playToy ? [playToy.pos[0], 0.05, playToy.pos[2]] : look ? [...look] : null,
      reach_target: playToy ? [playToy.pos[0] + (c.phase?.missOff?.[0] ?? 0), 0.03, playToy.pos[2] + (c.phase?.missOff?.[1] ?? 0)] : null, // kim: pounce / bat aim here (offset on a miss)
      strike_miss: !!(playToy && c.phase?.miss),   // the wand doesn't react to a missed strike (interact.js)
      play_strikes: c.play ? { strikes: c.play.strikes ?? 0, misses: c.play.misses ?? 0, pounces: c.play.pounces ?? 0, hits: c.play.hits ?? 0 } : null,
      jump: jumpWp ? { to: [...jumpWp.jump] } : null, // kim's controller: hold until it reports arrived
      support_y: b.surface ? b.surface.perch.y : 0,
      relocate: takeRelocate(), // one tick: [x,0,z] where the person put the cat down (lifted off a perch)
      overlays: { ...overlays(c, cfg, t), greet: greetPhase },
      events_out,
      // debug (not part of the controller contract)
      debug: { hour: hour(), phase: c.phase?.name ?? null, posture: c.phase ? c.phase.cls : c.cls ?? config.classes[c.action],
        bout_left_s: c.phase ? c.phase.left_s : c.boutLeft_s, bout_s: c.bout_s, pending: b.pending?.action ?? null,
        spot: c.spot?.name ?? null, novelty: { ...b.novelty },
        path_left: c.path?.length ?? 0, drives: { ...drives }, utilities: { ...b.utilities } },
    };
  }

  // nearest point inside the walkable rooms (and outside furniture), 10 cm from the walls
  function clampToRooms(p) {
    const rooms = config.rooms ?? [];
    if (!rooms.length) return [p[0], 0, p[2]];
    let best = null, bd = Infinity;
    for (const r of rooms) {
      const q = [Math.min(r.max[0] - 0.1, Math.max(r.min[0] + 0.1, p[0])), 0, Math.min(r.max[1] - 0.1, Math.max(r.min[1] + 0.1, p[2]))];
      const d = Math.hypot(q[0] - p[0], q[2] - p[2]);
      if (d < bd) { bd = d; best = q; }
    }
    for (const o of config.obstacles ?? []) { // inside furniture: push out along the shorter axis
      if (best[0] > o.min[0] && best[0] < o.max[0] && best[2] > o.min[2] && best[2] < o.max[2]) {
        const dx = Math.min(best[0] - o.min[0], o.max[0] - best[0]), dz = Math.min(best[2] - o.min[2], o.max[2] - best[2]);
        if (dx < dz) best[0] = best[0] - o.min[0] < o.max[0] - best[0] ? o.min[0] - 0.1 : o.max[0] + 0.1;
        else best[2] = best[2] - o.min[2] < o.max[2] - best[2] ? o.min[2] - 0.1 : o.max[2] + 0.1;
      }
    }
    return best;
  }
  function takeRelocate() { const r = b.relocate ?? null; b.relocate = null; return r; }

  // ---------------------------------------------------------------- micro-behaviour overlays (behavior.md §6)
  function overlays(c, cfg, t) {
    const a = c.action, fear = drives.fear ?? 0, ann = drives.annoyance ?? 0;
    const tail_mode = fear > 0.6 ? "puffed" : ann > 0.7 ? "lash" : ann > 0.25 || a === "PLAY" ? "tip_flick"
      : a === "SOCIAL" || (a === "LOCOMOTE" && (b.pending?.action === "EAT" || b.pending?.action === "SOCIAL")) ? "up_hook" : a === "LOCOMOTE" ? "sway" : a === "SIT_WATCH" ? "wrapped"
      : a === "SLEEP" || a === "LOAF" || a === "HIDE" ? "curled" : a === "HELD" ? "dangle" : "rest";
    const ears = fear > 0.5 || t < (b.fx.earsBackUntil ?? -1) ? "flat" : ann > 0.5 ? "sideways" : t < (b.fx.headPushUntil ?? -1) + 0.6 ? "petted" : t < b.fx.lookUntil ? "orient"
      : a === "EXPLORE" || a === "SIT_WATCH" || a === "STAND_ALERT" || a === "PLAY" ? "forward" : "relaxed";
    return {
      ear_L: ears, ear_R: ears,
      eyelid: a === "SLEEP" ? 0 : t < (b.fx.slitUntil ?? -1) ? 0.15 : t < b.fx.narrowUntil ? 0.5 : a === "LOAF" ? 0.4 : 1, // 1 = open; slits while head-petted
      slow_blink: t < b.fx.narrowUntil,
      blink_boost: t < b.fx.slowBlinkUntil, // half-blink rate raised after a user slow blink (Humphrey 2020)
      pupil: fear > 0.4 ? 1 : a === "PLAY" ? 0.87 : a === "EXPLORE" || a === "SOCIAL" ? 0.4 : 0.17, // fear: 0.68 of the iris; play capped ~0.6 (damian) // half-width/iris radius = 0.05+0.7p: neutral 0.17 (~1/3 width), explore/social 0.33, play/fear 0.75
      look_snap: t >= (b.fx.snapFrom ?? 1e9) && t < (b.fx.snapUntil ?? -1),   // after a missed strike: a fast head turn after the toy
      tail_up: tail_mode === "up_hook" || (petOn && t < (b.fx.tailUpUntil ?? -1)) ? 1 : 0, // kim's controller blends its relaxed carriage toward up+hook
      ...(petOn ? { back_arch: t < (b.fx.backArchUntil ?? -1) ? 1 : 0 } : {}),   // ?pet=1: back stroked, content: rump up into the hand (micro.js)
      tail_mode, tail_amp: tail_mode === "lash" ? 1 : tail_mode === "tip_flick" ? 0.4 : tail_mode === "sway" ? 0.5 : 0.2,
      head_tilt: t < b.fx.headTiltUntil ? 0.25 : 0,
      breath_rate: cfg.breath_per_min ?? 25,
      purr: t < b.fx.purrUntil,
      // content + petted, but only sitting on something soft (damian P2-4: kneading while standing on wood read as a
      // dog's "give paw"); not LOAF (kim: forepaws tucked under the chest)
      knead: t < b.fx.purrUntil && (a === "SOCIAL" || a === "SIT_WATCH") && /sit/.test(c.phase ? c.phase.tag : c.tag) && (b.soft || !!b.surface),
      head_push: t < (b.fx.headPushUntil ?? -1), // petted on the head: push the head up into the hand (micro.js)
    };
  }

  // ---------------------------------------------------------------- the viewer (kim 2026-11-20, jason: ?viewer=1, opt-in)
  // sense.viewer = { pos: [x, y, z] camera (unclamped, y = height), v_toward?: m/s toward the cat, kb?: keyboard-driven }
  // (viewer_brain.js, tim). Notice (< notice_m: head / eyes / ears to the camera, re-glances), come over (still + low + in
  // range; "low" = camera <= low_h 0.9 m: the free camera stays >= 0.8 m, jason: a curved walk to ~0.45 m, sniff / sit near), rush -> the existing startle, pushy -> ears back + a short retreat.
  // Floor clicks arrive as b.event("call", {pos}). Numbers: config.viewer. Without opts.viewer nothing here runs.
  const VW = opts.viewer ? config.viewer : null;
  b.vw = { inside: false, nextGlance: 0, stillFor: 0, lastPos: null, vt: 0, lastCome: -1e9, lastBack: -1e9, lastRush: -1e9, chk: 0, blinkAt: null };
  const U_ = (r) => r[0] + rng() * (r[1] - r[0]);
  function viewerReact(sense, dt) {
    if (!VW || !sense.viewer?.pos || !b.current) return;
    const W = b.vw, t = b.simTime_s, vp = sense.viewer.pos, c = b.current, a = c.action;
    const d = dist2d(b.position, vp), h = vp[1];
    // speed: the camera's own track (brain side), v_toward from the viewer when it sends one
    const sp = W.lastPos && dt > 0 ? Math.hypot(vp[0] - W.lastPos[0], vp[2] - W.lastPos[2]) / dt : 0;
    const vtOwn = W.lastPos && dt > 0 ? (dist2d(b.position, W.lastPos) - d) / dt : 0;
    W.lastPos = [...vp]; W.spd = (W.spd ?? 0) + (sp - (W.spd ?? 0)) * Math.min(1, dt / 0.2);
    W.vt += ((sense.viewer.v_toward ?? vtOwn) - W.vt) * Math.min(1, dt / 0.2);
    let vt = W.vt; if (sense.viewer.kb && opts.viewer_kb === false) vt = 0;   // ?viewer_kb=0: keyboard moves don't count
    // (habituate: the current fear scale for viewer-made scares, rushes and pushes alike; each one counts (pushes 0.5), half-life HAB_HALF_S)
    const habScale = () => { if (!VAR.has("habituate")) return 1; W.hab = (W.hab ?? 0) * Math.pow(0.5, (t - (W.habT ?? t)) / HAB_HALF_S); W.habT = t; return Math.max(HAB_MIN, Math.pow(HAB_K, W.hab)); };
    const asleep = a === "SLEEP";
    const busy = ["HELD", "EAT", "DRINK"].includes(a) || (a === "PLAY" && c.phase && c.phase.name !== "watch") || !!c.greet;
    // viewer-made fear fades after calm_s without a rush / push (tau fear_tau_s, down to fear_floor): the drive's own half-life is
    // hours, and a chased cat otherwise hid for the rest of the session (headless: HIDE 58% of the time)
    if (t - Math.max(W.lastRush, W.lastBack) > VW.calm_s && (drives.fear ?? 0) > VW.fear_floor) drives.fear = Math.max(VW.fear_floor, drives.fear * Math.exp(-dt / VW.fear_tau_s));
    // rush -> startle (the existing one: fear spike, puffed, flat ears, flees / ends the action); repeats stack fear
    // (?variety=nostutter: a cat already walking away from the viewer keeps its walk: a back-off / startle re-planned it
    // every 1-3 s while a pushy viewer followed, walk -> stand -> walk stutter; fear / ears / vocal still react)
    const fleeing = VAR.has("nostutter") && a === "LOCOMOTE" && (() => { const g = b.current?.path?.[b.current.path.length - 1] ?? b.current?.spot?.pos; if (!g) return false;
      const p = b.position, gx = (g.p ?? g)[0] - p[0], gz = (g.p ?? g)[2] - p[2], vx = p[0] - vp[0], vz = p[2] - vp[2]; return gx * vx + gz * vz > 0.3 * Math.hypot(gx, gz) * Math.hypot(vx, vz); })();
    if (fleeing && vt > VW.rush_mps && d < VW.rush_m && t - W.lastRush > VW.rush_cooldown_s) { W.lastRush = t; (bump("fear", VW.back_fear * habScale()), VAR.has("habituate") && (W.hab += 0.5)); b.fx.earsBackUntil = t + 2.5; emit("viewer_startle"); return; }
    if (fleeing && vt > VW.push_mps && d < VW.push_m && t - W.lastBack > VW.back_cooldown_s) { W.lastBack = t; (bump("fear", VW.back_fear * habScale()), VAR.has("habituate") && (W.hab += 0.5)); b.fx.earsBackUntil = t + 2.5; return; }
    if (!busy && vt > VW.rush_mps && d < VW.rush_m && t - W.lastRush > VW.rush_cooldown_s) {
      W.lastRush = t; if (!W.startleAt) { W.startleAt = t; W.peekAt = t + U_(VW.peek_s); W.peeked = false; W.returnAt = null; }
      // ?variety=habituate (kim 2026-11-23, jason: "a real cat stops hiding from a calm, familiar person"): each viewer startle counts
      // toward habituation (half-life HAB_HALF_S); the startle's fear spike shrinks by HAB_K per recent startle (>= HAB_MIN), so the
      // first rush still sends the cat to cover, and a viewer who keeps lunging harmlessly gets a flinch and a back-off instead
      if (VAR.has("habituate")) { b.fx.startleScale = habScale(); W.hab += 1; }
      emit("viewer_startle"); b.event("startle"); return;
    }
    // after a viewer startle (jason, sadie QA #7): a peek back at the camera after peek_s (head round the cover, ears), then, if the
    // viewer stays calm, a cautious return after return_after_s: a slow walk out to a watchful stand return_m from the viewer
    if (W.startleAt) {
      if (t - W.startleAt > 90) W.startleAt = null;
      else if (!W.peeked && t >= W.peekAt && !["HELD", "EAT", "DRINK"].includes(a)) {
        W.peeked = true; const dur = U_(VW.peek_look_s); b.fx.lookTarget = [vp[0], clamp(h, 0.1, 1.7), vp[2]]; b.fx.lookUntil = Math.max(b.fx.lookUntil, t + dur);
        emit("ear_orient"); emit("viewer_peek"); W.returnAt = t + U_(VW.return_after_s);
      } else if (W.peeked && W.returnAt != null && t >= W.returnAt && t - Math.max(W.lastRush, W.lastBack) > VW.calm_s && (a === "HIDE" || a === "STAND_ALERT")) {
        W.startleAt = null; const p = b.position, dx = p[0] - vp[0], dz = p[2] - vp[2], dd = Math.hypot(dx, dz) || 1;
        if (dd > VW.return_m + 0.3) {
          const target = clampToRooms([vp[0] + (dx / dd) * VW.return_m, 0, vp[2] + (dz / dd) * VW.return_m]);
          finish("viewer:return"); b.pending = { action: "STAND_ALERT", spot: { name: "viewer_return", kinds: [], pos: target, facing: [-dx / dd, -dz / dd] } };
          beginWalk(b.pending.spot, pathTo(target), "STAND_ALERT"); b.current.speed = VW.return_speed_mps; emit("viewer_return"); return;
        }
      }
    }
    // pushy approach -> ears back, a short retreat, then a watchful stand facing the viewer
    if (!busy && !asleep && vt > VW.push_mps && d < VW.push_m && t - W.lastBack > VW.back_cooldown_s && (interruptible() || a === "LOCOMOTE")) {
      W.lastBack = t; (bump("fear", VW.back_fear * habScale()), VAR.has("habituate") && (W.hab += 0.5)); b.fx.earsBackUntil = t + 2.5;
      const dx = b.position[0] - vp[0], dz = b.position[2] - vp[2], dd = Math.hypot(dx, dz) || 1;
      const target = clampToRooms([b.position[0] + (dx / dd) * VW.back_m, 0, b.position[2] + (dz / dd) * VW.back_m]);
      finish("viewer:back_off"); b.pending = { action: "STAND_ALERT", spot: { name: "back_off", kinds: [], pos: target, facing: [-dx / dd, -dz / dd] } };
      beginWalk(b.pending.spot, pathTo(target), "STAND_ALERT"); emit("viewer_back_off"); return;
    }
    // notice: entering the notice range turns the head soon; then glances every few s while the viewer stays near
    const inside = d < VW.notice_m; if (inside && !W.inside) W.nextGlance = t + U_(VW.react_s); W.inside = inside;
    if (inside && !asleep && !busy && t >= W.nextGlance && t >= b.fx.lookUntil) {
      const task = ["GROOM", "EXPLORE"].includes(a) || c.phase?.name === "sniff";
      if (task && rng() < VW.ignore_task_p) W.nextGlance = t + U_(VW.glance_every_s);
      else { const dur = U_(VW.look_s); b.fx.lookTarget = [vp[0], clamp(h, 0.1, 1.7), vp[2]]; b.fx.lookUntil = t + dur; emit("ear_orient"); emit("viewer_noticed");
        W.nextGlance = t + dur + U_(VW.glance_every_s); }
    }
    // sadie QA #6 ("a still photo": sat back to the viewer 33 s): in sits / loafs an occasional glance back at the camera from any
    // distance (head + ears, far_look_s, every far_every_s), and the sit / loaf is turned to within face_within_deg of the viewer
    // when it would face more than face_turn_deg away; at spots with their own facing (window, cat tree: nearly every headless sit)
    // only by up to spot_turn_deg, a 3/4 view that still faces the window
    const restA = a === "SIT_WATCH" || a === "LOAF";
    if (restA && !inside && !busy && t >= b.fx.lookUntil) {
      if (W.farNext == null || W.farFor !== c) { W.farNext = t + U_(VW.far_every_s); W.farFor = c; }
      else if (t >= W.farNext) { b.fx.lookTarget = [vp[0], clamp(h, 0.1, 1.7), vp[2]]; b.fx.lookUntil = t + U_(VW.far_look_s); emit("ear_orient"); emit("viewer_noticed"); W.farNext = t + U_(VW.far_every_s); }
    }
    const faceTo = (from, cur, spotOwn) => {   // facing [fx, fz] for a rest spot at `from`, given the would-be facing `cur`
      const v = [vp[0] - from[0], vp[2] - from[2]], vl = Math.hypot(...v); if (vl < 0.3) return null;
      const want = Math.atan2(v[0], v[1]), have = cur ? Math.atan2(cur[0], cur[1]) : null;
      if (have == null) return [Math.sin(want), Math.cos(want)];
      const diff = Math.atan2(Math.sin(want - have), Math.cos(want - have));
      if (Math.abs(diff) * 180 / Math.PI <= VW.face_turn_deg) return null;
      const d2r = Math.PI / 180, turn = spotOwn ? Math.min(VW.spot_turn_deg * d2r, Math.abs(diff)) : Math.abs(diff) - VW.face_within_deg * d2r;
      const end_ = have + Math.sign(diff) * turn;
      // ?variety=snoutclear (tim 2026-11-27): a turn that would put the snout (front_reach ahead) into a box ends at the clear facing
      // nearest the wanted one, between the current facing and it (15 deg steps); none clear -> no turn
      if (VAR.has("snoutclear")) { for (let k = 0; k <= 12; k++) { const e2 = end_ - Math.sign(diff) * k * Math.min(turn, Math.PI) / 12; if (snoutFree(from, [Math.sin(e2), Math.cos(e2)])) return k === 12 ? null : [Math.sin(e2), Math.cos(e2)]; } return null; }
      return [Math.sin(end_), Math.cos(end_)];
    };
    const pend = b.pending;
    if (pend && (pend.action === "SIT_WATCH" || pend.action === "LOAF") && !pend.viewerFaced && pend.spot?.pos && !pend.spot.viewerHold) {
      pend.viewerFaced = true; const f = faceTo(pend.spot.pos, pend.spot.facing ?? null, !!pend.spot.facing);
      if (f) pend.spot = { ...pend.spot, facing: f };   // (a copy: spots are shared)
    }
    if (restA && c.viewerFaced === undefined && !c.spot?.viewerHold) {
      c.viewerFaced = true; const own = c.turnedFacing ?? c.spot?.facing ?? null, f = faceTo(b.position, own ?? b.facing ?? null, !!own);
      if (f) c.turnedFacing = f;
    }
    // come over: the viewer still, low and in range for still_s -> sometimes walk up (curved), sniff / sit near
    W.stillFor = W.spd < VW.still_mps ? W.stillFor + dt : 0;
    if (b.pending?.viewerCome && (W.spd > VW.cancel_mps || dist2d(vp, b.pending.viewerFrom) > 0.5)) { finish("viewer:moved"); b.pending = null; start(choose()); return; }
    W.chk += dt;
    if (W.chk >= VW.come_check_s) {
      W.chk = 0;
      const ok = W.stillFor >= VW.still_s && h <= VW.low_h && d > VW.come_min_m && d < VW.come_max_m && t - W.lastCome > VW.come_cooldown_s
        && !asleep && !busy && !b.pending && a !== "PLAY" && a !== "SOCIAL" && interruptible();
      if (ok && rng() < VW.come_p * (1 + (drives.social ?? 0) + (drives.bond ?? 0))) {
        W.lastCome = t; const p = b.position, dx = p[0] - vp[0], dz = p[2] - vp[2], dd = Math.hypot(dx, dz) || 1;
        const target = clampToRooms([vp[0] + (dx / dd) * VW.come_stop_m, 0, vp[2] + (dz / dd) * VW.come_stop_m]);
        const side = rng() < 0.5 ? 1 : -1, cv = VW.come_curve_m, mid = clampToRooms([(p[0] + target[0]) / 2 + side * (-dz / dd) * cv, 0, (p[2] + target[2]) / 2 + side * (dx / dd) * cv]);
        const spot = { name: "user", kinds: ["user"], pos: target, facing: [-dx / dd, -dz / dd], viewerHold: true };
        finish("viewer:come_over"); b.pending = { action: "SOCIAL", spot, viewerCome: true, viewerFrom: [...vp] };
        beginWalk(spot, [...pathTo(mid), ...pathTo(target, mid)], "SOCIAL"); b.current.speed = VW.come_speed_mps;   // (jason: a slow greeting approach; 0.5 m/s curved starts read as a "noodle")
        if (rng() < VW.come_blink_p) W.blinkAt = "arrival"; emit("viewer_come"); return;
      }
    }
    // arrived where the viewer asked (come-over / call): the regular utility re-check left after 0.2-0.5 s; hold it hold_s
    if (c.spot?.viewerHold && c.holdUntil === undefined && a !== "LOCOMOTE") c.holdUntil = t + U_(VW.hold_s);
    if (W.blinkAt === "arrival" && a === "SOCIAL") W.blinkAt = t + 1.5;
    if (typeof W.blinkAt === "number" && t >= W.blinkAt) { b.fx.narrowUntil = Math.max(b.fx.narrowUntil, t + 1.8); W.blinkAt = null; }
  }

  // ---------------------------------------------------------------- interaction events (behavior.md §5; stubs)
  // b.event(name, data): name_call, slow_blink, pet {zone, dt}, pick_up, set_down, drop {height_m},
  // feed, novel_object {pos, name}, startle. Effects follow the doc; numbers live in config.interaction.
  const bonus = (a, v) => { b.eventBonus[a] = { v, at_s: b.simTime_s }; };
  const emit = (e) => b.outEvents.push(e);
  // vocalisations for the sound layer (audio.js): "vocal:<name>", with a per-sound cooldown; rules in config.vocal
  const vocal = (name, p = 1) => {
    const V = config.vocal; if (!V || rng() >= p) return false;
    const t = b.simTime_s, last = b.vocalAt[name] ?? -1e9;
    if (t - last < (V.cooldown_s?.[name] ?? V.cooldown_s?.default ?? 5)) return false;
    if (name.startsWith("meow") && !b.user) return false; // damian §6b: no meows when nobody is there
    // global caps (damian §6b): <= 6 per 10 min while the user is interacting, <= 1 per 10 min otherwise
    b.vocalLog = (b.vocalLog ?? []).filter((x) => t - x < 600);
    const active = t - (b.lastUserEvent_s ?? -1e9) < 60;
    if (b.vocalLog.length >= (active ? V.cap_active_10min : V.cap_idle_10min)) return false;
    b.vocalLog.push(t); b.vocalAt[name] = t; emit(`vocal:${name}`);
    return true;
  };
  const interruptible = () => b.current && actionCfg(b.current.action).interruptible && b.current.action !== "HELD";
  const bump = (d, x) => { if (d in drives) drives[d] = clamp(drives[d] + x, 0, 1); };
  b.event = (name, data = {}) => {
    const ic = config.interaction;
    const t = b.simTime_s;
    if (!name.startsWith("debug") && name !== "reset_mood") b.lastUserEvent_s = t;
    if (!b.current) start(choose());
    const a = b.current.action;
    switch (name) {
      case "name_call": {
        if (data.from) { b.userOverride = { pos: [...data.from], until: t + 20 }; b.user = [...data.from]; } // called from a spot
        if (a === "SLEEP") { emit("ear_flick"); return; } // asleep: only an ear flick
        emit("ear_orient"); emit("head_orient");
        if (b.user) { b.fx.lookTarget = [b.user[0], 0.9, b.user[2]]; b.fx.lookUntil = t + 2; }
        if (rng() < ic.head_tilt_p) { b.fx.headTiltUntil = t + 1.5; emit("head_tilt"); }
        const p = Math.min(0.5, ic.name_call_approach_p * (1 + drives.social + drives.bond));
        if (b.user && rng() < p && interruptible()) { bonus("SOCIAL", 0.6); end("event:name_call"); vocal("meow_reply", config.vocal?.call_reply_p ?? 0); }
        else vocal("chirp", config.vocal?.call_chirp_p ?? 0);
        return;
      }
      case "call": { // ?viewer=1 floor click/tap {pos}: "come here" (kim 2026-11-20); a cat sometimes ignores it
        if (!VW || !data.pos) return;
        const p = data.pos;
        if (a === "SLEEP") { emit("ear_flick"); return; }
        b.fx.lookTarget = [p[0], 0.05, p[2]]; b.fx.lookUntil = t + 1.2; emit("ear_orient"); emit("head_orient");
        if (a === "HELD" || (a === "PLAY" && rng() < VW.call_play_ignore_p)) return;
        const pr = Math.min(VW.call_p_max, VW.call_p * (1 + (drives.social ?? 0)));
        if (rng() >= pr || !(interruptible() || a === "PLAY" || a === "LOCOMOTE")) { emit("viewer_call_ignored"); return; }
        const target = clampToRooms([p[0], 0, p[2]]), u = b.vw?.lastPos ?? b.user;
        const fx_ = u ? [u[0] - target[0], u[2] - target[2]] : [0, 1], fl = Math.hypot(...fx_) || 1;
        finish("event:call"); b.pending = { action: "SIT_WATCH", spot: { name: "call", kinds: [], pos: target, facing: [fx_[0] / fl, fx_[1] / fl], viewerHold: true } };
        beginWalk(b.pending.spot, pathTo(target), "SIT_WATCH"); emit("viewer_call");
        vocal("chirp", VW.call_chirp_p);
        return;
      }
      case "slow_blink": {
        b.fx.slowBlinkUntil = t + ic.slow_blink_window_s; // raised half-blink rate window (face.js)
        if (rng() < ic.slow_blink_return_p) { emit("slow_blink"); b.fx.narrowUntil = t + 2.5; } // the cat's answer: a 2.5 s narrow
        bump("bond", 0.01); bonus("SOCIAL", 0.1);
        return;
      }
      case "pet": {
        const dt = data.dt ?? 1, zone = data.zone ?? "neutral";
        if ((zone === "liked" || zone === "neutral") && drives.annoyance < 0.5) b.fx.nicePetAt = t;
        const z = ic.pet_zones[zone] ?? ic.pet_zones.neutral;
        // ?pet=1: fast rubbing wears tolerance and builds annoyance up to 3x faster (1x at <= 400 px/s, 3x at >= 1000 px/s)
        const sm = petOn && data.speed != null ? 1 + 2 * clamp((data.speed - 400) / 600, 0, 1) : 1;
        bump("tolerance", -z.tolerance_per_s * dt * sm);
        bump("annoyance", (z.annoyance_per_s + (drives.tolerance < 0.2 ? ic.over_tolerance_annoyance_per_s : 0)) * dt * sm);
        if (petOn) {
          if (t - (b.fx.petLast ?? -1e9) > 4) b.fx.twitchN = 0;   // a pause resets the twitch ladder
          b.fx.petLast = t;
          if ((zone === "liked" || data.part === "back") && drives.annoyance < 0.3) {
            b.fx.tailUpUntil = t + 1.0;
            if (data.part === "back") b.fx.backArchUntil = t + 0.5;
          }
        }
        if (zone === "liked" && drives.annoyance < 0.3) {
          // purr starts only after 2-5 s of liked-zone petting (damian §6b); the tally resets after a 4 s pause
          if (t - (b.fx.likedLast ?? -1e9) > 4) { b.fx.likedAcc = 0; b.fx.purrAfter = 2 + 3 * rng(); }
          b.fx.likedAcc = (b.fx.likedAcc ?? 0) + dt; b.fx.likedLast = t;
          if (b.fx.likedAcc >= b.fx.purrAfter) b.fx.purrUntil = t + 3; bump("social", -0.05 * dt); bump("groom_urge", 0.01 * dt); bump("bond", 0.002 * dt);
          b.fx.narrowUntil = Math.max(b.fx.narrowUntil, t + 2); // eyes narrow while enjoying head pets
          b.fx.headPushUntil = t + 0.8;
          if ((b.fx.likedAcc ?? 0) > 1.2) b.fx.slitUntil = t + 1.2; // after ~1 s of head strokes the eyes close to slits (damian pass 3)
        }
        if (zone === "belly" && rng() < ic.belly_trap_p * dt) { emit("grab_kick"); bump("annoyance", 0.3); }
        if (a === "SLEEP") end("event:pet"); // woken gently
        // being petted: stay and lean in (SOCIAL in place, facing the user), extended while the petting continues
        else if (drives.annoyance < 0.85 && !["SOCIAL", "HELD", "HIDE", "EAT", "LOAF", "SIT_WATCH"].includes(a) && b.current.why !== "HIDE") {
          finish("event:pet"); b.pending = null;
          const u = b.user ?? b.position, p = b.position, dx = u[0] - p[0], dz = u[2] - p[2], d = Math.hypot(dx, dz) || 1;
          begin("SOCIAL", { name: "petted_here", kinds: ["user"], pos: [...p], facing: [dx / d, dz / d] });
          b.current.tag = "stand"; b.current.sitAt = t + 3 + 2 * rng(); // lean into the hand standing, sit after 3-5 s (P2-4)
        }
        if (b.current?.action === "SOCIAL" || b.current?.action === "SIT_WATCH" || b.current?.action === "LOAF")
          b.current.boutLeft_s = Math.max(b.current.boutLeft_s, 3); // don't leave mid-stroke
        // ?pet=1 (jason): a cat stays standing and pushes up into back strokes; the petted stand sits only 2 s after the last one
        if (petOn && data.part === "back" && b.current?.sitAt !== undefined && b.current.tag === "stand") b.current.sitAt = Math.max(b.current.sitAt, t + 2);
        // escalation ladder (behavior.md §5.2)
        const ann = drives.annoyance;
        if (petOn) {   // ladder: twitch (<= 1 per 1.2 s), twitch, then the next stroke past the 2nd twitch (or ann > 0.85) walks off
          if ((b.fx.twitchN ?? 0) >= 2 && t - b.fx.twitchAt > 1.0 || ann > 0.85) {
            b.fx.twitchN = 0; b.fx.tailUpUntil = -1; b.fx.backArchUntil = -1;
            if (b.current && !["HELD", "HIDE"].includes(b.current.action)) { bonus("LOCOMOTE", 2.0); end("event:walk_off"); b.fx.walkOffAt = t; }   // 2.0: 0.8 left it standing (STAND_ALERT) on some seeds
            return;
          }
          if (ann > 0.5 && t - (b.fx.twitchAt ?? -1e9) > 1.2) { emit("skin_twitch"); b.fx.twitchAt = t; b.fx.twitchN = (b.fx.twitchN ?? 0) + 1; }
        } else if (ann > 0.5) emit("skin_twitch");
        // petting after it has already batted at you, or a hand pushed at a hiding cat, counts as cornered (hiss, §6b)
        if ((a === "HIDE" || t - (b.fx.battedAt ?? -1e9) < 15) && drives.fear > 0.7) vocal("hiss", config.vocal?.hiss_p ?? 0);
        if (a === "HIDE") bump("fear", 0.1 * dt);
        if (ann > 0.85) {
          if (rng() < 0.5) { emit("bat_hand"); b.fx.battedAt = t; }
          else if (interruptible()) { bonus("LOCOMOTE", 0.8); end("event:walk_off"); }
        }
        return;
      }
      case "pick_up": {
        b.heldFrom = b.surface; // lifted off a perch: it will be set down in front of it (relocate)
        b.surface = null; // set down / dropped on the floor
        finish(`event:pick_up`); b.pending = null; begin("HELD"); emit("picked_up");
        return;
      }
      case "set_down": {
        if (a !== "HELD") return;
        bump("groom_urge", 0.3); bonus("GROOM", 0.3); bonus("LOCOMOTE", 0.2);
        if (data.pos && data.inPlace) { // drop straight down where it hangs, but never into furniture: push the spot out of any box
          const q = clampToRooms(data.pos);
          for (const o of config.obstacles ?? []) { const m = 0.12;
            if (q[0] > o.min[0] - m && q[0] < o.max[0] + m && q[2] > o.min[2] - m && q[2] < o.max[2] + m) {
              const opts = [[o.min[0] - m - q[0], 0], [o.max[0] + m - q[0], 0], [0, o.min[2] - m - q[2]], [0, o.max[2] + m - q[2]]].sort((u, v) => Math.hypot(...u) - Math.hypot(...v));
              q[0] += opts[0][0]; q[2] += opts[0][1]; } }
          b.relocate = clampToRooms(q); // kim: with relocate the controller falls from the hand onto this spot (floor height)
        }
        else if (data.pos) b.relocate = clampToRooms(data.pos); // put down where the user's hand is
        else if (b.heldFrom) b.relocate = [...b.heldFrom.perch.takeoff];
        if (b.relocate) b.position = [...b.relocate];
        b.heldFrom = null;
        end("event:set_down");
        return;
      }
      case "drop": {
        if (a !== "HELD") return;
        const h = clamp((data.height_m ?? 1) / 1, 0, 1.5);
        bump("fear", ic.drop_fear * h); bump("bond", -0.05); emit("land"); emit("righting");
        if (data.pos) b.relocate = clampToRooms(data.pos);
        else if (b.heldFrom) b.relocate = [...b.heldFrom.perch.takeoff];
        if (b.relocate) b.position = [...b.relocate];
        b.heldFrom = null;
        end("event:drop");
        return;
      }
      case "feed": {
        bump("hunger", 0.2); bump("social", 0.1); bonus("EAT", 0.3);
        b.lastFed_s = t; b.begCount = 0;
        if (b.user && drives.hunger > 0.5 && rng() < 0.7) { b.fx.begUntil = t + 60; b.begCount = 0; b.begNext = t; bonus("SOCIAL", 0.6); }
        if (interruptible() && a !== "EAT") end("event:feed");
        return;
      }
      case "novel_object": {
        const name2 = data.name ?? `object${spots.length}`;
        spots.push({ name: name2, kinds: ["novel"], pos: data.pos ?? [0, 0, 0], weight: 1 });
        b.novelty[name2] = 1;
        if (a === "SLEEP") { emit("ear_flick"); return; }
        bump("curiosity", 0.3); bonus("EXPLORE", 0.4);
        if (b.fx) { b.fx.lookTarget = data.pos ?? null; b.fx.lookUntil = t + 2; }
        if (interruptible()) end("event:novel_object");
        return;
      }
      case "toy_add": { // {name, pos, motion}: a new toy starts unhabituated
        const name2 = data.name ?? `toy${b.toys.length}`;
        b.toys = b.toys.filter((t) => t.name !== name2);
        b.toys.push({ name: name2, pos: data.pos ?? [0, 0, 0], motion: data.motion ?? "static", h: 0, lastEnd_s: -1e9, cutShort: false });
        if (a !== "SLEEP") { b.fx.lookTarget = data.pos ?? null; b.fx.lookUntil = t + 1.5; }
        return;
      }
      case "toy_move": { // {name, motion: static|erratic|away|toward, pos?}: the user moves a wand/toy
        const toy = b.toys.find((x) => x.name === data.name) ?? b.toys[0];
        if (!toy) return;
        toy.motion = data.motion ?? toy.motion;
        if (data.pos) toy.pos = data.pos;
        if (toy.motion !== "static" && a !== "SLEEP") {
          b.fx.lookTarget = toy.pos; b.fx.lookUntil = t + 1;
          if (toy.motion === "erratic" || toy.motion === "away") { // prey-like motion: strong lure (behavior.md §5.4)
            bump("play_drive", config.play.lure_drive); bonus("PLAY", config.play.lure_bonus);
            if (a !== "PLAY" && a !== "HELD" && actionCfg(a).interruptible === "events" && drives.play_drive > 0.4) end("event:toy_lure");
          }
        }
        if (a === "PLAY" && b.current.spot?.toy === toy && toy.motion === "toward") bump("play_drive", -0.05); // approaching toy is less fun
        return;
      }
      case "toy_retreat": { // ?variety=bout (tim 2026-11-27, jason): the owner (auto wand ?toy=owner) pulls the toy back after the flurry: a bat
        // phase ends in a short watch (1-2 s, the cat's pause), so the brain's long bat (tap_min, swat-idle) can't outlast the owner (o2 coco s3: 60 s of bats)
        const c = b.current;
        if (VAR.has("bout") && a === "PLAY" && c.phase && ["bat", "pounce"].includes(c.phase.name)) {
          const seq = actionCfg("PLAY").sequence, k = seq.findIndex((ph) => ph.name === "watch");
          // (1.5-2.5 s: outlasts the owner's pull-back draw, so the next stalk starts at the pulled-back toy)
          if (k >= 0) { c.seq = k; startPhase(seq[k], true); c.phase.left_s = 1.5 + rng(); } }
        return;
      }
      case "toy_hit": { // the wand reports a paw contact (a hit): a brief "got it" pause, crouched, then the cycle goes on
        const c = b.current;
        // ?variety=bout (tim 2026-11-27, owner gate o5: the "got it" watch after the FIRST hit ended the flurry 0.2 s after the pounce, so 2-4
        // bats never happened): a hit only counts; the owner's toy_retreat ends the flurry
        if (VAR.has("bout") && a === "PLAY" && c.phase && (c.phase.name === "bat" || c.phase.name === "pounce") && !c.phase.miss) {
          if (c.play) c.play.hits = (c.play.hits ?? 0) + 1;
          if (c.phase.name === "pounce") { const seq = actionCfg("PLAY").sequence, kb = seq.findIndex((ph) => ph.name === "bat"); if (kb >= 0) { c.seq = kb; startPhase(seq[kb], true); } }
          return;
        }
        if (a === "PLAY" && c.phase && (c.phase.name === "bat" || c.phase.name === "pounce") && !c.phase.miss) {
          const seq = actionCfg("PLAY").sequence, k = seq.findIndex((ph) => ph.name === "watch");
          if (k >= 0) { c.seq = k; startPhase(seq[k], true); c.phase.left_s = 0.5 + 0.3 * rng(); c.phase.gotIt = true; }
          if (c.play) c.play.hits = (c.play.hits ?? 0) + 1;
        }
        return;
      }
      case "toy_remove": {
        const toy = b.toys.find((x) => x.name === data.name) ?? b.toys[0];
        if (!toy) return;
        if (a === "PLAY" && b.current.spot?.toy === toy) end("event:toy_removed");
        b.toys = b.toys.filter((x) => x !== toy);
        return;
      }
      case "debug_go": { // test/showcase helper: {action, spot} -> start that action at that spot now (walk + jumps as needed)
        const sp = spots.find((x) => x.name === data.spot);
        finish("event:debug_go"); b.pending = null;
        if (sp && data.action === "LOCOMOTE") beginWalk(sp, pathTo(sp.pos, b.position, sp), null);
        else if (sp && dist2d(sp.pos, b.position) >= arrM()) { b.pending = { action: data.action, spot: sp }; beginWalk(sp, pathTo(sp.pos, b.position, sp), data.action); }
        else begin(data.action, sp ?? null);
        return;
      }
      case "reset_mood": { // test helper for user rounds: calm the cat (annoyance/fear 0, petting tolerance full)
        drives.annoyance = 0; drives.fear = 0; drives.tolerance = 1;
        if (a === "HIDE") end("event:reset_mood");
        return;
      }
      case "bird": { // prey seen outside (window): a chatter burst sometimes (damian §6b)
        if (a === "SIT_WATCH" && b.current.spot?.kinds?.includes("window")) vocal("chatter", config.vocal?.prey_chatter_p ?? 0);
        return;
      }
      case "startle": {
        bump("fear", 0.7 * (b.fx.startleScale ?? 1)); b.fx.startleScale = null; emit("startle"); // a startle is a big spike: puffed tail, flat ears, wide pupils
        if (drives.fear > 0.7 && b.user && dist2d(b.position, b.user) < 1.2) vocal("hiss", config.vocal?.hiss_p ?? 0); // startled by a looming user
        if (a !== "HELD") end("event:startle");
        return;
      }
      default:
        console.warn(`brain: unknown event ${name}`);
    }
  };

  return b;
}
