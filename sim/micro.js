// Micro-behaviour overlay layer (docs/behavior.md §6): ear language, tail language, breathing, head tilt,
// purr tremor and kneading, driven by the brain's BehaviorOutput (overlays, events_out, look_target).
// Ownership (agreed with kim): his controller/clips own the base pose incl. the tail's gait carriage; this layer
// post-multiplies small local rotations: q_final = q_base * q_overlay, after the pose and before skinning.
//
//   const micro = createMicro(boneTargets);   // [[bones indexed like the skeleton]...], names from bone.name
//   micro.update(dt, behaviorOutput | null);  // every frame, after the base pose is written
import * as THREE from "./three.core.min.js";
// seeded randomness under ?seed (tim 2026-11-19: same-seed recordings must be frame-identical); Math.random otherwise
const _seedP = typeof location !== "undefined" ? new URLSearchParams(location.search).get("seed") : null;
const RND = _seedP === null ? Math.random : (() => { let a = (Number(_seedP) * 2654435761 + 101) >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; })();

const E = new THREE.Euler(), Q = new THREE.Quaternion();
const lerp = THREE.MathUtils.lerp;
const LV = new THREE.Vector3(), LN = new THREE.Vector3(), LQ = new THREE.Quaternion(), LP = new THREE.Quaternion(), LY = new THREE.Quaternion(), UP = new THREE.Vector3(0, 1, 0);

export function createMicro(targets, getRig = () => null, opts = {}) {
  // joint name -> [bone in each target]
  const byName = new Map();
  for (const t of targets) t.forEach((b) => { if (b) { if (!byName.has(b.name)) byName.set(b.name, []); byName.get(b.name).push(b); } });
  const has = (n) => byName.has(n);
  const tail = []; for (let i = 0; i < 16; i++) if (has(`tail${i}`)) tail.push(`tail${i}`);
  const spine = ["spine2", "spine3", "spine4", "chest"].filter(has);

  // current overlay eulers (rad, local xyz) per joint, eased toward targets each frame
  const cur = new Map(), goal = new Map();
  const set = (n, x = 0, y = 0, z = 0) => { if (has(n)) goal.set(n, [x, y, z]); };
  const add = (n, x = 0, y = 0, z = 0) => { if (!has(n)) return; const g = goal.get(n) ?? [0, 0, 0]; goal.set(n, [g[0] + x, g[1] + y, g[2] + z]); };

  let puff = 0; // 0..1 bottle-brush tail (fear); applied as a cross-section bone scale in LBS skinning
  let t = 0, flickT = -1, flickSide = 1, nextFlick = 4, breathPh = 0, kneadPh = 0, lashPh = 0, tiltSign = 1, lastTilt = 0;
  const earOrient = { l: 0, r: 0 };
  let lookYaw = 0, lookYawV = 0, headPushW = 0; const earCur = [0, 0.15, 0.1];
  let sweepT = -1, sweepSide = 1, shiftT = -1, shiftSide = 1;
  // legible (default since 2026-11-19; ?legible=0 off; sadie saw no ear / tail motion): larger tail sweep, ear flicks 1.6x and every 8-30 s,
  // and an ear turn (one ear swivels out ~0.5 rad and back, 1.4 s) every 5-12 s in calm actions
  const LEG = typeof location !== "undefined" && new URLSearchParams(location.search).get("legible") !== "0";
  let swivT = -1, swivSide = 1, nextSwiv = 6;
  const FLUT = typeof location !== "undefined" && new URLSearchParams(location.search).get("earflutter") === "1"; let flickN = 2;
  // ?tail=play (tim 2026-11-27, jason / sadie QA #49 "the tail stays frozen in the same curl"; opt-in): in PLAY the tip_flick (+-0.2 rad on the
  // last third) is raised to a travelling flick over the last half (+-0.35 rad) on top of a slow whole-tail swish (+-0.1 rad, ~0.35 Hz)
  const TAILP = typeof location !== "undefined" && new URLSearchParams(location.search).get("tail") === "play";
  const EAX = typeof location !== "undefined" && new URLSearchParams(location.search).get("ear_axes") === "1";
  // ?earpop=1 (tim 2026-11-23, sadie #30: the only ear motion she saw was a slow outward drift, visible only zoomed; "faster and bigger: a twitch
  // or a swivel toward a sound, then back"; jason): with sitlife, each ear swivel snaps out in 0.2 s (0.8-1.15 rad, the opening turning out
  // with some back tip / outward roll), holds 0.5-2 s, returns in 0.3 s; 40 % of them pair a small head turn toward the same side (the
  // "sound"); the slow 1.4 s legible swivel is off
  // default for r2 since 2026-11-23 (sadie #35 2/0, jason): main.js passes opts.earpop from its params (r2 demo default); ?earpop=0 off
  // ?earpop=2 (tim 2026-11-23, sadie #35 "the ear rounds into a blunt bump mid-turn"; jack: about its long axis the r2 ear stays a crisp
  // triangle to ~0.4-0.5 rad and blunts from ~0.6, whatever the binding; past ~0.35 back tip / 0.3 roll the brow smears and the ear lays out
  // as "airplane ears"): the pop is capped at yaw 0.5 / back pitch 0.35 / outward roll 0.3 (totals), the excess dropped
  const _epq = typeof location !== "undefined" ? new URLSearchParams(location.search).get("earpop") : null;
  const EP2 = opts.earpopCap ?? _epq === "2";
  const EP = opts.earpop ?? (_epq === "1" || _epq === "2");
  // ?pet=1 (kim / jason 2026-11-21, petting must read): back_arch overlay (0/1 from the brain, eased here) = a mid-back bump up into the hand:
  // the rear spine pitches up and the front pitches back by the same total, so chest/head orientation and the legs are untouched and
  // the lift stays a few cm (jason: splats tear on big lifts). skin_twitch event = a 0.3 s spine-roll ripple pelvis -> chest + an ear flick
  const PET = typeof location !== "undefined" && new URLSearchParams(location.search).get("pet") !== "0";   // default on (sadie QA #11); ?pet=0 off
  const ARCH = (typeof window !== "undefined" && window.__archGain) || 0.3, ARCH_SIGN = -1;   // rad at full arch; sign: + pitch on these joints = nose up
  let arch = 0, twT = -1;
  // ?sitlife=1 (tim 2026-11-23, sadie #14 "statue freezes": ~10 s sits with no visible ear / tail / breath / head motion; at 1.5-3 m the
  // legible layer's rest motion is sub-pixel: 0.6 deg breath, +-0.04 rad tail tip). Opt-in, still rest actions only (desired speed ~0),
  // eased in/out (~0.5 s). jason: real-cat, not a heave / metronome. (a) breathing 20-30 /min (brain breath_rate, +-12 % per breath),
  // inhale 40 % / exhale 45 % / pause, ~2 deg chest + spine pitch with the neck counter-rotated so the flank rises and the head stays put;
  // (b) tail-tip flicks / curls at irregular gaps (1.2 s + exponential, mean ~4.4 s), sometimes doubled; (c) gaze: re-aims 6-25 deg
  // (+ a small nod) then holds 1.2-3 s, or stares 3.5-8 s, through the look-at spring (no look target / head push / greet only);
  // (d) each ear swivels on its own every 2.5-6.5 s and holds; ear flicks every 4-12 s. Own PRNG, so ?sitlife=0 runs keep their stream.
  // ?lookwalk=1 (tim 2026-11-23, kim / sadie #17 "stiff U / crescent" at r2 seed 7 ~30 s: a look target on a 125 deg/s walking turn added
  // up to +37 deg of neck-vs-body yaw on top of the clip's own bend): while walking the look-at cap shrinks with speed, 70 deg at rest ->
  // 20 deg from 0.35 m/s, and halves while the body turns > 60 deg/s toward the look side (a walking cat turns its body, not its neck)
  // default on since 2026-11-23 (sadie #19: lookwalk 2 / base 1 / tie 1, the exactly heading-matched pair lookwalk; jason); ?lookwalk=0 off
  const LW = typeof location !== "undefined" && new URLSearchParams(location.search).get("lookwalk") !== "0";
  let lwYaw = null, lwRate = 0; const LWQ = new THREE.Quaternion(), LWV = new THREE.Vector3();
  // ?sitlife=G (G > 0, 1 = the base amplitudes; tim 2026-11-23: at the room camera (~2 m, cat ~100 px tall) G=1 was nearly invisible
  // in the first kit, so G scales the gaze / ear / tail / breath amplitudes, not the timing)
  // default G = 1.8 since 2026-11-23 (sadie #17: r2 sitlife "by a hair", coco tie, nothing twitchy; jason); ?sitlife=0 turns it off
  const SLG = typeof location !== "undefined" ? +(new URLSearchParams(location.search).get("sitlife") ?? 1.8) || 0 : 0, SL = SLG > 0;
  // (tim 2026-11-23, sadie #17: a 12 s frozen sniff at the slippers) a still EXPLORE (the sniff / investigate hold) gets ears / tail / breath too,
  // but no gaze or nod (the sniff clip owns the head)
  const SL_ACTS = ["SIT_WATCH", "LOAF", "SOCIAL", "SLEEP", "EXPLORE"];
  // ?walktail=1 (tim 2026-11-23, sadie #33: r2's real walk carries the tail up with the tip curled over and swishing, "livelier" than the
  // MANN walk's tail held straight out; jason): while walking (pelvis speed, so it also works under scripted __ctlInput), the tail base
  // rises and the last part curls over, with a slow swish; full at 0.12-0.5 m/s, fading out toward a trot (0.5 -> 0.8 m/s); only on the
  // brain's plain walking tail (sway / none), so puffed (fear, flee), lash, tip_flick (play) and up_hook keep theirs.
  // ?wt=base,curl,swish (rad; tuning) overrides the gains
  const WTP = typeof location !== "undefined" ? new URLSearchParams(location.search) : null, WT = WTP ? WTP.get("walktail") !== "0" : false;   /* default on since 2026-11-23 (sadie #39 4/4, jason); ?walktail=0 off */
  const WTG = (WTP?.get("wt") ?? "1.3,-0.8,0.18").split(",").map(Number);   /* sign check (side stills): + base raises; a NEGATIVE curl hooks the tip forward over the back, as in r2v02 */
  let wtW = 0, wtSpd = 0, wtPrev = null; const WTV = new THREE.Vector3();
  const SR = _seedP === null ? Math.random : (() => { let a = ((Number(_seedP) * 40503 + 977) >>> 0) || 1; return () => { a ^= a << 13; a >>>= 0; a ^= a >>> 17; a ^= a << 5; a >>>= 0; return a / 4294967296; }; })();
  let slW = 0, slF = 0, slPh = 0, slRate = 1;
  // ?tailtip=1 (kim 2026-11-28, sadie QA #60 "a short stub of tail pops straight UP above the rump", jason's tail-flick item): in a still tucked
  // hold (LOAF / SLEEP / SIT_WATCH) the tail lies round the body, so the bone-local yaw of tail_sweep and the sitlife tip flick tipped the tail
  // root up out of the tuck (QA #60: tail_sweep at 721.93 s, stub 722.4-723.0 s). There tail_sweep turns about WORLD UP on the last 40 % of the tail
  // only (the tip sweeps along the floor, the root stays put); elsewhere it is unchanged. The tucked test is latched at each sweep start, so a cat
  // getting up mid-sweep finishes it on the floor (tim's review). v3 (QA #70: sadie preferred the default's tip "flicking out from behind the body"):
  // the sitlife tip flick is left exactly as by default (v2 hid it while tucked)
  const TT = typeof location !== "undefined" && new URLSearchParams(location.search).get("tailtip") === "1";
  const tyCur = new Array(16).fill(0), tyGoal = new Array(16).fill(0); let tucked = false, swTk = false;   // swTk: tucked latched at sweep start (tim)
  const gz = { yaw: 0, pitch: 0, next: 1.5 }, tf = { t: -1, next: 2, dur: 0.6, T: 0.3, dbl: false, curl: false }, es = [{ t: -1, next: 2, amp: 0, hold: 1, s: 0 }, { t: -1, next: 4, amp: 0, hold: 1, s: 0 }];

  function update(dt, out) {
    t += dt;
    goal.clear();
    const ov = out?.overlays ?? {}, ev = out?.events_out ?? [], action = out?.action ?? "STAND_ALERT";
    if (TT) { tyGoal.fill(0); tucked = ["LOAF", "SLEEP", "SIT_WATCH"].includes(action) && Math.abs(out?.desired_speed ?? 0) < 0.02; }
    if (SL) {
      const still = SL_ACTS.includes(action) && Math.abs(out?.desired_speed ?? 0) < 0.02;
      const free = still && action !== "SLEEP" && action !== "EXPLORE" && !out?.look_target && !ov.head_push && !ov.head_tilt && ov.greet !== "sniff" && ov.greet !== "rub";
      slW += ((still ? 1 : 0) - slW) * (1 - Math.exp(-dt * 2)); slF += ((free ? 1 : 0) - slF) * (1 - Math.exp(-dt * 2));
    }

    // ---------------------------------------------------------------- ears (left ear sits at +x)
    // pose per state: [pitch (+ tip forward), yaw (+ opening turns outward), roll (+ tip outward)]
    const EARS = { relaxed: [0, 0.15, 0.1], forward: [0.12, -0.1, -0.05], orient: [0.08, 0, 0], sideways: [-0.1, 0.5, 0.3], flat: [-0.12, 0.6, 0.55],
      petted: [-0.08, 0.38, 0.22] };   // damian pass 8: head pets -> ears ease back/out (content), visibly different from relaxed // kept moderate: ear weights reach the forehead splats
    const earGoal = EARS[ov.ear_L] ?? EARS.relaxed, ek = 1 - Math.exp(-dt * 10);   // ears ease (~0.1 s), no one-frame snaps
    for (let i = 0; i < 3; i++) earCur[i] += (earGoal[i] - earCur[i]) * ek;
    const ears = earCur;
    // swivel toward the look target (sound source / user): each ear turns independently, opening toward it
    let swL = 0, swR = 0;
    if (ov.ear_L === "orient" && out?.look_target) { swL = 0.35; swR = -0.35; } // the brain doesn't give side yet: both open forward-out
    earOrient.l = lerp(earOrient.l, swL, 1 - Math.exp(-dt * 12)); earOrient.r = lerp(earOrient.r, swR, 1 - Math.exp(-dt * 12));
    // flicks: rapid twitch of one ear, 0.5-3/min at rest, more when annoyed; also on the brain's ear_flick event
    nextFlick -= dt * (ov.ear_L === "sideways" ? 4 : action === "SLEEP" ? 0.6 : 1);
    if ((nextFlick <= 0 || ev.includes("ear_flick")) && flickT < 0) { flickT = 0; flickN = FLUT ? 2 + (SR() < 0.5 ? 1 : 0) : 1; flickSide = RND() < 0.5 ? 1 : -1; nextFlick = SL && slW > 0.5 ? 4 + RND() * 8 : LEG ? 8 + RND() * 22 : 20 + RND() * 90; }
    // debug (tim 2026-11-19, review clips): window.__earFlick = +1 (left) / -1 (right) fires one flick on that ear, then clears
    if (typeof window !== "undefined" && window.__earFlick && flickT < 0) { flickT = 0; flickSide = window.__earFlick > 0 ? 1 : -1; window.__earFlick = 0; }
    let flick = 0;
    // ?earflutter=1 (tim 2026-11-23, sadie #24 "no ear flicks" at ~1.4 m): a single 0.16 s flick shows in 1-2 frames of a 15 fps review clip
    // and is easy to miss live; a flutter of 2-3 beats (0.15 s each, 0.05 s apart, amplitude 1 / 0.75 / 0.5) lasts ~0.4-0.6 s, as real ear flicks often do
    if (flickT >= 0) { flickT += dt;
      if (FLUT) { const beat = Math.floor(flickT / 0.2), ph = (flickT - beat * 0.2) / 0.15; flick = beat < flickN && ph <= 1 ? Math.sin(ph * Math.PI) * [1, 0.75, 0.5][beat] : 0; if (flickT > flickN * 0.2) flickT = -1; }
      else { flick = Math.sin(Math.min(1, flickT / 0.16) * Math.PI); if (flickT > 0.16) flickT = -1; } }
    // debug (tim 2026-11-19, damian's harder ear check): window.__earFlickGain scales the flick amplitude (default 1)
    if (typeof window !== "undefined" && window.__earFlickGain) flick *= window.__earFlickGain;
    if (LEG) flick *= 1.6;
    nextSwiv -= dt;
    if (LEG && !EP && swivT < 0 && nextSwiv <= 0 && ["SIT_WATCH", "LOAF", "STAND_ALERT", "GROOM"].includes(action)) { swivT = 0; swivSide = RND() < 0.5 ? 1 : -1; nextSwiv = 5 + 7 * RND(); }
    let swiv = 0; if (swivT >= 0) { swivT += dt; swiv = Math.sin(Math.PI * Math.min(1, swivT / 1.4)); if (swivT > 1.4) swivT = -1; }
    if (SL) es.forEach((e, ei) => {   // (d) independent ear swivels: out (mostly) or slightly in, quick turn, hold, ease back
      e.next -= dt;
      if (e.t < 0 && e.next <= 0 && slW > 0.5) { e.t = 0;
        if (EP) { e.amp = (0.8 + 0.35 * SR()) * (SR() < 0.85 ? 1 : -0.4); e.hold = 0.5 + 1.5 * SR(); e.next = 2.5 + 4 * SR();
          if (SR() < 0.4) { gz.yaw = (ei === 0 ? 1 : -1) * (0.2 + 0.15 * SR()) * Math.min(SLG, 1.5); gz.pitch = 0; gz.next = 0.5 + e.hold + 0.6; } }   /* es[0] = left ear (+x); + yaw = toward +x */
        else { e.amp = Math.min(0.75, (0.22 + 0.25 * SR()) * SLG) * (SR() < 0.75 ? 1 : -0.5); e.hold = 0.6 + 2 * SR(); e.next = 2.5 + 4 * SR(); } }
      const tin = EP ? 0.2 : 0.18, tout = EP ? 0.3 : 0.35;
      let u = 0; if (e.t >= 0) { e.t += dt; u = e.t < tin ? e.t / tin : e.t < tin + e.hold ? 1 : Math.max(0, 1 - (e.t - tin - e.hold) / tout); if (e.t > tin + tout + e.hold) e.t = -1; }
      e.s = u * slW; });
    for (const [side, sx] of [["l", 1], ["r", -1]]) {
      const f = flickSide === sx ? flick : 0, sl = SL ? es[sx > 0 ? 0 : 1] : null;
      const swv = (swivSide === sx ? 0.5 * swiv : 0) + (sl ? sl.amp * sl.s * (1 - (swivSide === sx ? swiv : 0)) : 0);   // swivel amount (+ = opening turns out)
      if (EP) { const so = Math.max(0, swv), si = Math.min(0, swv);   /* earpop: mostly the opening turning out (what sadie could see), plus some back tip / roll */
        if (EP2) {   /* jack's shape limits for r2's ear (totals at the peak): yaw <= 0.5, back pitch >= -0.35, outward roll <= 0.3; only the pop is
          capped (a pose already past a limit, e.g. flat ears, or a flick keeps its own), and the excess is dropped, not redistributed */
          const bp = ears[0] - 0.4 * f, by = ears[1] + 0.2 * f, br = ears[2] + 0.15 * f;
          const yc = Math.min(by + 0.85 * so + si, Math.max(by, 0.5)), pc = Math.max(bp - 0.3 * so, Math.min(bp, -0.35)), rc = Math.min(br + 0.3 * so, Math.max(br, 0.3));
          set(`ear_${side}`, pc, sx * yc + (side === "l" ? earOrient.l : earOrient.r), -sx * rc);
        } else
        set(`ear_${side}`, ears[0] - 0.4 * f - 0.3 * so, sx * (ears[1] + 0.2 * f + 0.85 * so + si) + (side === "l" ? earOrient.l : earOrient.r), -sx * (ears[2] + 0.3 * so + 0.15 * f));
      } else if (EAX) {   // ?ear_axes=1 (tim 2026-11-23, sadie #27 / jason): yaw about the ear's long axis barely changes the silhouette, so a swivel
        // turns the opening out AND tips the ear back and outward (40 % yaw, 45 % back pitch, 55 % outward roll), and a flick is mostly a quick
        // tip back (pitch) with a little yaw: the axes that read from the front / 3-4 view (cat-real: the opening rotates sideways and back)
        const so = Math.max(0, swv), si = Math.min(0, swv);
        set(`ear_${side}`, ears[0] - 0.4 * f - 0.45 * so, sx * (ears[1] + 0.2 * f + 0.4 * so + si) + (side === "l" ? earOrient.l : earOrient.r), -sx * (ears[2] + 0.55 * so + 0.15 * f));
      } else
      set(`ear_${side}`, ears[0] - 0.25 * f, sx * (ears[1] + 0.45 * f + swv) + (side === "l" ? earOrient.l : earOrient.r), -sx * ears[2]);
      set(`ear_${side}_tip`, 0.15 * f, 0, 0);
      if (typeof window !== "undefined" && window.__earForce) { const F = window.__earForce; add(`ear_${side}`, F[0], sx * F[1], F[2] ?? 0); }   /* debug (tim 2026-11-23, sadie #27 ear check): force an extra ear rotation [pitch, outward yaw, roll] rad */
    }

    // ---------------------------------------------------------------- tail language
    // chain pitch (+ raises) and yaw (+ to the cat's right) distributed over the tail joints
    const n = tail.length, amp = ov.tail_amp ?? 0.2;
    const along = (i) => i / Math.max(1, n - 1);
    lashPh += dt * (ov.tail_mode === "lash" ? 9 : ov.tail_mode === "tip_flick" ? 7 : 1.2);
    // with kim's controller: it owns the up carriage (input.tail_up) and, since 1b8d219, the sit/lie wrap along the flank
    // (input.tail_side), so this layer only adds motion on top of those instead of its own wrapped/curled shapes
    const ctlTail = opts.controllerTail?.();
    const mode = ctlTail && ov.tail_mode === "up_hook" ? "ctl_up" : ctlTail && (ov.tail_mode === "wrapped" || ov.tail_mode === "curled") ? "ctl_rest" : ov.tail_mode;
    switch (mode) {
      case "ctl_rest": // resting on the controller's wrap: only a slow, small tip movement
        tail.forEach((j, i) => set(j, 0, along(i) > 0.7 ? 0.04 * Math.sin(t * 0.7 - i * 0.6) : 0, 0)); break;
      case "ctl_up": // on top of kim's raised carriage: hook the tip forward, travelling sway, faint quiver near the tip (P2 lower)
        tail.forEach((j, i) => set(j, along(i) > 0.65 ? -0.22 : 0, 0.08 * Math.sin(t * 1.4 - i * 0.5) + (along(i) > 0.7 ? 0.015 * Math.sin(t * 75) : 0), 0)); break;
      case "up_hook": // question-mark greeting: base up, tip hooks forward
        tail.forEach((j, i) => set(j, i < 2 ? 0.55 : i > n - 4 ? -0.35 : 0.04, 0.03 * Math.sin(lashPh + i * 0.4), 0)); break;
      case "puffed": // arched, stiff, slight tremble
        tail.forEach((j, i) => set(j, i < 2 ? 0.6 : i < n / 2 ? 0.12 : -0.18, 0.02 * Math.sin(t * 40 + i), 0)); break;
      case "lash": // whole-tail lashing
        tail.forEach((j, i) => set(j, 0.05, amp * 0.22 * Math.sin(lashPh - i * 0.35), 0)); break;
      case "tip_flick": // last third twitches
        if (TAILP && action === "PLAY") { tail.forEach((j, i) => set(j, 0, (along(i) > 0.5 ? 0.35 * Math.sin(lashPh - i * 0.5) * (along(i) - 0.3) / 0.7 : 0) + 0.1 * Math.sin(t * 2.2 - i * 0.45), 0)); break; }
        tail.forEach((j, i) => set(j, 0, along(i) > 0.65 ? amp * 0.5 * Math.sin(lashPh - i * 0.5) : 0, 0)); break;
      case "wrapped": // sitting: tail wraps around the feet
        tail.forEach((j, i) => set(j, -0.05, i > 1 ? 0.2 : 0, 0)); break;
      case "curled": // lying / sleeping: curled along the body
        tail.forEach((j, i) => set(j, 0, i > 0 ? 0.17 : 0, 0)); break;
      case "dangle": // held: hangs, slight swing
        tail.forEach((j, i) => set(j, i < 2 ? -0.5 : -0.05, 0.05 * Math.sin(t * 2 + i * 0.3), 0)); break;
      default: // rest / sway: slow, small idle sway on top of the gait carriage
        tail.forEach((j, i) => set(j, 0, 0.035 * Math.sin(t * 0.9 - i * 0.45), 0));
    }

    if (WT) {   // walking tail carriage (?walktail=1): base raise over the first 25 %, curl growing over the last 50 %, slow swish (~1.8 s)
      const pb = byName.get("pelvis")?.[0];
      if (pb && dt > 0) { pb.getWorldPosition(WTV); if (wtPrev) { const v = Math.hypot(WTV.x - wtPrev.x, WTV.z - wtPrev.z) / dt; wtSpd += (Math.min(v, 3) - wtSpd) * (1 - Math.exp(-dt / 0.25)); } (wtPrev ??= new THREE.Vector3()).copy(WTV); }
      const ok = !ov.tail_mode || ov.tail_mode === "sway" || ov.tail_mode === "rest";
      const goalW = ok ? THREE.MathUtils.smoothstep(wtSpd, 0.04, 0.12) * (1 - THREE.MathUtils.smoothstep(wtSpd, 0.5, 0.8)) : 0;
      wtW += (goalW - wtW) * (1 - Math.exp(-dt / (goalW > wtW ? 0.5 : 0.35)));
      if (wtW > 1e-3) { let nb = 0, nc = 0; tail.forEach((j, i) => { if (along(i) <= 0.25) nb++; if (along(i) >= 0.5) nc++; });
        tail.forEach((j, i) => { const k = along(i);
          const up = (k <= 0.25 ? WTG[0] / Math.max(1, nb) : 0) + (k >= 0.5 ? WTG[1] * 2 * (k - 0.5) / Math.max(1, nc) * 2 : 0);
          add(j, up * wtW, WTG[2] * wtW * Math.sin(2 * Math.PI * t / 1.8 - 1.6 * k) * (0.3 + k), 0); }); }
    }

    // (b) sitlife tail tip: an irregular flick (or a slow curl) of the last 40 %, sometimes doubled, on top of the rest carriage
    if (SL) {
      tf.next -= dt;
      if (tf.t < 0 && tf.next <= 0 && slW > 0.5) { tf.t = 0; tf.dur = 0.45 + 0.5 * SR(); tf.T = Math.min(0.9, (0.25 + 0.3 * SR()) * SLG) * (SR() < 0.5 ? 1 : -1); tf.dbl = SR() < 0.3; tf.curl = SR() < 0.2; tf.next = 1.2 - 3.2 * Math.log(1 - 0.95 * SR()); }
      if (tf.t >= 0) {
        tf.t += dt; const u = tf.t / tf.dur, env = u < 1 ? Math.sin(Math.PI * u) : tf.dbl && u < 2 ? 0.7 * Math.sin(Math.PI * (u - 1)) : 0;
        let sw = 0; tail.forEach((j, i) => { sw += Math.max(0, along(i) - 0.6); });
        if (sw > 0) tail.forEach((j, i) => { const w = Math.max(0, along(i) - 0.6) / sw * env * slW; if (w > 0) add(j, tf.curl ? -0.8 * Math.abs(tf.T) * w : 0, tf.curl ? 0 : tf.T * w, 0); });
        if (u > (tf.dbl ? 2 : 1)) tf.t = -1;
      }
    }

    // ---------------------------------------------------------------- legible micro-life (kim's ?legible=1 brain events, tim 2026-11-19)
    // tail_sweep: one slow sweep to a side and back (1.4 s), travelling base -> tip, growing toward the tip, alternating sides;
    // weight_shift: a 1.8 s lateral roll of the spine, alternating sides. Both add on top of the pose (also the controller's wrap).
    if (ev.includes("tail_sweep")) { sweepT = 0; sweepSide = -sweepSide; swTk = TT && tucked; }
    if (ev.includes("weight_shift")) { shiftT = 0; shiftSide = -shiftSide; }
    if (sweepT >= 0) { sweepT += dt;
      if (swTk) { let sw = 0; tail.forEach((j, i) => { sw += Math.max(0, along(i) - 0.6); });   // tucked: world-up, last 40 %, 0.9 rad at the tip in all
        if (sw > 0) tail.forEach((j, i) => { const u = THREE.MathUtils.clamp((sweepT - 0.06 * i) / 1.4, 0, 1); tyGoal[i] += sweepSide * 0.9 * Math.max(0, along(i) - 0.6) / sw * Math.sin(Math.PI * u); }); }
      else tail.forEach((j, i) => { const u = THREE.MathUtils.clamp((sweepT - 0.06 * i) / 1.4, 0, 1); add(j, 0, sweepSide * (LEG ? 0.5 : 0.3) * Math.sqrt(along(i)) * Math.sin(Math.PI * u), 0); });
      if (sweepT > 1.4 + 0.06 * n) sweepT = -1; }
    if (shiftT >= 0) { shiftT += dt; const w = Math.sin(Math.PI * Math.min(1, shiftT / 1.8));
      spine.forEach((j) => add(j, 0, 0, shiftSide * 0.1 * w)); if (shiftT > 1.8) shiftT = -1; }

    // ---------------------------------------------------------------- petting (?pet=1): back arch + skin twitch
    if (PET) {
      const goalA = ov.back_arch ? 1 : 0; arch += (goalA - arch) * (1 - Math.exp(-dt / (goalA > arch ? 0.25 : 0.4) * 3));   // ~0.25 s in, 0.4 s out
      if (arch > 1e-3) { const a = ARCH_SIGN * ARCH * arch, w = { spine2: 1, spine3: -1, spine4: -1, chest: 1 };   // cumulative pitch +, 0, -, 0: a bump peaking at spine3 that returns to level (chest height and angle unchanged)
        for (const j of spine) add(j, a * (w[j] ?? 0), 0, 0); }
      if (ev.includes("skin_twitch") && twT < 0) { twT = 0; if (flickT < 0) { flickT = 0; flickSide = RND() < 0.5 ? 1 : -1; } }
      if (twT >= 0) { twT += dt; const u = twT / 0.3, env = Math.sin(Math.PI * Math.min(1, u));
        spine.forEach((j, i) => add(j, 0, 0, 0.05 * env * Math.sin(2 * Math.PI * 2 * u - 0.9 * i)));
        if (twT > 0.3) twT = -1; }
    }

    // ---------------------------------------------------------------- breathing (spine/chest pitch)
    const bpm = ov.breath_rate ?? 25;
    breathPh += dt * (bpm / 60) * Math.PI * 2;
    const deep = action === "SLEEP" ? 4 : action === "LOAF" ? 1.6 : 1; // sleeping breath must be visible (sadie)
    const br = Math.sin(breathPh) * THREE.MathUtils.degToRad(0.6) * deep * (1 - slW);
    spine.forEach((j, i) => add(j, br * (i === spine.length - 1 ? 1 : 0.5), 0, 0));
    if (SL && slW > 1e-3) {   // (a) sitlife breath: uneven cycle (inhale 40 %, exhale 45 %, pause), rate jittered per breath, zero-mean
      slPh += dt * (bpm / 60) * slRate; if (slPh >= 1) { slPh -= 1; slRate = 0.88 + 0.24 * SR(); }
      const ss = (x) => x * x * (3 - 2 * x), b = slPh < 0.4 ? ss(slPh / 0.4) : slPh < 0.85 ? 1 - ss((slPh - 0.4) / 0.45) : 0;
      const A = THREE.MathUtils.degToRad(2.2 * Math.min(SLG, 1.5)) * (action === "SLEEP" ? 1.3 : action === "LOAF" ? 1.15 : 1) * slW * (b - 0.4);
      add("chest", A, 0, 0); add("spine4", 0.5 * A, 0, 0); add("spine3", 0.2 * A, 0, 0); add("neck", -1.4 * A, 0, 0);
    }
    // purr: fine tremor of the chest (~25 Hz, sub-degree)
    if (ov.purr) add("chest", THREE.MathUtils.degToRad(0.25) * Math.sin(t * 2 * Math.PI * 25), 0, 0);

    // (c) sitlife gaze: re-aim, then hold (short look-arounds or long stares); yaw via the look-at spring below, a small nod here
    if (SL) { gz.next -= dt;
      if (gz.next <= 0) { const big = SR() < 0.3; gz.yaw = (2 * SR() - 1) * (big ? 0.45 : 0.22) * SLG; if (Math.abs(gz.yaw) < 0.1 * SLG) gz.yaw = Math.sign(gz.yaw || 1) * 0.1 * SLG;
        gz.yaw = Math.max(-0.9, Math.min(0.9, gz.yaw)); gz.pitch = (2 * SR() - 1) * 0.07 * Math.min(SLG, 1.5); gz.next = SR() < 0.4 ? 3.5 + 4.5 * SR() : 1.2 + 1.8 * SR(); }
      if (slF > 1e-3) add("head", gz.pitch * slF, 0, 0); }

    // ---------------------------------------------------------------- head tilt (name call, novel sounds)
    if (ov.head_tilt && !lastTilt) tiltSign = RND() < 0.5 ? 1 : -1;
    lastTilt = ov.head_tilt ?? 0;
    if (ov.head_tilt) add("head", 0, 0, tiltSign * ov.head_tilt * 1.1);

    // ---------------------------------------------------------------- greeting (demo): nose reach, then cheek rub / head bunt
    // (sniff / cheek rub are kim's motions now: tags "sniff" / "head_bunt"; this layer only stays out of their way)

    // ---------------------------------------------------------------- head push into the petting hand (P2-4): chin up, slow cheek rub
    // damian pass 8 ("no visible petting response"): eased in over ~0.25 s (it used to switch on in one frame) and bigger,
    // chin up ~0.45 rad over chest/neck/head plus a slight lean of the chest into the hand, slow cheek-rub sway on top
    headPushW += ((ov.head_push ? 1 : 0) - headPushW) * (1 - Math.exp(-dt * (ov.head_push ? 9 : 4)));
    // damian pass 9: the big chin-up read as a frozen upward stare (eyes roll up, no lids); the cue is lateral now: a slow
    // ~1 Hz cheek rub side to side into the hand (+-12 deg yaw / roll) with a small chin-up and the chest leaning in
    // damian pass 10: +-12 deg was too subtle at reel framing -> ~+-20 deg at ~0.7 Hz
    if (headPushW > 1e-3) { const w = Math.sin(t * Math.PI * 2 * 0.7), k = headPushW;
      add("chest", -0.06 * k, 0.06 * w * k, 0); add("neck", -0.05 * k, 0.15 * w * k, 0.1 * w * k); add("head", -0.08 * k, 0.2 * w * k, 0.35 * w * k); }

    // ---------------------------------------------------------------- kneading (content, petted, LOAF/SOCIAL)
    if (ov.knead) {
      kneadPh += dt * Math.PI * 2 / 1.1; // ~1 push per paw per 1.1 s
      add("fl_wrist", 0.35 * Math.max(0, Math.sin(kneadPh)), 0, 0);
      add("fr_wrist", 0.35 * Math.max(0, Math.sin(kneadPh + Math.PI)), 0, 0);
    }

    // ---------------------------------------------------------------- bottle-brush tail (needs LBS: DQ can't scale)
    puff += ((ov.tail_mode === "puffed" ? 1 : 0) - puff) * (1 - Math.exp(-dt * (ov.tail_mode === "puffed" ? 12 : 1.5)));
    const rig = getRig();
    if (rig?.lbs && rig.boneScale) {
      rig.bones.forEach((bn, i) => {
        const m = /^tail(\d+)$/.exec(bn.name);
        rig.boneScale[i] = m ? 1 + puff * (0.9 + 0.5 * Math.min(1, Number(m[1]) / 6)) : 1; // fluffier toward the tip
      });
    }

    // ---------------------------------------------------------------- ease toward goals and apply
    const k = 1 - Math.exp(-dt * 10);
    for (const name of new Set([...cur.keys(), ...goal.keys()])) {
      const g = goal.get(name) ?? [0, 0, 0], c = cur.get(name) ?? [0, 0, 0];
      // fast channels (flicks, lashes, tremor) need a fast follower; tail/ear posture eases
      const kk = name.startsWith("ear") || name === "chest" || ov.tail_mode === "lash" || ov.tail_mode === "tip_flick" ? 1 - Math.exp(-dt * 40) : k;
      const v = [lerp(c[0], g[0], kk), lerp(c[1], g[1], kk), lerp(c[2], g[2], kk)];
      cur.set(name, v);
      if (Math.abs(v[0]) + Math.abs(v[1]) + Math.abs(v[2]) < 1e-5) continue;
      Q.setFromEuler(E.set(v[0], v[1], v[2]));
      for (const b of byName.get(name) ?? []) b.quaternion.multiply(Q);
    }

    // ?tailtip: the tucked tail's world-up yaw, root -> tip (each joint's parent already turned), eased like a flick (~25 ms)
    if (TT) { const kt = 1 - Math.exp(-dt * 40), kr = 1 - Math.exp(-dt * 8);   // release (goal back to 0 after a flick / sweep was cut short) ~0.12 s
      tail.forEach((j, i) => { tyCur[i] += (tyGoal[i] - tyCur[i]) * (tyGoal[i] === 0 ? kr : kt); if (Math.abs(tyCur[i]) < 1e-5) return;
        for (const b of byName.get(j) ?? []) { b.parent.getWorldQuaternion(LP); LY.setFromAxisAngle(UP, tyCur[i]); b.quaternion.premultiply(LQ.copy(LP).invert().multiply(LY).multiply(LP)); } }); }

    // ---------------------------------------------------------------- look-at: turn neck + head toward look_target
    // (window look-backs, the viewer during SOCIAL / name calls). Yaw about world up, measured from the base pose's
    // nose direction (rest nose = +Z). kim (damian's transitions review, "the head snaps toward the camera"): a
    // critically damped spring (~0.4 s to settle, starts from zero speed; the old first-order ease started a big
    // turn at ~7 rad/s in one frame), capped at +-70 deg and spread over chest 15% / neck 35% / head 50% so the face
    // isn't crushed at large yaw. The eyes (face.js, ~20/s) lead the head.
    let goalYaw = 0;
    const hb = byName.get("head")?.[0], nb = byName.get("neck")?.[0];
    if (LW) { const pb = byName.get("pelvis")?.[0];   // body yaw rate (world, from the pelvis forward), smoothed ~0.1 s
      if (pb && dt > 0) { pb.getWorldQuaternion(LWQ); LWV.set(0, 0, 1).applyQuaternion(LWQ); const y = Math.atan2(LWV.x, LWV.z);
        if (lwYaw != null) { const r = Math.atan2(Math.sin(y - lwYaw), Math.cos(y - lwYaw)) / dt; lwRate += (r - lwRate) * (1 - Math.exp(-dt / 0.1)); } lwYaw = y; } }
    const ownHead = ov.greet === "sniff" || ov.greet === "rub"; // kim's sniff / bunt own the head: no look-at pull
    if (out?.look_target && hb && nb && !ownHead) {
      hb.updateWorldMatrix(true, false);
      hb.getWorldPosition(LV); hb.getWorldQuaternion(LQ);
      LN.set(0, 0, 1).applyQuaternion(LQ);
      const tx = out.look_target[0] - LV.x, tz = out.look_target[2] - LV.z;
      if (Math.hypot(LN.x, LN.z) > 0.2 && Math.hypot(tx, tz) > 0.1)
        goalYaw = THREE.MathUtils.clamp(Math.atan2(LN.z * tx - LN.x * tz, LN.x * tx + LN.z * tz), -1.22, 1.22);
      if (LW) { const v = Math.abs(out?.desired_speed ?? 0), sm = THREE.MathUtils.smoothstep(v, 0.1, 0.35);
        let cap = THREE.MathUtils.degToRad(70 * (1 - sm) + 20 * sm);
        if (Math.abs(lwRate) > THREE.MathUtils.degToRad(60) && Math.sign(lwRate) === Math.sign(goalYaw)) cap *= 0.5;
        // (sadie #18: "turning to leave, the body folds into a U") turning AWAY from the look target, the look pulled the head back at it while
        // the body swung round: a cat leaving lets the look go, so while the body turns away (> 40 deg/s) the cap is 15 deg
        if (Math.abs(lwRate) > THREE.MathUtils.degToRad(40) && Math.sign(lwRate) === -Math.sign(goalYaw)) cap = Math.min(cap, THREE.MathUtils.degToRad(15));
        goalYaw = THREE.MathUtils.clamp(goalYaw, -cap, cap); }
    } else if (SL && slF > 1e-3 && !ownHead) goalYaw = gz.yaw * slF;
    { const W = ov.look_snap ? 22 : 12, n = Math.max(1, Math.ceil(dt / 0.01)), h = Math.min(dt, 0.1) / n;   // critically damped, substepped
      for (let i = 0; i < n; i++) { lookYawV += (-W * W * (lookYaw - goalYaw) - 2 * W * lookYawV) * h; lookYaw += lookYawV * h; } }
    if (Math.abs(lookYaw) > 1e-3) for (const [name, f] of [["chest", 0.15], ["neck", 0.35], ["head", 0.5]])
      for (const b of byName.get(name) ?? []) {
        b.parent.getWorldQuaternion(LP);
        LY.setFromAxisAngle(UP, f * lookYaw);
        b.quaternion.premultiply(LQ.copy(LP).invert().multiply(LY).multiply(LP)); // world-up yaw in parent space
      }
  }
  return { update };
}
