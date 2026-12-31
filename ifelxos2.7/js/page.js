/* IFelxOS2.7 page: what the scroll does to the lamp, and everything a person can press.
   The rule is the system's own (IFDS): nothing moves by itself at rest. The page draws while it is
   being scrolled, pointed at or answered, and then stops. */
(function () {
"use strict";
const root = document.documentElement, $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const query = new URLSearchParams(location.search);
const hover = matchMedia("(hover: hover) and (pointer: fine)");
const clamp = (v, a, b) => v < a ? a : v > b ? b : v, mix = (a, b, t) => a + (b - a) * t;
const ease = t => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
const ramp = (v, a, b) => ease((v - a) / (b - a));
let store = { get() { return null; }, set() {} };
try { localStorage.getItem("x"); store = { get: k => localStorage.getItem("ifelxos27." + k), set: (k, v) => localStorage.setItem("ifelxos27." + k, v) }; } catch (e) { /* file:// with storage off */ }

/* less motion: what the browser says, unless the Animations tile said otherwise */
const less = matchMedia("(prefers-reduced-motion: reduce)");
const calm = { said: store.get("motion"), get matches() { return this.said ? this.said === "off" : less.matches; } };
root.classList.toggle("calm", calm.matches);

/* ══ The scene, chapter by chapter ══════════════════════════════════════════
   at: 0 when the chapter's top meets the top of the window, 1 when its end meets the bottom.
   x y: where the logo's middle is (parts of the window, from its middle; x turns around in Arabic)
   s: the disc's radius (parts of the window's smaller usable side)   yaw pitch: radians
   ex: how far the three layers are apart     az r lz: the lamp around the logo (0deg right, 90deg above)
   pow cone: its strength and its width       rim: the accent light on the far side */
const WIDE = [
    { c: "top",     at: 0,    x: .225, y: .035, s: .43, yaw: -.10, pitch: .03,  ex: 0,    az: 168, r: 1.85, lz: .62, pow: 1.00, cone: .74, rim: .55 },
    { c: "top",     at: .55,  x: .225, y: .03,  s: .44, yaw: .02,  pitch: .00,  ex: 0,    az: 84,  r: 1.55, lz: .80, pow: 1.10, cone: .74, rim: .50 },
    { c: "top",     at: 1,    x: .18,  y: .02,  s: .42, yaw: .10,  pitch: .14,  ex: 0,    az: 30,  r: 1.60, lz: 1.0, pow: 1.05, cone: .76, rim: .60 },
    { c: "layers",  at: .04,  x: .02,  y: -.10, s: .34, yaw: .42,  pitch: .80,  ex: .12,  az: 14,  r: 1.70, lz: 1.5, pow: .95,  cone: .74, rim: .70 },
    { c: "layers",  at: .66,  x: -.035,y: -.11, s: .285,yaw: .48,  pitch: .96,  ex: 1,    az: -40, r: 2.10, lz: 1.5, pow: .84,  cone: .70, rim: .80 },
    { c: "layers",  at: 1,    x: -.035,y: -.11, s: .285,yaw: .42,  pitch: .94,  ex: 1,    az: -88, r: 2.10, lz: 1.5, pow: .84,  cone: .70, rim: .80 },
    { c: "desktop", at: .06,  x: .25,  y: .16,  s: .33, yaw: -.22, pitch: .10,  ex: 0,    az: -190,r: 1.80, lz: .70, pow: .95,  cone: .80, rim: .60 },
    { c: "desktop", at: 1,    x: .16,  y: .10,  s: .62, yaw: -.05, pitch: .03,  ex: 0,    az: -232,r: 1.60, lz: .60, pow: .60,  cone: .80, rim: .45 },
    { c: "details", at: 0,    x: .10,  y: .00,  s: .96, yaw: .06,  pitch: 0,    ex: 0,    az: -262,r: 1.25, lz: .46, pow: .17,  cone: .84, rim: .30 },
    { c: "details", at: 1,    x: -.06, y: .04,  s: 1.05,yaw: -.06, pitch: 0,    ex: 0,    az: -398,r: 1.25, lz: .46, pow: .17,  cone: .84, rim: .30 },
    { c: "return",  at: 0,    x: .19,  y: -.02, s: .40, yaw: -.24, pitch: .05,  ex: 0,    az: -404,r: 1.70, lz: .90, pow: 1.05, cone: .74, rim: .45 },
    { c: "return",  at: .24,  x: .19,  y: -.02, s: .40, yaw: -.22, pitch: .05,  ex: 0,    az: -416,r: 1.70, lz: .90, pow: 1.00, cone: .74, rim: .45 },
    { c: "return",  at: .34,  x: .19,  y: -.02, s: .40, yaw: -.21, pitch: .04,  ex: 0,    az: -424,r: 1.70, lz: .80, pow: .015, cone: .74, rim: .30 },
    { c: "return",  at: .44,  x: .19,  y: -.02, s: .40, yaw: -.20, pitch: .04,  ex: 0,    az: -430,r: 1.75, lz: .55, pow: .015, cone: .70, rim: .26 },
    { c: "return",  at: .50,  x: .19,  y: -.02, s: .40, yaw: -.19, pitch: .04,  ex: 0,    az: -434,r: 1.75, lz: .55, pow: .30,  cone: .52, rim: .26 },
    { c: "return",  at: .55,  x: .19,  y: -.02, s: .40, yaw: -.18, pitch: .03,  ex: 0,    az: -438,r: 1.75, lz: .55, pow: .012, cone: .52, rim: .24 },
    { c: "return",  at: .61,  x: .19,  y: -.02, s: .40, yaw: -.17, pitch: .03,  ex: 0,    az: -444,r: 1.70, lz: .60, pow: .34,  cone: .56, rim: .24 },
    { c: "return",  at: .67,  x: .19,  y: -.02, s: .40, yaw: -.16, pitch: .02,  ex: 0,    az: -450,r: 1.70, lz: .70, pow: .012, cone: .60, rim: .24 },
    { c: "return",  at: .82,  x: .19,  y: -.02, s: .41, yaw: -.10, pitch: .01,  ex: 0,    az: -486,r: 1.55, lz: 1.0, pow: 1.25, cone: .78, rim: .55 },
    { c: "return",  at: 1,    x: .17,  y: 0,    s: .41, yaw: -.06, pitch: 0,    ex: 0,    az: -520,r: 1.50, lz: 1.1, pow: 1.15, cone: .78, rim: .60 },
    { c: "get",     at: 0,    x: 0,    y: .12,  s: .33, yaw: 0,    pitch: 0,    ex: 0,    az: -630,r: 1.45, lz: 1.0, pow: 1.20, cone: .80, rim: .85 },
    { c: "get",     at: 1,    x: 0,    y: .12,  s: .33, yaw: 0,    pitch: 0,    ex: 0,    az: -660,r: 1.70, lz: .70, pow: .50,  cone: .80, rim: .60 },
];
/* an upright window: the same light, the logo above the words */
const TALL = {
    top:     { x: 0,   y: .13,  s: .43 },
    layers:  { x: 0,   y: .015, s: .34 },
    desktop: { x: 0,   y: .20,  s: .46, pow: .045 },         // behind the words, so almost dark
    details: { x: 0,   y: .04,  s: .80 },
    return:  { x: 0,   y: .04,  s: .42 },
    get:     { x: 0,   y: .17,  s: .38 },
};
const FIELDS = ["x", "y", "s", "yaw", "pitch", "ex", "az", "r", "lz", "pow", "cone", "rim"];
const LAMP = { az: 1, r: 1, lz: 1, pow: 1 };               // these swing on a spring, the rest follow

/* ══ State ══════════════════════════════════════════════════════════════════ */
const chapters = $$("[data-chapter]");
let W = 0, H = 0, tall = false, dir = 1, stops = [], keys = [], scrollY0 = -1, speed = 0;
const cur = {}, vel = {}, goal = {};
let primed = false, power = calm.matches || query.has("still") ? 1 : 0, born = 0;
let lampOn = 1, bright = 1, carry = 0, key = [1, 1, 1], keyGoal = [1, 1, 1], rim = [0, 0, 0], rimGoal = [0, 0, 0], room = 0, roomGoal = 0;
const ptr = { x: 0, y: 0, gx: 0, gy: 0 };

const canvas = $("#lamp"), flat = $("#flat");
const lamp = query.has("nogl") || !window.IFLamp ? null : window.IFLamp(canvas);
let light = lamp;
function noLight() { light = null; canvas.hidden = true; flat.hidden = false; wake(); }
if (lamp) lamp.onlost = noLight; else { canvas.hidden = true; flat.hidden = false; }

/* ══ Measuring ══════════════════════════════════════════════════════════════ */
let detail = 1, resting = false, resized = false;                            // detail drops when frames take too long, see frame()
function sizeCanvas() {
    if (!light) return;
    const w = canvas.clientWidth, h = canvas.clientHeight, most = hover.matches ? 2.6e6 : 1.1e6;
    let s = Math.min(window.devicePixelRatio || 1, 2);
    if (w * h * s * s > most) s = Math.sqrt(most / (w * h));
    light.resize(w, h, s * Math.min(1, detail * (resting ? 1.7 : 1)));
}
function measure() {
    W = window.innerWidth; H = window.innerHeight; tall = W <= H * 1.1; dir = root.dir === "rtl" ? -1 : 1;
    const y = window.scrollY;
    stops = chapters.map(c => { const r = c.getBoundingClientRect(); return { id: c.id, top: r.top + y, h: r.height }; });
    const by = Object.fromEntries(stops.map(s => [s.id, s]));
    keys = WIDE.map(k => {
        const s = by[k.c], o = { ...k, px: s.top + k.at * Math.max(1, s.h - H) };
        if (tall) { const t = TALL[k.c]; Object.assign(o, t); if (k.c === "layers") { o.yaw = k.yaw * .8; o.pitch = k.pitch * .9; } }
        return o;
    }).sort((a, b) => a.px - b.px);
    sizeCanvas(); placeCards(); segs(); scrollY0 = -1; wake();
}

/* where the scene wants to be at this scroll position */
function aim(y) {
    let i = 0; while (i < keys.length - 2 && y > keys[i + 1].px) i++;
    const a = keys[i], b = keys[i + 1], t = clamp((y - a.px) / Math.max(1, b.px - a.px), 0, 1), e = ease(t);
    for (const f of FIELDS) goal[f] = mix(a[f], b[f], LAMP[f] && f !== "pow" ? t : e);
    if (calm.matches) { const n = t < .5 ? a : b; for (const f of FIELDS) goal[f] = n[f]; goal.ex = n.ex; }
    else {
        /* it breathes with the distance travelled, and a little with how fast */
        goal.pow *= 1 + .09 * Math.sin(y / H * 2.6) + Math.min(.16, Math.abs(speed) * .00009);
    }
    goal.pow *= lampOn * bright;
    goal.x *= dir;
    /* seen from the front the logo turns with the language; standing open it is read from the left in both */
    goal.yaw *= mix(dir, 1, clamp(goal.ex * 4, 0, 1));
    /* the last part is read on past the logo, which goes up with it */
    const here = stops.find(q => q.id === "desktop");         // a light desktop lights the room it stands in, not the next one
    roomGoal = desk.theme === "light" ? clamp((y - here.top) / H + 1, 0, 1) * clamp(1 - (y - here.top - here.h + H * 1.3) / H, 0, 1) : 0;
    const end = stops[stops.length - 1]; carry = Math.max(0, (y - end.top) / H);
}

/* ══ A frame ════════════════════════════════════════════════════════════════ */
let running = false, last = 0, slow = 0, seen = 0;
function wake() { if (!running) { running = true; last = 0; requestAnimationFrame(frame); } }

function frame(now) {
    const dt = last ? Math.min(.05, (now - last) / 1000) : 1 / 60, first = !last; last = now;
    const y = window.scrollY, moved = y !== scrollY0;
    speed = moved && scrollY0 >= 0 ? mix(speed, (y - scrollY0) / dt, .3) : speed * Math.exp(-dt * 7);
    if (Math.abs(speed) < 4) speed = 0;
    scrollY0 = y; aim(y);

    let live = moved || speed !== 0;
    const snap = !primed || calm.matches || query.has("still");
    for (const f of FIELDS) {
        if (snap) { cur[f] = goal[f]; vel[f] = 0; continue; }
        if (LAMP[f]) {                                      // a lamp on a cable: it arrives, goes a little past, settles
            const w = f === "pow" ? 11 : 7.6, z = f === "pow" ? .8 : .66, n = 3, h = dt / n;
            for (let i = 0; i < n; i++) { vel[f] += (w * w * (goal[f] - cur[f]) - 2 * z * w * vel[f]) * h; cur[f] += vel[f] * h; }
        } else cur[f] += (goal[f] - cur[f]) * (1 - Math.exp(-dt * 10));
        const eps = f === "az" ? .06 : .0006;
        if (Math.abs(goal[f] - cur[f]) > eps || Math.abs(vel[f] || 0) > eps * 6) live = true; else { cur[f] = goal[f]; vel[f] = 0; }
    }
    primed = true;
    /* the lamp is switched on once */
    if (power < 1) { if (!born) born = now; power = clamp((now - born - 220) / 1900, 0, 1); live = true; }
    for (let i = 0; i < 3; i++) for (const [c, g] of [[key, keyGoal], [rim, rimGoal]]) {
        c[i] = snap ? g[i] : c[i] + (g[i] - c[i]) * (1 - Math.exp(-dt * 9));
        if (Math.abs(c[i] - g[i]) > .002) live = true; else c[i] = g[i];
    }
    room = snap ? roomGoal : room + (roomGoal - room) * (1 - Math.exp(-dt * 6)); if (Math.abs(room - roomGoal) > .003) live = true; else room = roomGoal;
    ptr.x += (ptr.gx - ptr.x) * (1 - Math.exp(-dt * 5)); ptr.y += (ptr.gy - ptr.y) * (1 - Math.exp(-dt * 5));
    if (Math.abs(ptr.x - ptr.gx) + Math.abs(ptr.y - ptr.gy) > .004) live = true;

    const s = scene();
    let more = false;
    if (light) {
        /* a canvas loses its picture with its size: only right before it is drawn again */
        if (resized || (detail < 1 && resting === live)) { resting = !live; resized = false; sizeCanvas(); }
        more = light.draw(s, live);
    } else drawFlat(s);
    if (live || moved || first) page(y, s);

    /* too slow for this computer: fewer pixels, for good */
    if (live && !first && light) {
        seen++; slow = mix(slow, dt, .12);
        if (seen > 24 && slow > .025 && detail > .42) { detail *= .8; seen = 4; slow = 1 / 60; resized = true; }
    }
    if (live || more) requestAnimationFrame(frame); else running = false;
}

const scn = { z: [0, 0, 0], lamp: [0, 0, 0], aim: [0, 0, 0], key, rim, rimDir: [0, 0, 0] };
const RAD = Math.PI / 180;
function scene() {
    const s = scn, on = 1 - Math.pow(1 - power, 3), flip = dir < 0;
    /* switching on: the light comes from behind the edge and opens */
    const az = (flip ? 180 - cur.az : cur.az) * RAD + (1 - on) * (flip ? -.95 : .95), r = cur.r + (1 - on) * .5;
    s.x = cur.x; s.y = cur.y + carry; s.unit = cur.s * Math.min(H, W * (tall ? 1.02 : .72 - .14 * cur.ex));
    s.yaw = cur.yaw + ptr.x * .05; s.pitch = cur.pitch - ptr.y * .035;
    s.z[0] = .0; s.z[1] = .052 + cur.ex * .60; s.z[2] = .120 + cur.ex * 1.24;
    s.mid = cur.ex * .62; s.dist = 5.2 + cur.ex * 4.5;
    s.lamp[0] = Math.cos(az) * r + ptr.x * .16; s.lamp[1] = Math.sin(az) * r + ptr.y * .16; s.lamp[2] = .12 + cur.lz + cur.ex * .9;
    s.aim[0] = Math.cos(az) * -.12; s.aim[1] = Math.sin(az) * -.12; s.aim[2] = cur.ex * .5;
    s.cone = mix(.34, cur.cone, on) + room * .1; s.pow = Math.max(0, cur.pow) * on * on * (1 + room * .5);
    s.amb = .035 + room * .10; s.wall = .0125; s.soft = .10 + cur.ex * .05;
    s.rimK = cur.rim * 1.5 * mix(.25, 1, on);
    s.rimDir[0] = -Math.cos(az); s.rimDir[1] = -Math.sin(az); s.rimDir[2] = .42;
    s.key = key; s.rim = rim;
    return s;
}
/* a point of the scene on the screen, in px (the same camera as the shader's) */
function project(s, x, y, z) {
    const cy = Math.cos(s.yaw), sy = Math.sin(s.yaw), cp = Math.cos(s.pitch), sp = Math.sin(s.pitch);
    z -= s.mid; const q = sy * x + cy * z, X = cy * x - sy * z, Y = cp * y + sp * q, k = s.dist / (s.dist - (cp * q - sp * y));
    return [W / 2 + s.x * W + X * k * s.unit, H / 2 - s.y * H - Y * k * s.unit];
}
function drawFlat(s) {
    const d = s.unit * 2, st = flat.style, p = project(s, s.lamp[0], s.lamp[1], 0);
    st.setProperty("--d", d + "px"); st.setProperty("--fx", W / 2 + s.x * W - s.unit + "px"); st.setProperty("--fy", H / 2 - s.y * H - s.unit + "px");
    st.setProperty("--sx", -s.lamp[0] * 26 + "px"); st.setProperty("--sy", s.lamp[1] * 26 + "px");
    st.opacity = clamp(.12 + s.pow, 0, 1); root.style.setProperty("--lx", p[0] + "px"); root.style.setProperty("--ly", p[1] + "px");
}

/* ══ What the light does to the page ════════════════════════════════════════ */
const lit = $$(".lit"), wipes = $$(".wipe"), layerItems = $$("#stack li"), leads = $$("#leads path"), stepItems = $$("#steps li");
const screenEl = $("#screen"), roomEl = $(".screen-room"), navs = $$('.tiles a[href^="#"]'), dots = $("#dots");
let cards = [], here = "", keyCss = "";
function placeCards() {
    const y = window.scrollY;
    cards = $$(".card").map(el => {
        const old = el.style.getPropertyValue("--py"); el.style.setProperty("--py", "0px");
        const r = el.getBoundingClientRect(); if (old) el.style.setProperty("--py", old);
        const d = +el.dataset.depth; el.style.setProperty("--d", d);
        return { el, d, top: r.top + y, left: r.left, w: r.width, h: r.height };
    });
}
function progress(id) { const s = stops.find(q => q.id === id); return (window.scrollY - s.top) / Math.max(1, s.h - H); }

function page(y, s) {
    const p = project(s, s.lamp[0], s.lamp[1], 0), lx = p[0], ly = p[1];
    const kc = key.map(v => Math.round(255 * Math.pow(clamp(v, 0, 1), 1 / 2.2))).join(",");
    if (kc !== keyCss) { keyCss = kc; root.style.setProperty("--key", kc); }

    for (const el of lit) {
        const r = el.getBoundingClientRect(); if (r.bottom < -80 || r.top > H + 80) continue;
        el.style.setProperty("--mx", (lx - r.left).toFixed(1) + "px"); el.style.setProperty("--my", (ly - r.top).toFixed(1) + "px");
    }
    if (!calm.matches) for (const el of wipes) {
        const r = el.getBoundingClientRect(); if (r.top > H + 40) { el.style.setProperty("--w", 0); continue; }
        const pinned = el.parentElement.matches(".layers-in, .return-in");
        const w = pinned ? 1 - clamp((stops.find(q => q.id === el.closest("[data-chapter]").id).top - y) / (H * .7), 0, 1) : clamp((H * .98 - r.top) / (H * .34), 0, 1);
        el.style.setProperty("--w", w.toFixed(4));
    }
    /* cards: the nearer ones travel faster, all are lit from where the lamp is */
    for (const c of cards) {
        const top = c.top - y; if (top > H * 1.25 || top + c.h < -H * .25) continue;
        const off = calm.matches ? 0 : ((top + c.h / 2) - H / 2) * (c.d - .35) * (tall ? .05 : .17), st = c.el.style;
        const dx = c.left + c.w / 2 - lx, dy = top + off + c.h / 2 - ly, l = Math.hypot(dx, dy) || 1, q = Math.min(1, l / 420);
        st.setProperty("--py", off.toFixed(1) + "px");
        st.setProperty("--ex", (lx - c.left).toFixed(0) + "px"); st.setProperty("--ey", (ly - top - off).toFixed(0) + "px");
        st.setProperty("--hx", (dx / l * q).toFixed(3)); st.setProperty("--hy", (dy / l * q).toFixed(3));
    }
    /* the screen lies back until it is reached */
    const sr = roomEl.getBoundingClientRect();
    if (sr.top < H * 1.3 && sr.bottom > -200) screenEl.style.setProperty("--tilt", calm.matches ? 0 : clamp((sr.top - H * .24) / (H * .72), 0, 1).toFixed(4));

    /* the three layers, one after the other */
    const lp = progress("layers");
    if (lp > -.5 && lp < 1.5) layerItems.forEach((el, i) => {
        const a = .13 + i * .22, on = calm.matches ? 1 : ramp(lp, a, a + .13), solo = i < 2 ? on * (1 - ramp(lp, a + .20, a + .25)) : on;
        el.style.setProperty("--on", on.toFixed(3)); el.style.setProperty("--solo", (calm.matches ? +(Math.round(clamp(lp, 0, 1) * 2) === i) : solo).toFixed(3));
        if (!tall) {
            const r = el.getBoundingClientRect(), ex = dir > 0 ? r.left - 18 : r.right + 18, ey = r.top + 15, edge = dir > 0 ? [.985, .755, .52][i] : [-.985, -.755, -.56][i], py = dir > 0 ? [-.17, .0, .39][i] : [.12, .1, -.46][i];
            const q = project(s, edge, py, s.z[i] + [.026, .034, .058][i]);
            leads[i].setAttribute("d", `M${ex.toFixed(1)} ${ey.toFixed(1)}L${(ex - dir * 34).toFixed(1)} ${ey.toFixed(1)}L${q[0].toFixed(1)} ${q[1].toFixed(1)}`);
            leads[i].setAttribute("pathLength", 1); leads[i].style.setProperty("--on", on.toFixed(3));
        }
    });
    /* the update that goes wrong */
    const rp = progress("return");
    if (rp > -.5 && rp < 1.5) {
        const T = [[-.2, .02, .22, .27], [.27, .32, .42, .455], [.455, .49, .655, .685], [.685, .74, 2, 3]];
        stepItems.forEach((el, i) => {
            const t = T[i], a = ramp(rp, t[0], t[1]), b = ramp(rp, t[2], t[3]);
            el.style.setProperty("--on", (calm.matches ? +(rp >= t[0] && rp < t[3]) : a * (1 - b)).toFixed(3)); el.style.setProperty("--from", b > 0 ? "-18px" : "18px");
        });
    }
    /* the dock: the page's parts are its workspaces */
    let at = 0; stops.forEach((q, i) => { if (y > q.top - H * .45) at = i; });
    if (y + H > document.documentElement.scrollHeight - 4) at = stops.length - 1;
    if (stops[at].id !== here) {
        here = stops[at].id;
        [...dots.children].forEach((d, i) => { d.classList.toggle("now", i === at); if (i <= at) d.classList.add("seen"); });
        navs.forEach((a, i) => i === at - 1 ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current"));
    }
}

/* ══ Things to press ════════════════════════════════════════════════════════ */
/* segmented controls: the thumb slides, as in the system */
function segs() {
    $$(".seg").forEach(g => {
        const b = g.querySelector('[aria-pressed="true"]'), t = g.querySelector(".seg-thumb"); if (!b) return;
        t.style.setProperty("--tx", b.offsetLeft + "px"); /* 0 while the dock is shut */ t.style.setProperty("--tw", b.offsetWidth + "px");
    });
}
function pick(name, v) { $$(`[data-seg="${name}"] button`).forEach(b => b.setAttribute("aria-pressed", String(b.dataset.v === v))); segs(); }
document.addEventListener("click", e => {
    const b = e.target.closest(".seg button"); if (!b) return;
    const n = b.closest(".seg").dataset.seg, v = b.dataset.v;
    if (n === "lang") setLang(v, true); else if (n === "desklang") showDesk(v, desk.theme); else showDesk(desk.lang, v);
});

/* the desktop: four real pictures, each drawn over the last along the mark's slant */
const desk = { lang: "en", theme: "dark", n: 1, img: screenEl.querySelector("img") };
function deskImage(k) {
    let i = screenEl.querySelector(`[data-desk="${k}"]`); if (i) return i;
    i = desk.img.cloneNode(); i.dataset.desk = k; i.srcset = `img/desk-${k}-s.webp 1080w, img/desk-${k}.webp 1920w`; i.src = `img/desk-${k}.webp`;
    i.style.zIndex = 0; i.setAttribute("aria-hidden", "true"); screenEl.prepend(i); return i;
}
function showDesk(lang, theme) {
    const turn = lang !== desk.lang, k = lang + "-" + theme, was = desk.img;
    desk.lang = lang; desk.theme = theme; pick("desklang", lang); pick("theme", theme); wake();
    const i = deskImage(k); if (i === was) return;
    desk.img = i; was.setAttribute("aria-hidden", "true"); i.removeAttribute("aria-hidden");
    const go = () => {
        if (desk.img !== i) return;
        i.style.zIndex = ++desk.n;
        if (calm.matches || !i.animate) return;
        /* the edge leans like the iF; for a change of language it runs the way the new language is read */
        const rtl = turn ? lang === "ar" : dir < 0, sk = 23.4, a = rtl ? [[100 + sk, 0], [100, 100]] : [[0, 0], [-sk, 100]], z = rtl ? [[0, 0], [-sk, 100]] : [[100 + sk, 0], [100, 100]], far = rtl ? 140 : -40;
        const poly = q => `polygon(${far}% 0%, ${q[0][0]}% 0%, ${q[1][0]}% 100%, ${far}% 100%)`;
        i.animate([{ clipPath: poly(a) }, { clipPath: poly(z) }], { duration: 780, easing: "cubic-bezier(.6,.04,.2,1)" });
    };
    i.decode ? i.decode().then(go, go) : go();
}

/* accents: the twelve of Settings > Appearance */
const ACCENTS = ["#155AB6", "#2F7BEA", "#0E8C9C", "#2E7D63", "#5E9C2E", "#C7901A", "#B65015", "#B61548", "#C0368C", "#8A4FBE", "#5B4FD8", "#3A3A3A"];
const NAMES = { en: ["IFelx blue", "Sky", "Teal", "Pine", "Leaf", "Amber", "Rust", "Crimson", "Magenta", "Violet", "Indigo", "Graphite"],
                ar: ["أزرق IFelx", "سماوي", "فيروزي", "صنوبري", "أخضر", "كهرماني", "صدئي", "قرمزي", "أرجواني", "بنفسجي", "نيلي", "رمادي"] };
const lin = v => Math.pow(v, 2.2), rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
const box = $("#swatches");
ACCENTS.forEach((c, i) => {
    const b = document.createElement("button"); b.type = "button"; b.setAttribute("role", "radio"); b.style.setProperty("--c", c); b.dataset.c = c;
    b.addEventListener("click", () => setAccent(i)); box.append(b);
});
box.addEventListener("keydown", e => {
    const step = { ArrowRight: dir, ArrowLeft: -dir, ArrowDown: 1, ArrowUp: -1 }[e.key]; if (!step) return;
    e.preventDefault(); const n = (+[...box.children].findIndex(b => b.getAttribute("aria-checked") === "true") + step + 12) % 12; setAccent(n); box.children[n].focus();
});
function setAccent(i) {
    const c = rgb(ACCENTS[i]), t = c.map(v => Math.round(255 * mix(v, 1, .5)));
    root.style.setProperty("--accent", ACCENTS[i]); root.style.setProperty("--accent-text", i ? `rgb(${t})` : "#7AAFFF");
    /* as a light it has the colour's hue at a lamp's strength */
    const l = c.map(lin), m = Math.max(...l); rimGoal = l.map(v => mix(v / m, 1, .06)); rimGoal.forEach((v, n) => { rimGoal[n] = v; });
    [...box.children].forEach((b, n) => { b.setAttribute("aria-checked", String(n === i)); b.tabIndex = n === i ? 0 : -1; });
    wake();
}

/* night light: the lamp's own colour, by temperature */
function kelvin(k) {
    const t = k / 100, r = 255, g = 99.4708 * Math.log(t) - 161.1196, b = t <= 19 ? 0 : 138.5177 * Math.log(t - 10) - 305.0448;
    const w = [255, 99.4708 * Math.log(65) - 161.1196, 138.5177 * Math.log(55) - 305.0448];
    return [r / w[0], g / w[1], b / w[2]].map(v => lin(clamp(v, 0, 1)));
}
const slider = $("#kelvin"), out = $("#kelvinOut");
const nightTile = $("#tNight");
function setKelvin() {
    const warm = +slider.value < 6500; out.textContent = slider.value + " K"; keyGoal = kelvin(+slider.value); wake();
    nightTile.setAttribute("aria-pressed", String(warm)); nightTile.querySelector("small").textContent = warm ? slider.value + " K" : word("off");
}
nightTile.addEventListener("click", () => { slider.value = +slider.value < 6500 ? 6500 : 3400; setKelvin(); });
slider.addEventListener("input", setKelvin);

/* cards lean towards the pointer and come nearer */
$$(".card").forEach(el => { const s = document.createElement("span"); s.className = "sheen"; el.append(s); });
if (hover.matches) $$(".card").forEach(el => {
    el.addEventListener("pointermove", e => {
        if (e.pointerType === "touch") return;
        const r = el.getBoundingClientRect(), x = clamp((e.clientX - r.left) / r.width, 0, 1), y = clamp((e.clientY - r.top) / r.height, 0, 1), st = el.style;
        st.setProperty("--gx", x * 100 + "%"); st.setProperty("--gy", y * 100 + "%"); st.setProperty("--up", 1); el.style.zIndex = 3;
        if (!calm.matches) { const k = 7 * Math.min(1, 420 / r.width); st.setProperty("--ry", ((x - .5) * k).toFixed(2) + "deg"); st.setProperty("--rx", ((.5 - y) * k).toFixed(2) + "deg"); }
    });
    el.addEventListener("pointerleave", () => { for (const p of ["--up", "--rx", "--ry"]) el.style.removeProperty(p); el.style.zIndex = ""; });
});
if (hover.matches && !calm.matches) window.addEventListener("pointermove", e => { ptr.gx = e.clientX / W * 2 - 1; ptr.gy = 1 - e.clientY / H * 2; wake(); }, { passive: true });

/* the dock's own controls: each one does what it says to this page */
chapters.forEach(c => { const a = document.createElement("a"); a.href = "#" + c.id; a.tabIndex = -1; dots.append(a); });
const motionTile = $("#tMotion"), brightEl = $("#bright"), powerEl = $("#lampPower");
function showMotion() { const on = !calm.matches; root.classList.toggle("calm", !on); motionTile.setAttribute("aria-pressed", String(on)); motionTile.querySelector("small").textContent = word(on ? "on" : "off"); }
motionTile.addEventListener("click", () => { calm.said = calm.matches ? "on" : "off"; store.set("motion", calm.said); showMotion(); measure(); });
brightEl.addEventListener("input", () => { brightEl.style.setProperty("--v", brightEl.value); bright = .25 + brightEl.value / 100; setLamp(1); });
function setLamp(v) { lampOn = v || .012; powerEl.setAttribute("aria-pressed", String(!!v)); wake(); }
powerEl.addEventListener("click", () => setLamp(powerEl.getAttribute("aria-pressed") === "true" ? 0 : 1));
$("#lampAgain").addEventListener("click", () => { openDock(false); setLamp(1); window.scrollTo({ top: 0, behavior: "instant" }); if (!calm.matches) { power = 0; born = 0; } wake(); });
const netIcon = $(".dock-start .ic"), net = () => netIcon.classList.toggle("off", !navigator.onLine); net(); window.addEventListener("online", net); window.addEventListener("offline", net);

/* the clock, written as sys_time_str, sys_date_short and sys_date_str write it */
const DAYS = { en: "Sunday Monday Tuesday Wednesday Thursday Friday Saturday".split(" "), ar: "الأحد الاثنين الثلاثاء الأربعاء الخميس الجمعة السبت".split(" ") };
const MONTHS = { en: "January February March April May June July August September October November December".split(" "), ar: "يناير فبراير مارس أبريل مايو يونيو يوليو أغسطس سبتمبر أكتوبر نوفمبر ديسمبر".split(" ") };
let ticking = 0;
function tick() {
    const d = new Date(), l = root.lang, m = MONTHS[l][d.getMonth()], two = n => String(n).padStart(2, "0");
    $("#clock").textContent = `${two(d.getHours())}:${two(d.getMinutes())}   ${d.getDate()} ${l === "en" ? m.slice(0, 3) : m}`;
    $("#fullDate").textContent = `${DAYS[l][d.getDay()]} ${d.getDate()} ${m} ${d.getFullYear()}`;
    clearTimeout(ticking); ticking = setTimeout(tick, 60050 - d.getSeconds() * 1000 - d.getMilliseconds());
}

/* the dock */
const dock = $("#dock"), opener = $("#dockOpen");
function openDock(v) { dock.classList.toggle("is-open", v); opener.setAttribute("aria-expanded", String(v)); if (v) segs(); }
opener.addEventListener("click", () => openDock(!dock.classList.contains("is-open")));
document.addEventListener("click", e => { if (!dock.contains(e.target)) openDock(false); });
document.addEventListener("keydown", e => { if (e.key === "Escape" && dock.classList.contains("is-open")) { openDock(false); opener.focus(); } });
dock.addEventListener("focusout", e => { if (e.relatedTarget && !dock.contains(e.relatedTarget)) openDock(false); });
$$(".tiles a").forEach(a => a.addEventListener("click", () => openDock(false)));

/* the download, and the checksum */
const dl = $("#download"); if (!dl.getAttribute("href")) { dl.hidden = true; $("#wait").hidden = false; }
$("#copy").addEventListener("click", async () => {
    const v = $("#sum").textContent; let ok = true;
    try { await navigator.clipboard.writeText(v); }
    catch (e) { const r = document.createRange(); r.selectNodeContents($("#sum")); const g = getSelection(); g.removeAllRanges(); g.addRange(r); ok = document.execCommand("copy"); }
    if (!ok) return;
    const b = $("#copy"), t = window.IFText[root.lang].copied; b.textContent = t; $("#say").textContent = t; setTimeout(() => { b.textContent = word("copy"); }, 1800);
});

/* ══ Language ═══════════════════════════════════════════════════════════════ */
const EN = {}; $$("[data-t]").forEach(el => { EN[el.dataset.t] = el.textContent; }); $$("[data-alt]").forEach(el => { EN[el.dataset.alt] = el.alt; });
EN.on = "On"; EN.off = "Off"; $$("[data-title]").forEach(b => { b.dataset.en = b.title; });
function word(k) { return root.lang === "ar" ? window.IFText.ar[k] || EN[k] : EN[k]; }
function setLang(l, byHand) {
    /* keep the reader in the same place of the same chapter */
    const y = window.scrollY, i = Math.max(0, stops.findIndex((s, n) => y < s.top + s.h || n === stops.length - 1)), part = stops[i] ? (y - stops[i].top) / stops[i].h : 0;
    root.lang = l; root.dir = l === "ar" ? "rtl" : "ltr";
    $$("[data-t]").forEach(el => { el.textContent = word(el.dataset.t); }); $$("[data-alt]").forEach(el => { el.alt = word(el.dataset.alt); });
    [...box.children].forEach((b, n) => { b.setAttribute("aria-label", NAMES[l][n]); b.title = NAMES[l][n]; });
    $$("[data-title]").forEach(b => { b.title = l === "ar" ? window.IFText.ar[b.dataset.title] : b.dataset.en; b.setAttribute("aria-label", b.title); });
    pick("lang", l); showDesk(l, desk.theme); here = ""; tick(); showMotion(); setKelvin();
    if (byHand) { store.set("lang", l); measure(); window.scrollTo({ top: stops[i].top + part * stops[i].h, behavior: "instant" }); }
}

/* ══ Start ══════════════════════════════════════════════════════════════════ */
setAccent(0); keyGoal = kelvin(6500); rim = rimGoal.slice(); key = keyGoal.slice(); scn.key = key; scn.rim = rim;
const asked = query.get("lang") || store.get("lang");
desk.lang = "en"; if (query.get("theme") === "light") showDesk("en", "light");
setLang(asked === "ar" || asked === "en" ? asked : "en", false);
measure();
let rt = 0; window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(measure, 80); });
window.addEventListener("scroll", wake, { passive: true });
window.addEventListener("load", measure);
if (document.fonts && document.fonts.ready) document.fonts.ready.then(measure);
less.addEventListener("change", () => { showMotion(); measure(); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) wake(); });
/* the other three desktops, once there is nothing better to do */
const idle = window.requestIdleCallback || (f => setTimeout(f, 1500));
window.addEventListener("load", () => idle(() => ["en-light", "ar-dark", "ar-light", "en-dark"].forEach(deskImage)));
/* for the tests */
window.IFPage = { get state() { return { ...cur, detail, running, scale: light ? light.scale : 0, gl: !!light, size: light ? light.size : null, speed }; }, keys: () => keys.map(k => [k.c, k.at, Math.round(k.px)]), setAccent };
})();
