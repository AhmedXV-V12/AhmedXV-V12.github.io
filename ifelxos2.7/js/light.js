/* IFelxOS2.7 page - the lamp.
   One spotlight in a dark room, and the IFelx logo as a solid object under it:
   the black disc, the graphite tile and the white mark, each with its real
   shape (traced from ifelxui/branding/logo.png) and a thickness of its own.
   A ray per pixel, one soft shadow, nothing drawn while nothing moves.
   No library, no network: it runs from a file:// address. */
(function () {
"use strict";

/* ── The mark, in the logo's own pixels (1080 wide). [x, y, corner radius] ── */
const PIECES = [
    [[324.9, 570.7, 9], [412.9, 570.7, 9], [321.9, 814.9, 1], [234.0, 814.9, 1]],   // the i
    [[371.0, 449.3, 9], [458.9, 449.3, 9], [429.5, 527.7, 9], [341.6, 527.7, 9]],   // its dot
    [[581.8, 287.0, 9], [669.8, 287.0, 9], [471.9, 814.9, 1], [384.0, 814.9, 1]],   // the F's stem
    [[697.7, 287.0, 1], [860.5, 287.0, 9], [831.2, 365.2, 9], [668.3, 365.2, 1]],   // upper arm
    [[639.1, 449.3, 1], [802.0, 449.3, 9], [772.5, 527.7, 9], [609.7, 527.7, 1]],   // lower arm
];
const CX = 545, CY = 534, R = 534;                 // the disc's centre and radius
const N = 288, SPAN = 0.72;                        // distance map: N x N over [-SPAN, SPAN]

function outline(q) {                              // corners turned into short arcs
    const out = [], n = q.length;
    for (let i = 0; i < n; i++) {
        const [x, y, r] = q[i], a = q[(i + n - 1) % n], b = q[(i + 1) % n];
        let ax = a[0] - x, ay = a[1] - y, bx = b[0] - x, by = b[1] - y;
        const la = Math.hypot(ax, ay), lb = Math.hypot(bx, by);
        ax /= la; ay /= la; bx /= lb; by /= lb;
        const half = Math.acos(ax * bx + ay * by) / 2, d = r / Math.tan(half);
        const s = [x + ax * d, y + ay * d], e = [x + bx * d, y + by * d];
        const k = r > 2 ? 4 : 1;
        for (let j = 0; j <= k; j++) {             // a quadratic is close enough at 9 px
            const t = j / k, u = 1 - t;
            out.push([(u * u * s[0] + 2 * u * t * x + t * t * e[0] - CX) / R,
                     -(u * u * s[1] + 2 * u * t * y + t * t * e[1] - CY) / R]);
        }
    }
    return out;
}

function distanceMap() {
    const polys = PIECES.map(outline), f = new Float32Array(N * N);
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        const x = ((i + 0.5) / N * 2 - 1) * SPAN, y = ((j + 0.5) / N * 2 - 1) * SPAN;
        let best = 9;
        for (const p of polys) {
            let d = 9, inside = false;
            for (let a = p.length - 1, b = 0; b < p.length; a = b++) {
                const x0 = p[a][0], y0 = p[a][1], ex = p[b][0] - x0, ey = p[b][1] - y0, wx = x - x0, wy = y - y0;
                const l = ex * ex + ey * ey, t = l ? Math.max(0, Math.min(1, (wx * ex + wy * ey) / l)) : 0;
                const dx = wx - ex * t, dy = wy - ey * t, dd = dx * dx + dy * dy;
                if (dd < d) d = dd;
                if ((y0 > y) !== (p[b][1] > y) && x < ex * (y - y0) / ey + x0) inside = !inside;
            }
            d = Math.sqrt(d) * (inside ? -1 : 1);
            if (d < best) best = d;
        }
        f[j * N + i] = best;
    }
    return f;
}

const VERT = `#version 300 es
in vec2 p; void main(){ gl_Position = vec4(p, 0., 1.); }`;

const FRAG = `#version 300 es
precision highp float;
uniform sampler2D uMap;
uniform vec2 uRes, uAt, uJit;
uniform float uUnit, uDist, uMid, uPow, uCone, uAmb, uRimK, uSeed, uSoft, uWall;
uniform mat3 uCam;
uniform vec3 uLamp, uAim, uKey, uRim, uRimDir, uZ;
out vec4 frag;

const vec3 HH = vec3(.026, .034, .058);            // half thickness: disc, tile, mark
const float TILE = .7547, TR = .515;               // the tile: half side and corner

float markD(vec2 p){ vec2 c = clamp(p, -${(SPAN - 0.01).toFixed(3)}, ${(SPAN - 0.01).toFixed(3)});
    return texture(uMap, c / ${(2 * SPAN).toFixed(3)} + .5).r + length(p - c); }
float tileD(vec2 p){ vec2 q = abs(p) - TILE + TR; return length(max(q, 0.)) + min(max(q.x, q.y), 0.) - TR; }
float slab(float d, float z, float h, float r){ vec2 w = vec2(d + r, abs(z) - h + r); return min(max(w.x, w.y), 0.) + length(max(w, 0.)) - r; }

float ids;
float map(vec3 p){
    float a = slab(length(p.xy) - 1., p.z - uZ.x - HH.x, HH.x, .012);
    float b = slab(tileD(p.xy),       p.z - uZ.y - HH.y, HH.y, .016);
    float c = slab(markD(p.xy),       p.z - uZ.z - HH.z, HH.z, .010);
    ids = c < min(a, b) ? 3. : b < a ? 2. : 1.;
    return min(a, min(b, c));
}
vec3 normalAt(vec3 p){ vec2 e = vec2(.0016, -.0016);
    return normalize(e.xyy*map(p+e.xyy) + e.yyx*map(p+e.yyx) + e.yxy*map(p+e.yxy) + e.xxx*map(p+e.xxx)); }
float hash(vec2 p){ vec3 q = fract(vec3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }

/* the shadow of the logo on whatever is at p, softer the further it falls */
float shadow(vec3 p, vec3 l, float far, float top, float n){
    float s = 1., t = .012 + .02 * n;
    for (int i = 0; i < 26; i++) {
        vec3 q = p + l * t; if (q.z > top || t > far) break;
        float h = map(q);
        s = min(s, .5 + .5 * h / (uSoft * t));
        if (s < .0) break;
        t += clamp(h * .9, .016, .24);
    }
    s = clamp(s, 0., 1.); return s * s * (3. - 2. * s);
}
/* the wall: the big capsules of the system's own wallpapers, a hair raised */
float capsule(vec2 p, vec2 c, vec2 b, float r){ vec2 q = abs(p - c) - b + r; return length(max(q, 0.)) + min(max(q.x, q.y), 0.) - r; }

void main(){
    vec2 px = gl_FragCoord.xy + uJit;
    vec2 uv = (px - .5 * uRes - uAt * uRes) / uUnit;
    vec3 ro = uCam * vec3(0., 0., uDist) + vec3(0., 0., uMid), rd = normalize(uCam * vec3(uv, -uDist));
    float top = uZ.z + 2. * HH.z + .01, n = hash(px + uSeed);
    float tw = -ro.z / rd.z, t = max((top - ro.z) / rd.z, 0.), id = 0.;
    if (rd.z > -.02) tw = 60.;
    vec3 p; bool hit = false;
    /* only rays that pass near the logo are marched */
    vec3 a = ro + rd * t, b = ro + rd * min(tw, 60.); vec2 ab = b.xy - a.xy;
    float near = length(a.xy + ab * clamp(-dot(a.xy, ab) / max(dot(ab, ab), 1e-5), 0., 1.));
    if (near < 1.1) for (int i = 0; i < 72; i++) {
        p = ro + rd * t; float d = map(p);
        if (d < .0005 * t || (i == 71 && d < .012)) { hit = true; id = ids; break; }
        t += d; if (t > tw) break;
    }
    vec3 nor = vec3(0., 0., 1.), alb = vec3(uWall); float gloss = 18., spec = .018;
    if (hit) {
        nor = normalAt(p);
        if (id > 2.5) { alb = vec3(.90, .905, .92); gloss = 30.; spec = .20; }
        else if (id > 1.5) { float e = tileD(p.xy); alb = mix(vec3(.0150, .0152, .0158), vec3(.046), smoothstep(-.011, -.007, e)); gloss = 26.; spec = .085; }
        else { alb = vec3(.0025); gloss = 70.; spec = .22; }
    } else {
        p = ro + rd * tw;
        float s1 = capsule(p.xy, vec2(-3.3, 1.55), vec2(2.35, .95), .95);
        float s2 = capsule(p.xy, vec2(3.1, -1.75), vec2(2.1, 1.05), 1.05);
        float s = min(s1, s2), w = max(tw / (uDist * uUnit), .0008);
        alb *= mix(1.7, 1., smoothstep(-w, w, s)); alb += .012 * (1. - smoothstep(0., w * 1.6, abs(s)));
    }
    vec3 v = -rd, L = uLamp - p; float far = length(L); L /= far;
    float cone = dot(-L, normalize(uAim - uLamp));
    float spot = smoothstep(uCone, mix(uCone, 1., .72), cone);
    float fall = 1. / (.42 + .30 * far * far);
    float nl = max(dot(nor, L), 0.), sh = 1.;
    /* a grazing ray cannot reach the logo from far outside it */
    if (spot * nl > .001) sh = shadow(p + nor * .004, L, far, top, n);
    float key = uPow * spot * fall * sh;
    vec3 h = normalize(L + v);
    float fres = .04 + .96 * pow(1. - max(dot(nor, v), 0.), 5.);
    vec3 c = alb * uKey * key * nl * 3.9;
    c += uKey * key * spec * pow(max(dot(nor, h), 0.), gloss) * (gloss + 8.) * .06 * step(.0001, nl);
    /* the second light has no shadow: the person's accent along the far edges */
    float rl = max(dot(nor, uRimDir), 0.), rs = pow(max(dot(nor, normalize(uRimDir + v)), 0.), 22.);
    float side = 1. - abs(nor.z);
    c += uRim * uRimK * (hit ? (side * rl * (alb * .16 + .05 + .4 * spec) + rs * spec * .9 * side + fres * .012) : alb * (.03 + .20 * exp(-dot(p.xy + uRimDir.xy * -1.6, p.xy + uRimDir.xy * -1.6) * .16)) * 1.2);
    c += alb * uAmb * (.5 + .5 * nor.z);
    /* the light falling through the air, barely */
    c += uKey * uPow * .0011 * smoothstep(uCone - .12, 1., cone);
    c = c / (1. + max(max(c.r, c.g), c.b) * .16);
    c = pow(max(c, 0.), vec3(1. / 2.2));
    c += (n - .5) * (1.6 / 255.);
    frag = vec4(c, 1.);
}`;

/* ── The renderer ──────────────────────────────────────────────────────── */
function Lamp(canvas) {
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, stencil: false,
        preserveDrawingBuffer: true, powerPreference: "high-performance" });
    if (!gl) return null;
    const make = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
    const prog = gl.createProgram();
    gl.attachShader(prog, make(gl.VERTEX_SHADER, VERT)); gl.attachShader(prog, make(gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        gl.getAttachedShaders(prog).forEach(s => { const m = gl.getShaderInfoLog(s); if (m) console.warn("lamp:", m); });
        return null;
    }
    gl.useProgram(prog);
    const U = {}; for (let i = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS) - 1; i >= 0; i--) {
        const n = gl.getActiveUniform(prog, i).name; U[n] = gl.getUniformLocation(prog, n); }
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const at = gl.getAttribLocation(prog, "p"); gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, 2, gl.FLOAT, false, 0, 0);

    const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, N, N, 0, gl.RED, gl.FLOAT, distanceMap());
    for (const [k, v] of [["MIN_FILTER", "LINEAR"], ["MAG_FILTER", "LINEAR"], ["WRAP_S", "CLAMP_TO_EDGE"], ["WRAP_T", "CLAMP_TO_EDGE"]])
        gl.texParameteri(gl.TEXTURE_2D, gl["TEXTURE_" + k], gl[v]);
    gl.uniform1i(U.uMap, 0);

    let scale = 1, w = 1, h = 1, still = 0;
    const me = {
        still: 14,                                 // frames that sharpen a picture at rest
        get scale() { return scale; }, get size() { return [canvas.width, canvas.height]; },
        resize(cw, ch, s) {
            scale = s; w = Math.max(2, Math.round(cw * s)); h = Math.max(2, Math.round(ch * s));
            if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; gl.viewport(0, 0, w, h); }
            still = 0;
        },
        /* s: the scene (see page.js). moving: the picture is changing. Returns true while it wants another frame. */
        draw(s, moving) {
            still = moving ? 0 : still + 1;
            if (still > me.still) return false;
            const cy = Math.cos(s.yaw), sy = Math.sin(s.yaw), cp = Math.cos(s.pitch), sp = Math.sin(s.pitch);
            gl.uniformMatrix3fv(U.uCam, false, [cy, 0, -sy, sy * sp, cp, cy * sp, sy * cp, -sp, cy * cp]);
            gl.uniform2f(U.uRes, w, h); gl.uniform2f(U.uAt, s.x, s.y);
            gl.uniform1f(U.uUnit, s.unit * scale); gl.uniform1f(U.uDist, s.dist); gl.uniform1f(U.uMid, s.mid);
            gl.uniform3f(U.uZ, s.z[0], s.z[1], s.z[2]);
            gl.uniform3f(U.uLamp, s.lamp[0], s.lamp[1], s.lamp[2]); gl.uniform3f(U.uAim, s.aim[0], s.aim[1], s.aim[2]);
            gl.uniform1f(U.uPow, s.pow); gl.uniform1f(U.uCone, Math.cos(s.cone)); gl.uniform1f(U.uAmb, s.amb);
            gl.uniform1f(U.uSoft, s.soft); gl.uniform1f(U.uWall, s.wall);
            gl.uniform3f(U.uKey, s.key[0], s.key[1], s.key[2]); gl.uniform3f(U.uRim, s.rim[0], s.rim[1], s.rim[2]); gl.uniform1f(U.uRimK, s.rimK);
            const l = Math.hypot(s.rimDir[0], s.rimDir[1], s.rimDir[2]); gl.uniform3f(U.uRimDir, s.rimDir[0] / l, s.rimDir[1] / l, s.rimDir[2] / l);
            /* moving: a plain frame. At rest: the same picture again, each time half a pixel elsewhere, averaged */
            const k = still, jx = k ? ((k * 0.7548776662) % 1) - 0.5 : 0, jy = k ? ((k * 0.5698402910) % 1) - 0.5 : 0;
            gl.uniform2f(U.uJit, jx, jy); gl.uniform1f(U.uSeed, k * 7.13);
            if (k > 1) { gl.enable(gl.BLEND); gl.blendColor(0, 0, 0, 1 / k); gl.blendFunc(gl.CONSTANT_ALPHA, gl.ONE_MINUS_CONSTANT_ALPHA); }
            else gl.disable(gl.BLEND);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
            return still < me.still;
        },
        finish() { gl.finish(); },
        lost: false,
    };
    canvas.addEventListener("webglcontextlost", e => { e.preventDefault(); me.lost = true; if (me.onlost) me.onlost(); });
    return me;
}
window.IFLamp = Lamp;
})();
