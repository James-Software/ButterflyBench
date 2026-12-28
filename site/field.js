// A pixel-art flower field under a white sun. The land is a height map seen in
// perspective, so light, wind and waves all follow its swells. Everything is drawn
// into a small canvas, one art pixel at a time, and scaled up without smoothing.
import { SPRITES } from './sprites.js';

const NEAR = 1.45;      // distance of the ground at the bottom edge
const FAR = 60;         // distance where the ground meets the haze
const EYE = 1.5;        // camera height
const HORIZON = 0.565;  // share of the height above the horizon, more if the text needs it
const CLEAR = 34;       // CSS pixels kept free below the text
const ORIGIN = 3.3;     // distance of the point where the turn wave starts
const REACH = 64;       // radius of the turn wave once it has crossed the field
const OUT = 2.6;        // seconds for the turn wave to cross
const BACK = 2;         // seconds for it to return
const TOUCHES = 4;      // touch waves alive at once
const TOUCH_LIFE = 3.4; // seconds
const PETALS = 140;     // loose petals alive at once
const BREEZE = 0.009;   // drift of the clouds, in shares of the height per second
const HEAVE = 0.006;    // how far each cloud lobe swells around its place, in shares of the height

const rgb = (hex) => ((255 << 24) | (parseInt(hex.slice(4), 16) << 16) | (parseInt(hex.slice(2, 4), 16) << 8) | parseInt(hex.slice(0, 2), 16)) >>> 0;
// One ramp for everything, white to deep gold. Light and shade are steps along it.
const RAMP = new Uint32Array(['ffffff', 'fffbe6', 'fff5c9', 'ffeda3', 'ffe27a', 'ffd23a', 'fcc522', 'f2b109', 'dd9a00', 'c28400'].map(rgb));
const TOP = RAMP.length - 1;
const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map((n) => (n + 0.5) / 16);
// Flat steps with a narrow dithered seam between them.
const seam = (x, y, hard = 2.2) => (BAYER[(y & 3) * 4 + (x & 3)] - 0.5) / hard + 0.5;

// Sprite keys and the ramp step each takes on the way from white flower to yellow.
const KEYS = {
  a: [0, 2, 4, 5], b: [2, 4, 5, 6], c: [4, 5, 6, 7],
  h: [5, 6, 7, 8], i: [7, 8, 8, 9], j: [8, 9, 9, 9], k: [6, 6, 7, 7],
  l: [4, 4, 4, 4], m: [5, 5, 5, 4], s: [7, 6, 6, 5], t: [8, 8, 7, 6],
  n: [6, 6, 5, 4], // grass that stands on pale ground
  o: [6, 6, 7, 7], // the shadow under a head
};
const NAMES = Object.keys(KEYS);
const [LIT, MID, STEM, SHADE, DIM] = [...'lmstn'].map((k) => NAMES.indexOf(k));
const HAZES = 4, STAGES = 4;
const PALETTES = [];
for (let light = -1; light < 3; light++) for (let haze = 0; haze < HAZES; haze++) for (let stage = 0; stage < STAGES; stage++) {
  PALETTES.push(new Uint32Array(NAMES.map((k) => {
    const at = KEYS[k][stage];
    const far = at > 2.5 ? at + (2.5 - at) * haze * 0.2 : at;
    return RAMP[Math.max(0, Math.min(TOP, Math.round(far) - light))];
  })));
}
const palette = (light, haze, stage) => PALETTES[((light + 1) * HAZES + haze) * STAGES + stage];

const TURN = 1024; // steps in a full turn of the sine table
const SIN = Float32Array.from({ length: TURN }, (_, i) => Math.sin((i / TURN) * 2 * Math.PI));
const sin = (steps) => SIN[steps & (TURN - 1)];
const STEPS = TURN / (2 * Math.PI);

// Height across a wave, from 8 widths behind the crest to 3 ahead of it.
const WAVE = Float32Array.from({ length: 353 }, (_, i) => {
  const q = i / 32 - 8, bump = (at, wide) => Math.exp(-(((q - at) / wide) ** 2));
  return 1.25 * bump(0, 0.7) - 0.6 * bump(-1.7, 1) + 0.7 * bump(-3.4, 0.6) - 0.35 * bump(-4.9, 1) + 0.3 * bump(-6.3, 0.5);
});
const wave = (q) => (q > -8 && q < 3 ? WAVE[((q + 8) * 32) | 0] : 0);

const clamp = (v, lo = 0, hi = 1) => (v < lo ? lo : v > hi ? hi : v);
const smooth = (v) => { v = clamp(v); return v * v * (3 - 2 * v); };
const hash = (a, b, c = 0) => {
  let t = Math.imul(a + 0x3c6e, 0x27d4eb2d) ^ Math.imul(b + 0x51ed, 0x165667b1) ^ Math.imul(c + 0x9e37, 0x5bd1e995);
  t = Math.imul(t ^ (t >>> 15), 0x2c1b3c6d);
  t = Math.imul(t ^ (t >>> 12), 0x297a2d39);
  return ((t ^ (t >>> 15)) >>> 0) / 4294967296;
};

// Sprites as x, y, key triples measured from the point where the stem joins.
function compile(rows, flip) {
  const w = rows[0].length, h = rows.length, out = [];
  const full = (x, y) => (rows[y]?.[x] ?? '.') !== '.';
  const petal = (x, y) => 'abc'.includes(rows[y]?.[x] ?? '.');
  for (let y = 0; y <= h; y++) for (let x = -1; x <= w; x++) {
    // Larger heads carry a shadow along the sides and below, which parts them from the flowers behind.
    const ch = full(x, y) ? rows[y][x] : w > 8 && (petal(x, y - 1) || (y > h * 0.3 && (petal(x - 1, y) || petal(x + 1, y)))) ? 'o' : '';
    if (ch) out.push((flip ? w - 1 - x : x) - (w >> 1), y - h + 1, NAMES.indexOf(ch));
  }
  return { w, h, dots: new Int16Array(out) };
}
const ART = {};
for (const [k, text] of Object.entries(SPRITES)) {
  const rows = text.trim().split('\n');
  ART[k] = [compile(rows, false), compile(rows, true)];
  if (k[0] !== 'W') continue;
  const dim = rows.map((row) => row.replace(/[lm]/g, 'n'));
  ART[`${k}n`] = [compile(dim, false), compile(dim, true)];
}

// Every species by apparent size, largest first: [smallest width it suits, sprites].
const TINY = [[2.6, ['G1', 'G4', 'G5']], [1.6, ['G2']], [0, ['G3']]];
const SPECIES = {
  daisy: [[34, ['H1', 'H2']], [23, ['A1', 'A2', 'A3', 'A5', 'A1', 'A4']], [14, ['B1', 'B2', 'B3', 'B1', 'B4']], [8.6, ['C1', 'C2', 'C1', 'C4']], [4.4, ['F1', 'F2', 'F1', 'F3']], ...TINY],
  cup: [[19, ['P1']], [12, ['P2']], [6.5, ['K1']], [4, ['K2']], ...TINY],
  lace: [[14, ['U1']], [9, ['U2']], [5, ['U3']], ...TINY],
  spire: [[13, ['T1']], [7, ['T2']], [4, ['T3']], [2.2, ['G2']], [0, ['G3']]],
  clock: [[13, ['O1']], [7, ['O2']], [4, ['O3']], ...TINY],
  bud: [[12, ['Q1']], [7.5, ['Q2']], [5.5, ['K1']], [4, ['K2']], [2.2, ['G2']], [0, ['G3']]],
};

// Cumulus lobes: distance from the sun's rim, height of the center, radius. In shares of the height.
// The middle bank starts behind the sun, and its distances are from the sun's center.
const CLOUDS = {
  left: [[0.36, 0.2, 0.13], [0.24, 0.12, 0.1], [0.47, 0.3, 0.12], [0.13, 0.05, 0.07], [0.62, 0.22, 0.14], [0.5, 0.1, 0.16], [0.7, 0.07, 0.16], [0.05, 0.01, 0.045], [0.33, 0.04, 0.1], [0.83, 0.05, 0.09], [0.92, 0.015, 0.055]],
  middle: [[0.03, 0.12, 0.1], [-0.1, 0.07, 0.09], [0.14, 0.06, 0.085], [0.02, 0.03, 0.11], [-0.2, 0.02, 0.06], [0.22, 0.015, 0.05]],
  right: [[0.3, 0.1, 0.1], [0.44, 0.17, 0.12], [0.17, 0.05, 0.075], [0.6, 0.23, 0.13], [0.7, 0.12, 0.16], [0.52, 0.06, 0.14], [0.08, 0.015, 0.05], [0.4, 0.03, 0.09], [0.83, 0.06, 0.1], [0.93, 0.02, 0.06]],
};

// Leaves along a stem: side, share of the stem's height, sprite.
const SMALL_LEAVES = [[1, 0.22, 'L2'], [-1, 0.46, 'L2']];
const LEAVES = [[1, 0.2, 'L1'], [-1, 0.42, 'L3']];
const TALL_LEAVES = [[1, 0.3, 'L4'], [-1, 0.4, 'L5'], [1, 0.62, 'L3']];
// A loose petal as it turns over, then its last speck: x, y, key.
const FLUTTER = [[[0, 0, 0], [1, 0, 0], [2, 1, 1]], [[0, 0, 0], [0, 1, 1]], [[0, 1, 1], [1, 0, 0], [2, 0, 0]], [[0, 0, 0]]];

export function createField(canvas) {
  const ctx = canvas.getContext('2d', { alpha: false });
  if (!ctx) return null; // the CSS background behind the canvas stands in

  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  let W = 0, H = 0, sky = 0, scale = 3, focal = 1, squeeze = 1;
  let image, px, backdrop, worldZ, toneAt;
  let open, rim, sunX, sunR; // the sky without clouds, and every pixel's distance from the sun's rim
  let lobes = [], lap = 0, blown = 0, skyEnd = 0; // cloud lobes, the length of their loop, seconds of drift
  let covered, depth, shadeX, shadeY, grain; // what the clouds show at every pixel
  let halo, haloAt, haloFar; // tone, place and distance from the sun's rim of every open sky pixel
  // One entry per visible ground pixel.
  let at, level, cut, windX, windZ, landX, landZ, away;
  let plants = [], tufts = [], waves = [], petals = [];
  let front = 0, speed = 0, goal = 0, frame = 0, last = 0, visible = true;

  // Height of the land: a shallow valley with low swells, rising into hills at the sides.
  function land(x, z) {
    const s = x * squeeze;
    const side = Math.abs(s) / (3.2 + z * 0.62);
    return 0.2 * Math.sin(s * 0.55 + z * 0.42 + 0.7) + 0.16 * Math.sin(z * 0.95 - s * 0.24)
      + smooth(z / 16) * (2.6 * smooth(side - 0.32) * (1 + 0.3 * Math.sin(s * 0.21 + 1.2)) + 0.35 * Math.sin(z * 0.33 + s * 0.12 + 2));
  }
  // An open way winds through the flowers toward the sun.
  const way = (x, z) => Math.exp(-(((x - 0.42 * z * Math.sin(z * 0.2 + 1.1) * Math.exp(-z * 0.03)) / (0.26 + z * 0.085)) ** 2));
  // Where flowers gather, from about -5 (bare) to 3 (full).
  const drift = (x, z) => Math.sin(x * 0.62 + 1.3 + Math.sin(z * 0.41) * 1.2) + Math.sin(z * 0.83 + x * 0.27 + 0.4) + 0.5 * Math.sin(x * 1.7 - z * 0.9) + 0.5 - 3.2 * way(x, z);
  const rowOf = (x, z) => sky + (focal * (EYE - land(x, z))) / z;

  function resize() {
    const box = canvas.parentElement.getBoundingClientRect();
    if (!box.width || !box.height) return;
    scale = Math.max(3, Math.round(box.width / 480));
    const w = Math.ceil(box.width / scale), h = Math.ceil(box.height / scale);
    // The land starts below the last thing in the sky: the button, or the line under a page's title.
    const lowest = (canvas.parentElement.querySelector('button') ?? canvas.parentElement.querySelector('.lede'))?.getBoundingClientRect();
    const line = Math.round(Math.max(h * HORIZON, Math.min(h * 0.74, lowest ? (lowest.bottom - box.top + CLEAR) / scale : 0)));
    if (w === W && h === H && line === sky) return;
    W = canvas.width = w;
    H = canvas.height = h;
    sky = line;
    canvas.style.width = `${W * scale}px`;
    canvas.style.height = `${H * scale}px`;
    canvas.parentElement.style.setProperty('--px', `${scale}px`);
    focal = ((H - sky) * NEAR) / EYE;
    squeeze = Math.max(1, Math.pow(1.85 / (W / 2 / focal), 0.6));
    image = ctx.createImageData(W, H);
    px = new Uint32Array(image.data.buffer);
    backdrop = new Uint32Array(W * H);
    open = new Uint32Array(W * H);
    waves = []; // their distances belong to the old ground
    petals = [];
    paintSky();
    shapeLand();
    shapeClouds();
    plant();
    wake(true);
  }

  function paintSky() {
    const cx = W / 2, r = Math.min(H * 0.375, W * 0.62), cy = r - H * 0.012;
    const tones = new Float32Array(W * H);
    sunX = cx;
    sunR = r;
    rim = new Float32Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const d = Math.hypot(x + 0.5 - cx, y + 0.5 - cy) - r;
      const glow = d < 3 ? 2 : 2.6 + 2.4 * smooth(d / (H * 0.75));
      const v = d > 0 ? 2 + (glow - 2) * smooth((sky - y) / (H * 0.2)) : 0, i = v | 0;
      tones[y * W + x] = v;
      rim[y * W + x] = d;
      open[y * W + x] = RAMP[v - i > seam(x, y) ? i + 1 : i];
    }
    haloAt = Int32Array.from(tones.keys()).filter((i) => rim[i] > 0 && i < sky * W);
    halo = Float32Array.from(haloAt, (i) => tones[i]);
    haloFar = Float32Array.from(haloAt, (i) => rim[i] / H);
  }

  function shapeClouds() {
    covered = new Uint8Array(W * H);
    grain = new Uint8Array(W * H);
    [depth, shadeX, shadeY] = Array.from({ length: 3 }, () => new Float32Array(W * H));
    skyEnd = 0;
    for (let i = 0; i < W * H; i++) if (rim[i] > 0 && !worldZ[i]) skyEnd = ((i / W) | 0) + 1;
    lap = Math.ceil(Math.max(2 * sunR + 1.96 * H, W + 0.5 * H)); // a lobe is out of view when it starts over
    lobes = [[-1, CLOUDS.left], [0, CLOUDS.middle], [1, CLOUDS.right]].flatMap(([side, bank]) => bank.map(([a, b, c], n) =>
      lobe(sunX + (side ? side * (sunR + a * H) : a * H), sky - b * H, c * H, n, side)));
    paintClouds();
  }

  // Each lobe carries smaller ones around its upper edge. Kept as the pixels it covers,
  // relative to its center: place, depth, and the way the surface faces.
  function lobe(x, y, r, n, side) {
    const reach = Math.ceil(r * 1.45) + 1, wide = reach * 2 + 1, top = new Float32Array(wide * wide).fill(-1);
    const faceX = new Float32Array(wide * wide), faceY = new Float32Array(wide * wide);
    const puff = (px, py, pr, z, sx, sy, keep) => {
      for (let j = 0; j < wide; j++) for (let i = 0; i < wide; i++) {
        const nx = (i - reach - px) / pr, ny = (j - reach - py) / pr, q = nx * nx + ny * ny;
        if (q > 1) continue;
        const up = z + Math.sqrt(1 - q) * pr * 0.6, k = j * wide + i;
        if (up < top[k]) continue;
        top[k] = up;
        faceX[k] = (nx * (1 - keep) + sx * keep) * 0.62;
        faceY[k] = (ny * (1 - keep) + sy * keep) * 0.8;
      }
    };
    const base = 40 + n * 6, count = Math.max(5, Math.round(r / 2.6));
    puff(0, 0, r, base, 0, 0, 0);
    for (let k = 0; k < count; k++) {
      const a = -Math.PI * (0.02 + 0.96 * ((k + 0.5 * hash(k, n, side)) / count)), far = 0.72 + 0.2 * hash(k, n, 5);
      const ux = Math.cos(a) * far, uy = Math.sin(a) * far;
      puff(ux * r, uy * r, r * (0.26 + 0.2 * hash(k, n, 6)), base + 1, ux, uy, 0.55);
    }
    const dots = Int32Array.from(top.keys()).filter((k) => top[k] >= 0), pick = (from) => Float32Array.from(dots, (k) => from[k]);
    return {
      x, y, reach, phase: hash(n, side, 50) * TURN, pace: (0.22 + 0.14 * hash(n, side, 51)) * STEPS, atX: NaN, atY: NaN,
      dx: Int16Array.from(dots, (k) => (k % wide) - reach), dy: Int16Array.from(dots, (k) => ((k / wide) | 0) - reach),
      top: pick(top), faceX: pick(faceX), faceY: pick(faceY),
    };
  }

  // Moves every lobe to its place on the breeze and repaints the sky if any of them crossed a pixel.
  // The clouds pass behind the sun, which lights the side that faces it.
  function paintClouds() {
    let moved = false;
    for (const l of lobes) {
      const swell = l.phase + blown * l.pace, far = l.x + blown * BREEZE * H + (sin(swell) - sin(l.phase)) * HEAVE * H;
      const x = Math.round((((far + l.reach) % lap) + lap) % lap) - l.reach;
      const y = Math.round(l.y + (sin(swell + TURN / 4) - sin(l.phase + TURN / 4)) * HEAVE * H);
      if (x !== l.atX || y !== l.atY) moved = true;
      l.atX = x;
      l.atY = y;
    }
    if (!moved) return;
    const end = skyEnd * W;
    backdrop.set(open);
    covered.fill(0);
    depth.fill(-1);
    for (const l of lobes) {
      if (l.atX - l.reach >= W || l.atX + l.reach < 0) continue;
      for (let k = 0; k < l.dx.length; k++) {
        const x = l.atX + l.dx[k], y = l.atY + l.dy[k], i = y * W + x;
        if (x < 0 || x >= W || i < 0 || i >= end || rim[i] <= 0 || l.top[k] < depth[i]) continue;
        depth[i] = l.top[k];
        shadeX[i] = l.faceX[k];
        shadeY[i] = l.faceY[k];
        grain[i] = (l.dy[k] & 3) * 4 + (l.dx[k] & 3); // the dither travels with the cloud
        covered[i] = 1;
      }
    }
    for (let y = 0; y < skyEnd; y++) {
      const mist = smooth((sky + 2 - y) / (H * 0.16));
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (!covered[i]) continue;
        const shade = -clamp((x + 0.5 - sunX) / (sunR * 0.8), -1, 1) * shadeX[i] - shadeY[i];
        const lit = 1.4 + (clamp(1.7 - shade * 2.6, 0, 3.4) - 1.4) * mist;
        const v = Math.max(lit, 2.3 * smooth(1.15 - rim[i] / (H * 0.035))), step = v | 0; // the glow keeps the sun's edge clear
        backdrop[i] = RAMP[v - step > (BAYER[grain[i]] - 0.5) / 2.2 + 0.5 ? step + 1 : step];
      }
    }
  }

  // Walks each column away from the camera and records which point of the land every pixel shows.
  function shapeLand() {
    const found = [];
    const worldX = new Float32Array(W * H);
    worldZ = new Float32Array(W * H);
    toneAt = new Float32Array(W * H);
    for (let x = 0; x < W; x++) {
      const u = (x + 0.5 - W / 2) / focal;
      let low = H;
      for (let z = NEAR * 0.6; z < FAR && low > 0; z *= 1.01) {
        const y = Math.max(0, Math.ceil(rowOf(u * z, z)));
        for (let r = low - 1; r >= y; r--) {
          worldX[r * W + x] = u * z;
          worldZ[r * W + x] = z;
          found.push(r * W + x);
        }
        low = Math.min(low, y);
      }
    }
    at = Int32Array.from(found).sort();
    const n = at.length, marks = grass();
    [level, cut, landX, landZ, away] = Array.from({ length: 5 }, () => new Float32Array(n));
    windX = new Int16Array(n);
    windZ = new Int16Array(n);
    at.forEach((i, k) => {
      const x = worldX[i], z = worldZ[i], sx = i % W, sy = (i / W) | 0, u = (sx + 0.5 - W / 2) / (W / 2);
      const slope = clamp((land(x, z + 0.15) - land(x, z - 0.15)) * 10, -1.6, 1.1);
      level[k] = 2.3 + 5.2 / (1 + z / 5.5) + slope * smooth(1.3 - z / 60)
        - 0.9 * Math.exp(-u * u * 9) * smooth(z / 9) + 0.2 * Math.sin(x * 1.1 + z * 0.7) - 0.55 * way(x, z) + marks[i];
      // The low sun catches the top of every rise that hides land behind it.
      for (let up = 1; up < 3; up++) if (sy >= up && worldZ[i - up * W] > z * (1.06 + 0.03 * up)) { level[k] -= 1.8 / up; break; }
      toneAt[i] = level[k] - marks[i];
      cut[k] = seam(sx, sy, z < 4 ? 8 : z < 9 ? 5 : 2.4);
      landX[k] = x;
      landZ[k] = z;
      away[k] = Math.hypot(x, z - ORIGIN);
      windX[k] = x * 0.5 * STEPS;
      windZ[k] = z * 0.35 * STEPS;
    });
  }

  // Small blades pressed into the ground as light and shade.
  function grass() {
    const marks = new Float32Array(W * H), cell = 0.3, half = W / 2 / focal;
    const mark = (x, y, v) => { if (x >= 0 && x < W && y >= 0 && y < H) marks[y * W + x] = v; };
    for (let iz = Math.floor(16 / cell); iz * cell > 5.5; iz--) for (let ix = -Math.ceil((half * iz * cell) / cell) - 2; ix <= (half * iz * cell) / cell + 2; ix++) {
      const x = (ix + hash(ix, iz, 20)) * cell, z = (iz + hash(ix, iz, 21)) * cell;
      if (hash(ix, iz, 22) > 0.32 + 0.16 * drift(x, z)) continue;
      const sx = Math.round(W / 2 + (x * focal) / z), sy = Math.round(rowOf(x, z)), size = (0.13 * focal) / z;
      if (size < 1.6) continue;
      const blades = size > 6 ? 5 : size > 3 ? 3 : 2, tall = Math.max(2, Math.round(size));
      for (let b = 0; b < blades; b++) {
        const side = b - (blades - 1) / 2, h = Math.round(tall * (1 - 0.25 * Math.abs(side) + 0.3 * hash(ix, iz, 30 + b)));
        for (let j = 0; j < h; j++) {
          const k = j / h;
          mark(sx + Math.round(side * (size > 6 ? 2 : 1) * (0.6 + k * k * 1.2)), sy - j, k > 0.55 ? -1.1 : k > 0.2 ? -0.35 : 0.8);
        }
      }
    }
    return marks;
  }

  function plant() {
    plants = [];
    tufts = [];
    const half = W / 2 / focal, heads = [];
    const add = (x, z, kind, seed, grow, tall = kind === 'spire' ? 0.12 : 0.17 + 0.2 * hash((seed * 1e6) | 0, 3)) => {
      const y = Math.round(rowOf(x, z)), sx = Math.round(W / 2 + (x * focal) / z);
      if (sx < -20 || sx > W + 20) return;
      if (y < H && worldZ[clamp(y, 0, H - 1) * W + clamp(sx, 0, W - 1)] < z * 0.94) return; // behind a rise
      const size = (0.25 * grow * focal) / z;
      const [, names] = SPECIES[kind].find(([min]) => size >= min);
      const art = ART[names[((seed * 97) | 0) % names.length]][(seed * 1013) & 1];
      const stem = size < 4 ? 1 : Math.round((size / 0.25) * tall);
      // Heads may overlap, but two never sit on the same spot.
      const curve = size < 6 ? 0 : (hash((seed * 1e6) | 0, 6) - 0.5) * stem * 0.3;
      const head = y - stem - size * 0.3, top = sx + curve;
      if (size > 7) {
        if (heads.some((o) => Math.abs(o.x - top) < (o.size + size) * 0.34 && Math.abs(o.y - head) < (o.size + size) * 0.34)) return;
        heads.push({ x: top, y: head, size });
      }
      plants.push({
        sx, y, x, z, art, size, seed, stem, curve,
        side: (seed * 509) & 1 ? 1 : -1,
        haze: z > 26 ? 3 : z > 14 ? 2 : z > 8 ? 1 : 0,
        mix: goal, away: Math.hypot(x, z - ORIGIN) * (0.94 + 0.12 * hash((seed * 1e6) | 0, 4)),
        windX: (x * 0.5 * STEPS) | 0, windZ: (z * 0.35 * STEPS) | 0,
      });
    };
    // Two tall flowers close to the camera frame the view.
    add(-0.74 * half * 1.02, 1.02, 'daisy', 0.1, 1.25, 0.5);
    add(0.8 * half * 1.06, 1.06, 'daisy', 0.905, 1.25, 0.56);
    for (const [from, to, cell] of [[1.1, 6, 0.4], [6, 14, 0.44], [14, 30, 0.7], [30, 52, 1.2]]) {
      for (let iz = Math.floor(from / cell); iz * cell < to; iz++) for (let ix = -Math.ceil((half * to) / cell) - 1; ix <= (half * to) / cell + 1; ix++) {
        const x = (ix + hash(ix, iz, 7)) * cell, z = (iz + hash(ix, iz, 8)) * cell;
        if (Math.abs(x) > half * z + 1) continue;
        const d = drift(x, z);
        if (hash(ix, iz, 9) > (d > 0.4 ? 0.85 : d > -0.4 ? 0.22 : 0.03)) continue;
        const s = Math.sin(x * 0.8 + z * 0.5 + 4) + hash(ix, iz, 10) * 1.4;
        const kind = s > 1.75 ? 'spire' : s > 1.3 ? 'lace' : s < -0.6 ? 'cup' : s < -0.42 ? 'clock' : hash(ix, iz, 11) < 0.15 ? 'bud' : 'daisy';
        add(x, z, kind, hash(ix, iz, (cell * 100) | 0), 0.82 + 0.4 * hash(ix, iz, 12));
      }
    }
    for (let iz = 3; iz * 0.3 < 6.5; iz++) for (let ix = -Math.ceil(half * 22); ix <= half * 22; ix++) {
      const x = (ix + hash(ix, iz, 40)) * 0.3, z = (iz + hash(ix, iz, 41)) * 0.3;
      if (Math.abs(x) > half * z + 0.5 || hash(ix, iz, 42) > (iz < 11 ? 0.32 : 0.16) + 0.16 * drift(x, z)) continue;
      tuft(x, z, hash(ix, iz, 43), 0.7 + 0.6 * hash(ix, iz, 44));
    }
    for (const p of [...plants]) if (p.art && p.size > 13 && p.seed < 0.7) tuft(p.x + (p.seed - 0.35) * 0.1, p.z + 0.01, p.seed, 0.9);
    plants.sort((a, b) => b.z - a.z);
  }

  // A tuft of grass, with a few long blades above it close to the camera.
  function tuft(x, z, seed, grow) {
    const y = Math.round(rowOf(x, z)), sx = Math.round(W / 2 + (x * focal) / z), size = (0.17 * grow * focal) / z;
    if (sx < -20 || sx > W + 20 || (y < H && worldZ[clamp(y, 0, H - 1) * W + clamp(sx, 0, W - 1)] < z * 0.94)) return;
    if (tufts.some((o) => Math.abs(o.x - sx) < (o.size + size) * 0.55 && Math.abs(o.y - y) < (o.size + size) * 0.3)) return;
    tufts.push({ x: sx, y, size });
    const dim = toneAt[clamp(y, 0, H - 1) * W + clamp(sx, 0, W - 1)] < 5.6;
    const names = size > 11 ? ['W1', 'W6', 'W5'] : size > 7 ? ['W2', 'W5', 'W2'] : size > 4.4 ? ['W3'] : ['W4'];
    const art = ART[names[((seed * 97) | 0) % names.length] + (dim ? 'n' : '')][(seed * 1013) & 1], blades = [];
    if (size > 8.5) for (let b = 0; b < 3; b++) {
      const wild = hash((seed * 1e6) | 0, b + 5), side = b - 1 + (wild - 0.5);
      blades.push({ dx: b - 1, lean: side * size * 0.75, h: Math.round(size * (1.1 + 0.9 * wild)) });
    }
    plants.push({ sx, y, x, z, art, blades, dim, size, seed, mix: goal, haze: z > 5 ? 1 : 0, away: Math.hypot(x, z - ORIGIN), windX: (x * 0.5 * STEPS) | 0, windZ: (z * 0.35 * STEPS) | 0 });
  }

  const dot = (x, y, c) => { if (x >= 0 && x < W && y >= 0 && y < H) px[y * W + x] = c; };
  const spread = (u) => (REACH * (Math.exp(u * 3.2) - 1)) / (Math.exp(3.2) - 1);

  function shed(p, stage, count) {
    if (!p || p.blades || p.size < 5) return;
    for (let i = 0; i < count && petals.length < PETALS; i++) petals.push({
      x: p.sx + p.curve + (Math.random() - 0.5) * p.size * 1.2, y: p.y - p.stem - p.size * (0.1 + 0.6 * Math.random()), vx: (Math.random() - 0.5) * 70, vy: -30 - Math.random() * 34,
      near: clamp(p.size / 18, 0.3, 1.3), age: 0, life: 1.4 + Math.random() * 1.8, spin: Math.random() * 6, stage: stage * 3,
    });
  }

  function draw(ms) {
    frame = 0;
    const still = calm.matches;
    const busy = speed !== 0 || front !== goal || waves.length > 0;
    if (ms - last < (busy ? 30 : 60)) return wake();
    const dt = Math.min(0.1, (ms - last) / 1000 || 0), t = ms / 1000;
    last = ms;

    // The front of the turn wave is a single position that heads for its goal,
    // so a press at any moment simply sends it the other way.
    if (still) { front = goal; speed = 0; waves = []; petals = []; }
    const want = front === goal ? 0 : goal > front ? 1 / OUT : -1 / BACK;
    speed = !want ? 0 : speed ? speed + (want - speed) * (1 - Math.exp(-dt * 9)) : want;
    front = clamp(front + speed * dt);
    if (front === goal) speed = 0;
    waves = waves.filter((w) => t - w.start < TOUCH_LIFE);

    const rings = waves.map((w) => {
      const age = Math.max(0, t - w.start), r = 0.9 * (Math.exp(age * 1.15) - 1);
      return { x: w.x, z: w.z, away: w.away, r, wide: 0.12 + r * 0.08, way: 1, power: 1.15 * Math.exp(-age * 0.7) * smooth((TOUCH_LIFE - age) / 1.2) };
    });
    const edge = spread(front), soft = 0.25 + edge * 0.12;
    if (speed) rings.push({ away, r: edge, wide: 0.15 + edge * 0.08, way: Math.sign(speed), power: Math.min(1, Math.abs(speed) * BACK) * (1 - 0.6 * front), turn: true });

    if (!still) { blown += dt; paintClouds(); }
    px.set(backdrop);
    const wx = still ? 0 : (t * 0.95 * STEPS) | 0, wz = still ? 0 : (t * 0.21 * STEPS) | 0;
    for (let k = 0; k < at.length; k++) {
      let v = level[k];
      const gust = sin(windX[k] - wx + ((sin(windZ[k] + wz) * 220) | 0));
      if (gust > 0.4) v -= (gust - 0.4) * 1.1;
      if (edge > 0) {
        const m = front === 1 ? 1 : (edge - away[k]) / soft;
        if (m > 0) v += (0.35 + v * 0.42 - v) * (m < 1 ? m : 1); // the wave leaves the land pale
      }
      for (const r of rings) {
        const q = ((r.away[k] - r.r) * r.way) / r.wide;
        if (q > -8 && q < 3) v -= WAVE[((q + 8) * 32) | 0] * r.power * 3.2;
      }
      v = v < 0 ? 0 : v > TOP - 1.2 ? TOP - 1.2 : v;
      const i = v | 0;
      px[at[k]] = RAMP[v - i > cut[k] ? i + 1 : i];
    }

    // Past the horizon the wave runs on through the light around the sun.
    if (speed && front > 0.66) {
      const r = ((front - 0.66) / 0.34) * 0.72 - 0.06, power = Math.min(1, Math.abs(speed) * BACK) * 1.5;
      for (let k = 0; k < haloAt.length; k++) {
        if (covered[haloAt[k]]) continue;
        const q = ((haloFar[k] - r) * Math.sign(speed)) / 0.045;
        if (q <= -8 || q >= 3) continue;
        const v = clamp(halo[k] - WAVE[((q + 8) * 32) | 0] * power, 0, TOP), i = v | 0, spot = haloAt[k];
        px[spot] = RAMP[v - i > seam(spot % W, (spot / W) | 0) ? i + 1 : i];
      }
    }
    let changing = false;
    for (const p of plants) {
      const to = (front === 1 || p.away < edge) && front > 0 ? 1 : 0;
      if (p.mix !== to) {
        if (p.mix === 1 - to && !still && p.size > 5 && Math.random() < 0.55) shed(p, 1 - to, 1 + (p.size > 14 ? 1 : 0));
        const step = dt * (still ? 2 + 3 * p.seed : 3.4);
        p.mix = to ? Math.min(1, p.mix + step) : Math.max(0, p.mix - step);
        changing = true;
      }
      let lift = 0, push = 0;
      for (const r of rings) {
        const d = r.turn ? p.away : Math.hypot(p.x - r.x, p.z - r.z);
        const h = wave(((d - r.r) * r.way) / r.wide) * r.power;
        lift += h;
        push += (h * r.way * (p.x - (r.turn ? 0 : r.x))) / Math.max(d, 0.4);
      }
      const gust = still ? 0 : sin(p.windX - wx + ((sin(p.windZ + wz) * 220) | 0));
      const pal = palette(lift > 0.5 ? 1 : lift < -0.5 ? -1 : 0, p.haze, Math.round(p.mix * 3));
      if (p.blades) {
        const sway = gust * 0.16 + push * 0.3, rise = Math.round(lift * 2), d = p.art.dots, tall = p.art.h;
        for (const b of p.blades) for (let i = 0; i < b.h + rise; i++) {
          const k = i / b.h;
          dot(p.sx + b.dx + Math.round((b.lean + sway * b.h) * k * k), p.y - i, pal[p.dim ? DIM : k > 0.7 ? LIT : k > 0.35 ? MID : STEM]);
        }
        for (let i = 0; i < d.length; i += 3) {
          const k = -d[i + 1] / tall;
          dot(p.sx + d[i] + Math.round(sway * tall * k * k * 1.3), p.y + d[i + 1] - (k > 0.5 ? Math.max(0, rise) : 0), pal[d[i + 2]]);
        }
        continue;
      }
      const reach = p.size > 14 ? 2.2 : p.size > 6 ? 1.3 : 0;
      const bend = Math.round((gust * 0.8 + 0.25 * (still ? 0 : sin((t * 260 + p.seed * 4096) | 0))) * reach + push * p.size * 0.3);
      const stem = Math.max(1, p.stem + Math.round(lift * Math.min(p.size * 0.35, 6))), arc = bend + p.curve;
      if (p.size >= 4) for (let i = 0; i < stem; i++) {
        const k = i / stem, x = p.sx + Math.round(arc * k * k);
        dot(x, p.y - i, pal[p.size > 11 ? SHADE : STEM]);
        if (p.size > 20) dot(x - 1, p.y - i, pal[k > 0.9 ? SHADE : STEM]);
      }
      if (p.size > 11) for (const [turn, up, name] of p.size > 30 ? TALL_LEAVES : p.size > 20 ? LEAVES : SMALL_LEAVES) {
        const side = turn * p.side, leaf = ART[name][side > 0 ? 0 : 1], d = leaf.dots, rise = Math.round(up * stem);
        const x = p.sx + Math.round(arc * up * up) + (side > 0 ? (leaf.w >> 1) + 1 : -((leaf.w - 1) >> 1) - 1);
        if (rise > 2) for (let i = 0; i < d.length; i += 3) dot(x + d[i], p.y - rise + d[i + 1], pal[d[i + 2]]);
      }
      const dots = p.art.dots, x = p.sx + Math.round(arc), y = p.y - stem;
      if (x > 24 && x < W - 24 && y > 34 && y < H - 1) for (let i = 0; i < dots.length; i += 3) px[(y + dots[i + 1]) * W + x + dots[i]] = pal[dots[i + 2]];
      else for (let i = 0; i < dots.length; i += 3) dot(x + dots[i], y + dots[i + 1], pal[dots[i + 2]]);
    }
    if (!still && Math.random() < dt * 0.7) shed(plants[(plants.length * (0.5 + 0.5 * Math.random())) | 0], front === 1 ? 1 : 0, 1);
    petals = petals.filter((f) => (f.age += dt) < f.life);
    for (const f of petals) {
      f.vx -= f.vx * dt * 1.8;
      f.vy += (5 - f.vy) * dt * 1.8;
      f.x += (f.vx + 7 + 6 * Math.sin(f.age * 4 + f.spin)) * f.near * dt;
      f.y += f.vy * f.near * dt;
      const shape = f.near < 0.45 || f.life - f.age < 0.25 ? 3 : ((f.age * 5 + f.spin) | 0) % 3;
      const x = Math.round(f.x), y = Math.round(f.y);
      if (y > sky - 14) for (const [dx, dy, k] of FLUTTER[shape]) dot(x + dx, y + dy, palette(0, 0, f.stage)[k]);
    }
    ctx.putImageData(image, 0, 0);
    canvas.classList.add('ready');
    if (!still || changing || front !== goal) wake();
  }
  function wake(fresh) {
    if (fresh) last = 0;
    if (!frame && visible) frame = requestAnimationFrame(draw);
  }

  resize();
  new ResizeObserver(resize).observe(canvas.parentElement);
  document.fonts?.ready.then(resize);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; wake(); }).observe(canvas);
  calm.addEventListener('change', () => wake());

  return {
    turn(on) { goal = on ? 1 : 0; wake(); },
    touch(clientX, clientY) {
      const b = canvas.getBoundingClientRect();
      const x = Math.floor((clientX - b.left) / scale), y = Math.floor((clientY - b.top) / scale);
      if (calm.matches || x < 0 || x >= W || y < 0 || y >= H || !worldZ[y * W + x]) return;
      const z = worldZ[y * W + x], wx = ((x + 0.5 - W / 2) * z) / focal;
      if (waves.length === TOUCHES) waves.shift();
      waves.push({ x: wx, z, away: Float32Array.from(at, (_, k) => Math.hypot(landX[k] - wx, landZ[k] - z)), start: performance.now() / 1000 });
      wake();
    },
  };
}
