// A misty valley at first light, full of resting butterflies. Some of them sit along paths that all branch
// from one plant in front. When the butterfly on it opens its wings, the change runs along the paths: brown wings
// open blue, a few butterflies leave, and everything off the paths stays as it was.
// The land is a height map seen in perspective. Everything is drawn into a small canvas, one art pixel at a
// time, and scaled up without smoothing.
import { SPRITES } from './sprites.js';
import { BEATS, flying, INKS, OPEN, sitting } from './wings.js';

const NEAR = 1.45;      // distance of the ground at the bottom edge
const FAR = 60;         // distance where the ground meets the mist
const EYE = 1.5;        // camera height
const HORIZON = 0.565;  // share of the height above the horizon, more if the text needs it
const CLEAR = 34;       // CSS pixels kept free below the text
const REACH = 66;       // length of the longest path
const OUT = 2.8;        // seconds for a change to run to the end of the paths
const RUNS = 8;         // changes on their way at once
const TOUCHES = 4;      // touch waves alive at once
const TOUCH_LIFE = 3.4; // seconds
const SPAN = 0.36;      // width of a butterfly on the land's scale

const rgb = (hex) => ((255 << 24) | (parseInt(hex.slice(4), 16) << 16) | (parseInt(hex.slice(2, 4), 16) << 8) | parseInt(hex.slice(0, 2), 16)) >>> 0;
const blend = (a, b, t) => [0, 8, 16].reduce((out, at) => out | (Math.round(((a >> at) & 255) + (((b >> at) & 255) - ((a >> at) & 255)) * t) << at), 255 << 24) >>> 0;
// One ramp for the land, the mist and the plants, white to deep green. Light and shade are steps along it.
const LAND = new Uint32Array(['ffffff', 'f3faf0', 'e4f4e2', 'cdeacd', 'aedbb8', '89c7a2', '65b08d', '479679', '2f7a67', '1f5f56'].map(rgb));
// The same steps in the light of the open wings.
const LIT = new Uint32Array(['ffffff', 'f0f8ff', 'dcefff', 'c0e2ff', '9dd0fb', '7abaf2', '5aa0e2', '4185cc', '2f6bb0', '255592'].map(rgb));
const TOP = LAND.length - 1;
// Butterfly colors, by key of wings.js.
const WINGS = {
  morpho: { a: 'b4e2ff', b: '6cbcff', c: '348dfa', d: '2062d6', e: '1c2456', w: 'ffffff', f: 'f2d8a8', g: 'c4935f', h: '8a5a3b', i: 'fbe8b4', j: '2f1d28', k: '2b1c22', l: '7d5848' },
  swallowtail: { a: 'ffd8ae', b: 'ffa572', c: 'f4774e', d: 'd8573a', e: '3d1e2c', j: 'dd2450', k: '2b1c22', l: '7d5848', f: 'ffa572', g: 'f4774e', h: '3d1e2c' },
  white: { a: 'ffffff', b: 'eef7ea', c: 'bcd8be', d: 'bcd8be', e: '4c5a50', k: '4c5a50', l: '8a9a88', f: 'ffffff', g: 'eef7ea', h: 'bcd8be' },
};

const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map((n) => (n + 0.5) / 16);
// Flat steps with a narrow dithered seam between them.
const seam = (x, y, hard = 2.2) => (BAYER[(y & 3) * 4 + (x & 3)] - 0.5) / hard + 0.5;

// Plant keys and the step each takes.
const KEYS = { a: 0, b: 2, c: 4, s: 6.4, t: 8, l: 3.6, m: 5, n: 6, x: 7, y: 8, z: 9 };
const NAMES = Object.keys(KEYS);
const [BLADE, MID, STEM, SHADE, DIM, LEAFLET, UNDER, RIB] = [...'lmstnxyz'].map((k) => NAMES.indexOf(k));
const HAZES = 4;
// Palettes by light (-1 to 2), haze and ramp.
const PLANTS = [];
for (let light = -1; light < 3; light++) for (let haze = 0; haze < HAZES; haze++) for (const ramp of [LAND, LIT]) {
  PLANTS.push(new Uint32Array(NAMES.map((k) => {
    const step = KEYS[k], far = step > 2.5 ? step + (2.5 - step) * haze * 0.2 : step;
    return ramp[Math.max(0, Math.min(TOP, Math.round(far) - light))];
  })));
}
const plantColors = (light, haze, lit) => PLANTS[((light + 1) * HAZES + haze) * 2 + lit];
const wingColors = Object.fromEntries(Object.entries(WINGS).map(([kind, colors]) => [kind, Array.from({ length: HAZES }, (_, haze) =>
  new Uint32Array(INKS.map((k) => blend(rgb(colors[k] ?? colors.a), LAND[2], haze * 0.13))))]));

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
  const w = Math.max(...rows.map((r) => r.length)), h = rows.length, out = [];
  rows.forEach((row, y) => [...row].forEach((ch, x) => { if (ch !== '.') out.push((flip ? w - 1 - x : x) - (w >> 1), y - h + 1, NAMES.indexOf(ch)); }));
  return { w, h, dots: new Int16Array(out) };
}
const ART = {};
for (const [k, text] of Object.entries(SPRITES)) {
  const rows = text.replace(/^\n|\n$/g, '').split('\n');
  ART[k] = [compile(rows, false), compile(rows, true)];
  if (k[0] !== 'W') continue;
  const dim = rows.map((row) => row.replace(/[lm]/g, 'n'));
  ART[`${k}n`] = [compile(dim, false), compile(dim, true)];
}
// Every plant by apparent size, largest first: [smallest width it suits, sprite].
const SPECIES = {
  perch: [[15, 'N1'], [8, 'N2'], [4.5, 'N3'], [2.4, 'N4'], [0, null]],
  lace: [[14, 'U1'], [9, 'U2'], [4.6, 'U3'], [2.4, 'N4'], [0, null]],
  spire: [[13, 'T1'], [7, 'T2'], [4, 'T3'], [0, null]],
  plume: [[12, 'Y1'], [7, 'Y2'], [4, 'Y3'], [0, null]],
};
// Leaves along a stem: side, share of the stem's height, sprite.
const SMALL_LEAVES = [[1, 0.22, 'L2'], [-1, 0.46, 'L2']];
const LEAVES = [[1, 0.2, 'L1'], [-1, 0.42, 'L3']];
const TALL_LEAVES = [[1, 0.34, 'L4'], [-1, 0.47, 'L5'], [1, 0.6, 'L1'], [-1, 0.72, 'L3']];

// A fern frond as x, y, key and share of its length, measured from its root. It arches over and tapers,
// with a gap between its leaflets so they read one by one. The upper side catches the light.
function frond(length, lean, seed, back) {
  const out = [], gap = length > 30 ? 4 : 3, stalk = (k) => [lean * length * (0.3 * k + 0.7 * k * k), -length * (1.3 * k - 0.62 * k * k * (0.5 + Math.abs(lean)))];
  const put = (x, y, key, k) => out.push(Math.round(x), Math.round(y), key, k);
  for (let i = Math.round(length * 0.2); i < length; i += gap) {
    const k = i / length, [x, y] = stalk(k), [nx, ny] = stalk(k + 0.02), along = Math.atan2(ny - y, nx - x);
    const long = Math.max(1.5, length * 0.3 * Math.pow(Math.sin(Math.PI * Math.min(1, 0.22 + k * 0.78)), 0.7) * (0.9 + 0.2 * hash(i, seed)));
    for (const side of [-1, 1]) for (let j = 1; j <= long; j++) {
      const q = j / long, a = along + side * (1.25 - 0.4 * q), upper = side * Math.sign(lean || 1) < 0, fx = x + Math.cos(a) * j, fy = y + Math.sin(a) * j + q * q * long * 0.16;
      put(fx, fy, back ? (upper ? STEM : LEAFLET) : upper ? LEAFLET : UNDER, k);
      if (gap > 3 && q < 0.7) put(fx + Math.cos(along), fy + Math.sin(along), back ? LEAFLET : UNDER, k);
    }
  }
  for (let i = 0; i <= length * 1.4; i++) { const k = i / (length * 1.4); put(...stalk(k), back ? UNDER : RIB, k); }
  return Float32Array.from(out);
}

// The paths, each a list of [across, distance]. Across is a share of half the view, so they fork the same
// way on any screen. Every path but the first starts on an earlier one.
const PATHS = [
  [[0, 1.3], [0.04, 2], [-0.03, 2.9]],
  [[-0.03, 2.9], [-0.28, 3.5], [-0.6, 4.6], [-0.88, 6.6], [-0.78, 10], [-0.56, 17], [-0.66, 30], [-0.6, 52]],
  [[-0.28, 3.5], [-0.33, 5.2], [-0.2, 8.5], [-0.33, 15], [-0.24, 28], [-0.3, 52]],
  [[-0.03, 2.9], [0.2, 3.5], [0.38, 5], [0.3, 8], [0.44, 14], [0.34, 27], [0.4, 52]],
  [[0.38, 5], [0.7, 6], [0.95, 8.4], [0.84, 14], [0.7, 24], [0.76, 52]],
  [[0.3, 8], [0.1, 10.5], [0.02, 17], [0.1, 30], [0.04, 52]],
  [[0.02, 1.6], [-0.34, 1.95], [-0.75, 2.3], [-1.15, 2.7]],
  [[0.03, 1.8], [0.42, 2.15], [0.8, 2.5], [1.15, 3.1]],
];

// changed: whether the change has already run its course when the scene first shows.
export function createField(canvas, { changed = false } = {}) {
  const ctx = canvas.getContext('2d', { alpha: false });
  if (!ctx) return null; // the CSS background behind the canvas stands in

  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  let W = 0, H = 0, sky = 0, scale = 3, focal = 1, squeeze = 1, half = 1;
  let image, px, backdrop, worldZ, toneAt;
  let text = { left: 0, right: 0, bottom: 0 }; // the part of the sky the text takes up
  let trail = [], map; // points along the paths, and what is near them on a coarse grid
  // One entry per visible ground pixel.
  let at, level, cut, windX, windZ, landX, landZ, along, near, turns;
  let plants = [], tufts = [], waves = [];
  // Whether everything has settled as changed, whether it will be, and the changes on their way, oldest first.
  let settled = +changed, goal = settled, runs = [];
  let frame = 0, last = 0, visible = true;

  // Height of the land: a shallow valley with low swells, rising into hills at the sides.
  function land(x, z) {
    const s = x * squeeze;
    const side = Math.abs(s) / (3.2 + z * 0.62);
    return 0.2 * Math.sin(s * 0.55 + z * 0.42 + 0.7) + 0.16 * Math.sin(z * 0.95 - s * 0.24)
      + smooth(z / 16) * (2.6 * smooth(side - 0.32) * (1 + 0.3 * Math.sin(s * 0.21 + 1.2)) + 0.35 * Math.sin(z * 0.33 + s * 0.12 + 2));
  }
  const rowOf = (x, z) => sky + (focal * (EYE - land(x, z))) / z;

  function resize() {
    const place = canvas.parentElement, box = place.getBoundingClientRect();
    if (!box.width || !box.height) return;
    scale = Math.max(3, Math.round(box.width / 480));
    const w = Math.ceil(box.width / scale), h = Math.ceil(box.height / scale);
    // The land starts below the last thing in the sky: the button, or the line under a page's title.
    const lowest = (place.querySelector('button') ?? place.querySelector('.lede'))?.getBoundingClientRect();
    const line = Math.round(Math.max(h * HORIZON, Math.min(h * 0.74, lowest ? (lowest.bottom - box.top + CLEAR) / scale : 0)));
    const lines = [...place.querySelectorAll('h1, .lede, .facts, button')].map((el) => {
      const range = document.createRange();
      range.selectNodeContents(el);
      return range.getBoundingClientRect();
    });
    const left = Math.floor((Math.min(...lines.map((r) => r.left)) - box.left) / scale), right = Math.ceil((Math.max(...lines.map((r) => r.right)) - box.left) / scale);
    const bottom = lowest ? Math.ceil((lowest.bottom - box.top) / scale) : 0;
    if (w === W && h === H && line === sky && left === text.left && right === text.right && bottom === text.bottom) return;
    text = { left, right, bottom };
    W = canvas.width = w;
    H = canvas.height = h;
    sky = line;
    canvas.style.width = `${W * scale}px`;
    canvas.style.height = `${H * scale}px`;
    place.style.setProperty('--px', `${scale}px`);
    focal = ((H - sky) * NEAR) / EYE;
    half = W / 2 / focal;
    squeeze = Math.max(1, Math.pow(1.85 / half, 0.6));
    image = ctx.createImageData(W, H);
    px = new Uint32Array(image.data.buffer);
    backdrop = new Uint32Array(W * H);
    waves = []; // their distances belong to the old ground
    runs = [];
    settled = goal;
    layPaths();
    paintSky();
    shapeLand();
    plant();
    wake(true);
  }

  // The paths as points a small step apart, each with its distance along the path from the first butterfly.
  function layPaths() {
    trail = [];
    PATHS.forEach((path) => {
      const start = path[0], from = trail.length ? trail.reduce((a, b) => (Math.hypot(b.u - start[0], b.z - start[1]) < Math.hypot(a.u - start[0], a.z - start[1]) ? b : a)).far : 0;
      let far = from, px, pz;
      for (let i = 0; i + 1 < path.length; i++) {
        const [a, b, c, d] = [-1, 0, 1, 2].map((k) => path[clamp(i + k, 0, path.length - 1)]), steps = 14;
        for (let k = 0; k < steps; k++) {
          const t = k / steps, bend = (n) => 0.5 * (2 * b[n] + (c[n] - a[n]) * t + (2 * a[n] - 5 * b[n] + 4 * c[n] - d[n]) * t * t + (3 * b[n] - a[n] - 3 * c[n] + d[n]) * t ** 3);
          const u = bend(0), z = bend(1), x = u * half * z;
          if (px !== undefined) far += Math.hypot(x - px, z - pz);
          trail.push({ u, x, z, far });
          px = x;
          pz = z;
        }
      }
    });
    // Looked up through a grid that is even in screen terms: across, and by the log of the distance.
    const cols = 128, rows = 128, side = new Float32Array(cols * rows), far = new Float32Array(cols * rows);
    for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
      const z = Math.exp((j / (rows - 1)) * Math.log(FAR)), x = ((i / (cols - 1)) * 2.6 - 1.3) * half * z;
      let best = 1e9, to = 0;
      for (const p of trail) {
        const d = (p.x - x) ** 2 + ((p.z - z) * 1.5) ** 2;
        if (d < best) { best = d; to = p.far; }
      }
      side[j * cols + i] = Math.sqrt(best);
      far[j * cols + i] = to;
    }
    map = (x, z) => {
      const i = clamp((x / (half * z) + 1.3) / 2.6) * (cols - 1.001), j = clamp(Math.log(z) / Math.log(FAR)) * (rows - 1.001);
      const i0 = i | 0, j0 = j | 0, a = i - i0, b = j - j0, k = j0 * cols + i0;
      const mix = (g) => (g[k] * (1 - a) + g[k + 1] * a) * (1 - b) + (g[k + cols] * (1 - a) + g[k + cols + 1] * a) * b;
      return [mix(side), mix(far)];
    };
  }
  // How far inside a path a point is, 1 in the middle to 0 outside, and its distance along it.
  function linked(x, z) {
    const [side, far] = map(x, z), wide = (0.12 + z * 0.05) * Math.min(1.5, half) * (1 + 0.25 * Math.sin(z * 2.1 + x));
    return [smooth(1.35 - side / wide), far + side * 0.5];
  }

  // Wooded ridges that open around the text and sink into mist, under a sky that is lightest in the middle.
  function paintSky() {
    const middle = (text.left + text.right) / 2, reach = Math.max(W * 0.2, (text.right - text.left) / 2);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const d = Math.hypot((x - middle) / (reach * 1.35), (y - sky * 0.62) / (sky * 0.95));
      const v = 2.7 * smooth((d - 0.72) / 1.15), i = v | 0;
      backdrop[y * W + x] = LAND[v - i > seam(x, y) ? i + 1 : i];
    }
    const room = Math.max(1, W / 2 - reach), high = clamp(room / (H * 0.42), 0.2, 1); // no room beside the text, no cliffs
    const gap = CLEAR / scale, ridges = [
      { tone: 2.2, rise: 0.4 * high, low: 0.05, seed: 1, r: 3.2, drop: 0.17 },
      { tone: 3.4, rise: 0.27 * high, low: 0.035, seed: 2, r: 4.4, drop: 0.13 },
      { tone: 4.9, rise: 0.15 * high, low: 0.015, seed: 3, r: 5.6, drop: 0.1 },
    ];
    for (const { tone, rise, low, seed, r, drop } of ridges) {
      const crest = (x) => {
        const side = clamp((Math.abs(x - middle) - reach * 0.92) / room), lean = x < middle ? 1.12 : 0.86;
        const rough = Math.sin(x * 0.031 * (1 + seed * 0.2) + seed * 2.4) * 0.5 + Math.sin(x * 0.083 + seed * 5.1) * 0.22;
        return sky - Math.min(H * low, gap * 0.4) - H * (rise * lean * Math.pow(side, 0.85) * (1 + 0.22 * rough) + 0.012 * rough);
      };
      const crowns = [];
      for (let j = 0; j * r * 0.62 < H * (rise + low) + r; j++) for (let i = -1; i * r * 1.15 < W + r; i++) {
        const x = (i + 0.8 * hash(i, j, seed) + (j & 1) * 0.5) * r * 1.15, y = crest(x) + (j + 0.7 * hash(i, j, seed + 9)) * r * 0.62;
        if (y < sky + r) crowns.push({ x, y, r: r * (0.72 + 0.5 * hash(i, j, seed + 5)), under: j * r * 0.62, tall: hash(i, j, seed + 7) < 0.16 && j < 3 });
      }
      crowns.sort((a, b) => a.y - b.y);
      for (const c of crowns) {
        const mist = smooth(1 - c.under / (H * drop)) * smooth((sky + 3 - c.y) / (H * 0.05) + 0.25);
        // Under the text, no crown grows up into the lines.
        const free = Math.abs(c.x - middle) < reach + c.r ? (c.y - text.bottom - 2) / c.r : 9, up = Math.min(c.tall ? 1.75 : 1.05, Math.max(0.4, free));
        for (let y = Math.floor(c.y - c.r * up); y <= c.y + c.r * 1.6; y++) for (let x = Math.floor(c.x - c.r); x <= c.x + c.r; x++) {
          const nx = (x - c.x) / c.r, ny = (y - c.y) / (y < c.y ? c.r * up : c.r * 1.6);
          if (nx * nx + ny * ny > 1 || x < 0 || x >= W || y < 0 || y >= H) continue;
          const lean = x < middle ? 1 : -1; // lit from the bright middle of the sky
          const v = Math.max(0, 0.35 + (tone - 0.35) * mist + (-0.75 * nx * lean + 0.85 * ny) * (0.25 + 0.16 * tone) * mist), i = v | 0;
          backdrop[y * W + x] = LAND[Math.min(TOP, v - i > seam(x, y, 3) ? i + 1 : i)];
        }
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
    [level, cut, landX, landZ, along, near, turns] = Array.from({ length: 7 }, () => new Float32Array(n));
    windX = new Int16Array(n);
    windZ = new Int16Array(n);
    at.forEach((i, k) => {
      const x = worldX[i], z = worldZ[i], sx = i % W, sy = (i / W) | 0, u = (sx + 0.5 - W / 2) / (W / 2);
      const slope = clamp((land(x, z + 0.15) - land(x, z - 0.15)) * 10, -1.6, 1.1), [link, far] = linked(x, z);
      level[k] = 1.1 + 6 / (1 + z / 6.5) + slope * smooth(1.3 - z / 60)
        - 0.9 * Math.exp(-u * u * 9) * smooth(z / 9) + 0.2 * Math.sin(x * 1.1 + z * 0.7) - 0.7 * link + marks[i];
      // The low light catches the top of every rise that hides land behind it.
      for (let up = 1; up < 3; up++) if (sy >= up && worldZ[i - up * W] > z * (1.06 + 0.03 * up)) { level[k] -= 1.8 / up; break; }
      toneAt[i] = level[k] - marks[i];
      cut[k] = seam(sx, sy, z < 4 ? 8 : z < 9 ? 5 : 2.4);
      landX[k] = x;
      landZ[k] = z;
      along[k] = far;
      near[k] = link;
      turns[k] = link > 0.5 + 0.34 * (BAYER[(sy & 3) * 4 + (sx & 3)] - 0.5) ? 1 : 0;
      windX[k] = x * 0.5 * STEPS;
      windZ[k] = z * 0.35 * STEPS;
    });
  }

  // Small blades pressed into the ground as light and shade.
  function grass() {
    const marks = new Float32Array(W * H), cell = 0.3;
    const mark = (x, y, v) => { if (x >= 0 && x < W && y >= 0 && y < H) marks[y * W + x] = v; };
    for (let iz = Math.floor(16 / cell); iz * cell > 1.3; iz--) for (let ix = -Math.ceil(half * iz) - 2; ix <= half * iz + 2; ix++) {
      const x = (ix + hash(ix, iz, 20)) * cell, z = (iz + hash(ix, iz, 21)) * cell;
      if (hash(ix, iz, 22) > 0.5) continue;
      const sx = Math.round(W / 2 + (x * focal) / z), sy = Math.round(rowOf(x, z)), size = (0.13 * focal) / z;
      if (size < 1.6) continue;
      const blades = size > 6 ? 5 : size > 3 ? 3 : 2, tall = Math.max(2, Math.round(size));
      for (let b = 0; b < blades; b++) {
        const side = b - (blades - 1) / 2, h = Math.round(tall * (1 - 0.25 * Math.abs(side) + 0.3 * hash(ix, iz, 30 + b)));
        for (let j = 0; j < h; j++) {
          const k = j / h;
          mark(sx + Math.round(side * (size > 6 ? 2 : 1) * (0.6 + k * k * 1.2)), sy - j, k > 0.55 ? -0.9 : k > 0.2 ? -0.3 : 0.7);
        }
      }
    }
    return marks;
  }

  const hazeAt = (z) => (z > 24 ? 3 : z > 13 ? 2 : z > 7 ? 1 : 0);
  const sway = (x, z) => ({ windX: (x * 0.5 * STEPS) | 0, windZ: (z * 0.35 * STEPS) | 0 });

  function plant() {
    plants = [];
    tufts = [];
    const heads = [];
    // One plant, with the butterfly that sits on it if there is one.
    function add(x, z, kind, seed, { size = (0.17 * focal) / z, tall = 0.2, bug, wide = 0 }) {
      const y = Math.round(rowOf(x, z)), sx = Math.round(W / 2 + (x * focal) / z);
      if (sx < -20 || sx > W + 20) return;
      if (y < H && worldZ[clamp(y, 0, H - 1) * W + clamp(sx, 0, W - 1)] < z * 0.94) return; // behind a rise
      const name = SPECIES[kind].find(([min]) => size >= min)[1], art = name && ART[name][(seed * 1013) & 1];
      const stem = Math.max(1, Math.round((tall * focal) / z)), curve = size < 5 ? 0 : (hash((seed * 1e6) | 0, 6) - 0.5) * stem * 0.4;
      const across = Math.max(size, wide), top = sx + curve, head = y - stem - across * 0.3;
      if (across > 5) {
        if (heads.some((o) => Math.abs(o.x - top) < (o.r + across) * 0.42 && Math.abs(o.y - head) < (o.r + across) * (o.first ? 0.6 : 0.36))) return;
        heads.push({ x: top, y: head, r: across });
      }
      const [link, far] = linked(x, z);
      plants.push({ sx, y, x, z, art, size, seed, stem, curve, bug, side: (seed * 509) & 1 ? 1 : -1, haze: hazeAt(z), linked: link > 0.05, far, open: goal, gone: bug?.roams || (goal && bug?.goes) ? 1 : 0, ...sway(x, z) });
    }
    cast(heads);
    ferns();
    for (const [from, to, cell] of [[1.5, 6, 0.3], [6, 14, 0.4], [14, 30, 0.66], [30, 56, 1.1]]) {
      for (let iz = Math.floor(from / cell); iz * cell < to; iz++) for (let ix = -Math.ceil((half * to) / cell) - 1; ix <= (half * to) / cell + 1; ix++) {
        const x = (ix + hash(ix, iz, 7)) * cell, z = (iz + hash(ix, iz, 8)) * cell;
        if (Math.abs(x) > half * z + 1 || z < 1.45) continue;
        const [link] = linked(x, z), chance = hash(ix, iz, 9), seed = hash(ix, iz, (cell * 100) | 0), tall = 0.16 + 0.16 * hash(ix, iz, 12);
        const wide = ((SPAN * focal) / z) * (0.8 + 0.4 * hash(ix, iz, 13));
        if (link > 0.35) {
          if (chance < 0.8) add(x, z, 'perch', seed, { tall, wide: wide * 0.62, bug: { kind: 'morpho', size: wide, way: (seed * 7919) & 1, goes: hash(ix, iz, 14) < 0.16 ? 'away' : hash(ix, iz, 14) < 0.3 ? 'up' : '' } });
        } else if (link < 0.05) {
          if (chance < 0.055) add(x, z, 'lace', seed, { tall: tall * 1.1, wide: wide * 0.8, bug: { kind: hash(ix, iz, 15) < 0.72 ? 'swallowtail' : 'white', size: wide, way: (seed * 7919) & 1, roams: hash(ix, iz, 15) > 0.86 } });
          else if (chance < (z < 3 ? 0.34 : 0.2)) add(x, z, chance < 0.1 ? 'plume' : chance < 0.15 ? 'spire' : 'lace', seed, { tall: tall * (chance < 0.1 ? 1.5 : 0.8) });
        }
      }
    }
    for (let iz = 4; iz * 0.3 < 6.5; iz++) for (let ix = -Math.ceil(half * 22); ix <= half * 22; ix++) {
      const x = (ix + hash(ix, iz, 40)) * 0.3, z = (iz + hash(ix, iz, 41)) * 0.3;
      if (Math.abs(x) > half * z + 0.5 || hash(ix, iz, 42) > (iz < 11 ? 0.42 : 0.22)) continue;
      tuft(x, z, hash(ix, iz, 43), 0.7 + 0.6 * hash(ix, iz, 44));
    }
    plants.sort((a, b) => b.z - a.z);
  }

  // The plant in front. Three butterflies share its stems: the first to change, one that follows and one
  // that leaves. The fourth sits on a stem of its own. Wide screens get two more, up beside the text.
  function cast(heads) {
    const ground = H - sky, big = clamp(Math.min(ground * 0.32, W * 0.2), 14, 44), small = big * 0.8, root = W / 2, foot = H + 8;
    const add = (x, y, z, from, size, kind, goes, far, way, seed) => {
      heads.push({ x, y: y - size * 0.1, r: size * 1.25, first: true });
      plants.push({
        sx: Math.round(from), y: foot, x: ((x - W / 2) * z) / focal, z, art: ART[size > 24 ? 'N1' : 'N2'][0], size: size * 0.4, seed, stem: Math.round(foot - y), curve: Math.round(x - from), thick: true,
        bug: { kind, size, way, goes, lead: far === 0 }, side: x < W / 2 - 1 ? 1 : -1, haze: 0, linked: far !== null, far: far ?? 0, open: goal, gone: goal && goes ? 1 : 0, ...sway(((x - W / 2) * z) / focal, z),
      });
    };
    add(root - big * 0.1, sky + ground * 0.34, 1.3, root, big, 'morpho', '', 0, 0, 0.31);
    add(root + big * 1.32, sky + ground * 0.55, 1.28, root, small, 'morpho', '', 0.64, 1, 0.62);
    add(root - big * 1.42, sky + ground * 0.52, 1.29, root, small, 'morpho', 'away', 1.24, 0, 0.17);
    add(Math.min(W - small * 0.7, root + big * 2.65), sky + ground * 0.42, 1.27, Math.min(W - small * 0.4, root + big * 2.9), small, 'swallowtail', '', null, 1, 0.83);
    const room = Math.min(text.left, W - text.right);
    if (room < 78 || sky < 110) return;
    const large = clamp(room * 0.42, 40, 60);
    add(room * 0.46, sky - ground * 0.16, 1.1, room * 0.3, large, 'morpho', '', 2.4, 0, 0.44);
    add(W - room * 0.42, sky - ground * 0.3, 1.12, W - room * 0.3, large * 0.92, 'swallowtail', '', null, 1, 0.58);
  }

  // Ferns along the bottom edge, thickest in the corners and none under the plant in front.
  function ferns() {
    const tall = clamp((H - sky) * 0.52, 16, 76), count = Math.max(3, Math.round(W / 52));
    for (let i = 0; i <= count; i++) {
      const u = (i / count) * 2 - 1, long = tall * (0.3 + 0.75 * u * u) * (0.85 + 0.3 * hash(i, 61));
      if (long < 13 || Math.abs(u) < 0.2) continue;
      const sx = Math.round(W / 2 + u * W * 0.5 + (hash(i, 60) - 0.5) * 14), z = 1.34 - 0.1 * u * u, x = ((sx - W / 2) * z) / focal;
      const fronds = [-0.6, 0.55, -1, 0.95, -0.1].map((lean, j) => frond(Math.round(long * (1.06 - 0.3 * Math.abs(lean)) * (0.85 + 0.3 * hash(i, j, 62))), lean + 0.25 * (hash(i, j, 63) - 0.5), i * 7 + j, j < 2));
      plants.push({ sx, y: H + 3 + Math.round(3 * hash(i, 64)), x, z, fronds, size: long, seed: hash(i, 65), linked: false, far: 0, open: 0, gone: 0, haze: 0, ...sway(x, z) });
    }
  }

  // A tuft of grass, with a few long blades above it close to the camera.
  function tuft(x, z, seed, grow) {
    const y = Math.round(rowOf(x, z)), sx = Math.round(W / 2 + (x * focal) / z), size = (0.17 * grow * focal) / z;
    if (sx < -20 || sx > W + 20 || (y < H && worldZ[clamp(y, 0, H - 1) * W + clamp(sx, 0, W - 1)] < z * 0.94)) return;
    if (tufts.some((o) => Math.abs(o.x - sx) < (o.size + size) * 0.55 && Math.abs(o.y - y) < (o.size + size) * 0.3)) return;
    tufts.push({ x: sx, y, size });
    const dim = toneAt[clamp(y, 0, H - 1) * W + clamp(sx, 0, W - 1)] < 5.2;
    const names = size > 11 ? ['W1', 'W6', 'W5'] : size > 7 ? ['W2', 'W5', 'W2'] : size > 4.4 ? ['W3'] : ['W4'];
    const art = ART[names[((seed * 97) | 0) % names.length] + (dim ? 'n' : '')][(seed * 1013) & 1], blades = [];
    if (size > 8.5) for (let b = 0; b < 3; b++) {
      const wild = hash((seed * 1e6) | 0, b + 5), side = b - 1 + (wild - 0.5);
      blades.push({ dx: b - 1, lean: side * size * 0.75, h: Math.round(size * (1.1 + 0.9 * wild)) });
    }
    const [link, far] = linked(x, z);
    plants.push({ sx, y, x, z, art, blades, dim, size, seed, linked: link > 0.3, far, open: goal, gone: 0, haze: z > 5 ? 1 : 0, ...sway(x, z) });
  }

  const dot = (x, y, c) => { if (x >= 0 && x < W && y >= 0 && y < H) px[y * W + x] = c; };
  function stamp(dots, x, y, colors, flip) {
    const m = flip ? -1 : 1;
    if (x > 50 && x < W - 50 && y > 50 && y < H - 50) for (let i = 0; i < dots.length; i += 3) px[(y + dots[i + 1]) * W + x + m * dots[i]] = colors[dots[i + 2]];
    else for (let i = 0; i < dots.length; i += 3) dot(x + m * dots[i], y + dots[i + 1], colors[dots[i + 2]]);
  }
  const spread = (u) => (REACH * (Math.exp(u * 3.2) - 1)) / (Math.exp(3.2) - 1);

  // The wings while a change passes, as steps from shut to open: a few beats, then still.
  const BEATING = [0, 1, 3, 5, 3, 1, 2, 4, 5];

  // A butterfly in the air: gone runs from 0 on its perch to 1. One that leaves flies out of view,
  // and any other circles near its perch.
  function flight(p, x, y, t) {
    const { bug, gone, seed } = p, out = bug.goes === 'away', side = out ? (p.sx + p.curve < W / 2 ? -1 : 1) : p.side;
    const flutter = Math.sin(t * 7 + seed * 40) * Math.min(1, gone * 6);
    let size = bug.size, fx, fy;
    if (out) {
      const far = p.z > 3.4, e = gone * gone * (1.6 - 0.6 * gone);
      fx = x + side * e * (far ? W * 0.12 : W * 0.62) + Math.sin(gone * 11 + seed * 9) * bug.size * 0.5 * Math.min(1, gone * 3);
      fy = y - (far ? (y - sky) * Math.sqrt(gone) : ground() * (0.34 * Math.sin(Math.min(1, gone * 1.4) * 1.57) + 0.4 * e)) + flutter * size * 0.1;
      size *= far ? 1 - 0.8 * gone : 1 - 0.25 * gone;
    } else {
      const a = t * (0.5 + 0.4 * seed) + seed * 50, wide = bug.size * (1.6 + 1.4 * seed) * smooth(gone);
      fx = x + Math.sin(a) * wide * 1.5;
      fy = y - wide * (0.9 + 0.55 * Math.sin(a * 1.7)) + flutter * size * 0.12;
    }
    // The text has the sky to itself.
    const edge = size * 0.6, over = Math.min(fx - (text.left - edge), text.right + edge - fx);
    const roof = over > -20 ? sky + edge * 0.7 : sky * 0.45 + (sky * 0.55 + edge * 0.7) * smooth(1 + (over + 20) / 30);
    return [Math.round(fx), Math.round(Math.max(fy, roof)), size, fx];
  }
  const ground = () => H - sky;

  function drawBug(p, x, y, t, lift, still) {
    const { bug } = p, colors = wingColors[bug.kind][p.haze];
    if (p.gone >= 1 && bug.goes === 'away') return;
    if (p.gone > 0 && !still) {
      const [fx, fy, size, at] = flight(p, x, y, t), left = at < (p.lastX ?? at);
      if (Math.abs(at - (p.lastX ?? at)) > 0.05) p.left = left;
      p.lastX = at;
      const beat = [0, 1, 2, 3, 4, 5, 4, 2][((t * 16 + p.seed * 31) | 0) & 7];
      stamp(flying(bug.kind, size, p.z > 3.4 && bug.goes === 'away' ? 2 : 1, Math.min(beat, BEATS - 1)), fx, fy, colors, p.left);
      return;
    }
    let pose;
    if (bug.kind !== 'morpho') pose = still || sin((t * (60 + 50 * p.seed) + p.seed * TURN * 7) | 0) < 0.72 ? OPEN : OPEN - 1;
    else if (p.open === 0) pose = Math.abs(lift) > 0.35 ? 2 : !still && bug.lead && (t % 5) > 4.6 ? 1 : 0;
    else if (p.open === 1) pose = still || sin((t * (70 + 60 * p.seed) + p.seed * TURN * 7) | 0) < 0.6 ? OPEN : OPEN - 1 - (p.seed > 0.5 ? 1 : 0);
    else pose = still ? (p.open > 0.5 ? OPEN : 0) : BEATING[Math.round(p.open * (BEATING.length - 1))];
    stamp(sitting(bug.kind, bug.size, bug.way, pose), x, y, colors, p.side < 0);
  }

  function draw(ms) {
    frame = 0;
    const still = calm.matches;
    const busy = runs.length > 0 || waves.length > 0 || flights > 0;
    if (ms - last < (busy ? 30 : 60)) return wake();
    const dt = Math.min(0.1, (ms - last) / 1000 || 0), t = ms / 1000;
    last = ms;

    // Every press sends another change out from the first butterfly, undoing included, and what the last
    // one to pass said holds. A press while one is still on its way simply follows it.
    for (const run of runs) {
      run.gone += dt / OUT;
      run.edge = spread(run.gone);
      run.wide = 0.12 + run.edge * 0.05;
      run.power = 1 - 0.5 * run.gone;
    }
    if (still) { runs = []; settled = goal; waves = []; }
    while (runs[0]?.gone >= 1) settled = runs.shift().on;
    waves = waves.filter((w) => t - w.start < TOUCH_LIFE);

    const rings = waves.map((w) => {
      const age = Math.max(0, t - w.start), r = 0.9 * (Math.exp(age * 1.15) - 1);
      return { x: w.x, z: w.z, away: w.away, r, wide: 0.12 + r * 0.08, power: 1.15 * Math.exp(-age * 0.7) * smooth((TOUCH_LIFE - age) / 1.2) };
    });

    px.set(backdrop);
    const wx = still ? 0 : (t * 0.95 * STEPS) | 0, wz = still ? 0 : (t * 0.21 * STEPS) | 0;
    for (let k = 0; k < at.length; k++) {
      let v = level[k], ramp = LAND;
      const gust = sin(windX[k] - wx + ((sin(windZ[k] + wz) * 220) | 0));
      if (gust > 0.4) v -= (gust - 0.4) * 1.1;
      if (near[k] > 0) {
        let on = settled;
        for (const run of runs) {
          const q = (along[k] - run.edge) / run.wide;
          if (q < 0) on = run.on;
          if (q > -8 && q < 3) v -= WAVE[((q + 8) * 32) | 0] * run.power * near[k] * 3.4;
        }
        if (on && turns[k]) { ramp = LIT; v -= 0.6; }
      }
      for (const r of rings) {
        const q = (r.away[k] - r.r) / r.wide;
        if (q > -8 && q < 3) v -= WAVE[((q + 8) * 32) | 0] * r.power * 3;
      }
      v = v < 0 ? 0 : v > TOP - 0.6 ? TOP - 0.6 : v;
      const i = v | 0;
      px[at[k]] = ramp[v - i > cut[k] ? i + 1 : i];
    }

    let changing = false;
    flights = 0;
    for (const p of plants) {
      let to = 0, lift = 0, push = 0;
      if (p.linked) {
        to = settled;
        for (const run of runs) {
          if (p.far < run.edge) to = run.on;
          lift += wave((p.far - run.edge) / run.wide) * run.power;
        }
      }
      const goes = p.bug?.goes;
      if (still) p.gone = goes === 'away' ? to : 0;
      else if (p.bug?.roams) p.gone = 1;
      else if (goes && to && p.open > 0.7 && p.gone < 1) p.gone = Math.min(1, p.gone + dt / (goes === 'away' ? 3.4 + 1.6 * p.seed : 1.6));
      else if (goes && !to && p.gone > 0) p.gone = Math.max(0, p.gone - dt / (goes === 'away' ? 1.6 : 0.9));
      if (p.gone > 0 && p.gone < 1) flights++;
      if (p.open !== to && !(p.gone > 0 && !to && !still)) {
        const step = dt * (still ? 2 + 3 * p.seed : 1.7);
        p.open = to ? Math.min(1, p.open + step) : Math.max(0, p.open - step);
        changing = true;
      }
      for (const r of rings) {
        const d = Math.hypot(p.x - r.x, p.z - r.z), h = wave((d - r.r) / r.wide) * r.power;
        lift += h;
        push += (h * (p.x - r.x)) / Math.max(d, 0.4);
      }
      const gust = still ? 0 : sin(p.windX - wx + ((sin(p.windZ + wz) * 220) | 0));
      const colors = plantColors(lift > 0.5 ? 1 : lift < -0.5 ? -1 : 0, p.haze, p.linked && p.open > 0.5 ? 1 : 0);
      if (p.fronds) {
        const lean = gust * p.size * 0.035 + push * p.size * 0.12;
        for (const f of p.fronds) for (let i = 0; i < f.length; i += 4) dot(p.sx + f[i] + Math.round(lean * f[i + 3] * f[i + 3]), p.y + f[i + 1], colors[f[i + 2]]);
        continue;
      }
      if (p.blades) {
        const lean = gust * 0.16 + push * 0.3, rise = Math.round(lift * 2), d = p.art.dots, tall = p.art.h;
        for (const b of p.blades) for (let i = 0; i < b.h + rise; i++) {
          const k = i / b.h;
          dot(p.sx + b.dx + Math.round((b.lean + lean * b.h) * k * k), p.y - i, colors[p.dim ? DIM : k > 0.7 ? BLADE : k > 0.35 ? MID : STEM]);
        }
        for (let i = 0; i < d.length; i += 3) {
          const k = -d[i + 1] / tall;
          dot(p.sx + d[i] + Math.round(lean * tall * k * k * 1.3), p.y + d[i + 1] - (k > 0.5 ? Math.max(0, rise) : 0), colors[d[i + 2]]);
        }
        continue;
      }
      const reach = p.size > 12 ? 2 : p.size > 5 ? 1.2 : 0;
      const bend = Math.round((gust * 0.8 + 0.25 * (still ? 0 : sin((t * 260 + p.seed * 4096) | 0))) * reach + push * p.size * 0.3);
      const stem = Math.max(1, p.stem + Math.round(lift * Math.min(p.size * 0.25, 4))), arc = bend + p.curve;
      if (p.size >= 3) for (let i = 0, was = p.sx; i < stem; i++) {
        const k = i / stem, x = p.sx + Math.round(arc * k * k), from = Math.min(x, was), to = Math.max(x, was);
        for (let s = from; s <= to; s++) {
          dot(s, p.y - i, colors[p.thick ? RIB : p.size > 9 ? SHADE : STEM]);
          if (p.thick) dot(s - 1, p.y - i, colors[k > 0.92 ? RIB : LEAFLET]);
        }
        was = x;
      }
      if (p.size > 9) for (const [turn, up, name] of p.thick ? (p.size > 13 ? TALL_LEAVES : LEAVES) : p.size > 15 ? LEAVES : SMALL_LEAVES) {
        const side = turn * p.side, leaf = ART[name][side > 0 ? 0 : 1], rise = Math.round(up * stem);
        const x = p.sx + Math.round(arc * up * up) + (side > 0 ? (leaf.w >> 1) + 1 : -((leaf.w - 1) >> 1) - 1);
        if (rise > 2) stamp(leaf.dots, x, p.y - rise, colors);
      }
      const x = p.sx + Math.round(arc), y = p.y - stem;
      if (p.art) stamp(p.art.dots, x, y, colors);
      if (p.bug) drawBug(p, x, y - (p.art ? p.art.h - 1 : 1) - Math.round(p.bug.size * 0.05), t, lift, still);
    }
    ctx.putImageData(image, 0, 0);
    canvas.classList.add('ready');
    if (!still || changing) wake();
  }
  let flights = 0;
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
    turn(on) {
      goal = on ? 1 : 0;
      // Past the limit, a press takes back the one before it, which has barely left the plant in front.
      if (runs.length === RUNS) runs.pop();
      else runs.push({ on: goal, gone: 0, edge: 0, wide: 1, power: 0 });
      wake();
    },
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
