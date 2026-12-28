// A pixel-art meadow under a low sun. Everything is drawn into a small canvas,
// one art pixel at a time, and scaled up without smoothing.
// A ripple is a ring growing over the ground. Flowers hop as it passes, and a
// "turn" ripple also changes their color for good.

const HORIZON = 0.53;   // share of the height that is sky
const LIFE = 6;         // seconds until a ripple has left the field
const MAX = 6;          // ripples alive at once
const NEAR = 1.6;       // distance of the bottom edge of the ground
const EYE = 1.5;        // camera height

const rgb = (hex) => (255 << 24) | (parseInt(hex.slice(4), 16) << 16) | (parseInt(hex.slice(2, 4), 16) << 8) | parseInt(hex.slice(0, 2), 16);
// Ground and light, from white to the deepest yellow. Neighbors are dithered.
const RAMP = ['ffffff', 'fffbe3', 'fff4c0', 'ffeb97', 'ffe06b'].map(rgb);
const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map((n) => (n + 0.5) / 16);

// o outline, p petal, q petal shade, c heart, d heart shade, s stem, l leaf
const PALE = { o: 'f6c945', p: 'ffffff', q: 'fff0b0', c: 'ffc414', d: 'eda100', s: 'dcae2c', l: 'efc850' };
const GOLD = { o: 'e59a00', p: 'ffcf24', q: 'ffb90a', c: 'ffffff', d: 'fff0b0', s: 'd09a14', l: 'e6b52e' };
for (const set of [PALE, GOLD]) for (const k in set) set[k] = rgb(set[k]);

// Left halves, mirrored around the last column. Largest first.
const HEADS = [
  ['......oo', '.....opp', '..oo.opp', '.oppoopp', '.opppoqp', '..oppqcc', 'ooooqccc', 'oppppccc', 'opppqccd', 'ooooqcdd', '..oppqdd', '.opppoqp', '.oppoopp', '..oo.opp', '......oo'],
  ['....oo', '.oo.op', '.opoop', '..opqc', 'oooqcc', 'oppqcd', 'ooopqd', '.opoop', '.oo.oo'],
  ['..oo', '.opp', 'oppc', 'oppd', '.oqp', '..oo'],
  ['.pp', 'ppc', 'qpd', '.oo'],
  ['.p', 'pc', '.o'],
  ['p', 'o'],
].map((rows) => rows.map((r) => r + [...r.slice(0, -1)].reverse().join('')));
const STEMS = [19, 12, 7, 4, 2, 0];
const LEAF = ['ll...', '.lll.', '..lll'];

function random(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const clamp = (v) => Math.max(0, Math.min(1, v));

export function createField(canvas) {
  const ctx = canvas.getContext('2d', { alpha: false });
  if (!ctx) return null; // the CSS gradient behind the canvas stands in

  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  let W = 0, H = 0, sky = 0, scale = 4, image, px, still, levels, flowers = [], tufts = [];
  let ripples = [], base = 0, goal = 0, frame = 0, last = 0, visible = true;
  const now = () => performance.now() / 1000;

  const depth = (y) => (NEAR * (H - sky)) / Math.max(y - sky, 0.5);
  const across = (x, z) => ((x - W / 2) * z * EYE) / (NEAR * (H - sky));
  const tone = (x, y, v) => {
    const at = Math.max(0, Math.min(RAMP.length - 1.001, v));
    const i = at | 0;
    return RAMP[i + (at - i > BAYER[(y & 3) * 4 + (x & 3)] ? 1 : 0)];
  };

  function resize() {
    const { width, height } = canvas.parentElement.getBoundingClientRect();
    if (!width || !height) return;
    scale = width < 600 ? 3 : width > 1900 ? 5 : 4;
    const w = Math.ceil(width / scale), h = Math.ceil(height / scale);
    if (w === W && h === H) return;
    W = canvas.width = w;
    H = canvas.height = h;
    canvas.style.width = `${W * scale}px`;
    canvas.style.height = `${H * scale}px`;
    sky = Math.round(H * HORIZON);
    image = ctx.createImageData(W, H);
    px = new Uint32Array(image.data.buffer);
    paint();
    plant();
    wake(true);
  }

  // The part that never moves: sun, mist and ground.
  function paint() {
    still = new Uint32Array(W * H).fill(RAMP[0]);
    levels = new Float32Array(H);
    const r = Math.min(W * 0.62, sky * 0.9);
    for (let y = 0; y < sky; y++) {
      const mist = clamp((sky - y) / (r * 0.34)); // the sun dissolves near the ground
      for (let x = 0; x < W; x++) {
        const d = Math.hypot(x - W / 2 + 0.5, y - sky);
        if (d < r) still[y * W + x] = tone(x, y, mist);
      }
    }
    for (let y = sky; y < H; y++) {
      const t = (y - sky) / (H - sky);
      levels[y] = 2.7 * Math.pow(clamp(t / 0.7), 0.8) * clamp((1 - t) / 0.2);
      for (let x = 0; x < W; x++) still[y * W + x] = tone(x, y, levels[y]);
    }
  }

  // Scatter in screen space with a wide minimum gap, and leave whole clearings
  // empty, so the meadow stays open.
  function plant() {
    const rand = random(11);
    const ground = H - sky;
    const pick = (t) => (t > 0.66 ? 0 : t > 0.4 ? 1 : t > 0.22 ? 2 : t > 0.115 ? 3 : t > 0.05 ? 4 : 5);
    flowers = [];
    const clearing = (x, z) => Math.sin(x * 1.15 + 0.6) + Math.sin(z * 0.8 + x * 0.5 + 2.1) < -0.35;
    for (let tries = 0; tries < 900; tries++) {
      const t = 0.02 + 0.95 * Math.pow(rand(), 1.25);
      const kind = pick(t);
      const x = Math.round(rand() * W), y = Math.round(sky + t * ground);
      const w = HEADS[kind][0].length;
      const gap = w * 2.1 + 7;
      const z = depth(y);
      if (clearing(across(x, z), z)) continue;
      if (flowers.some((f) => Math.hypot(f.x - x, (f.y - y) * 1.5) < Math.max(gap, f.gap))) continue;
      flowers.push({ x, y, z, kind, gap, wx: across(x, z), seed: rand(), stem: Math.round(STEMS[kind] * (0.55 + rand() * 0.8)), side: rand() < 0.5 ? -1 : 1 });
    }
    flowers.sort((a, b) => a.y - b.y);
    tufts = [];
    for (let i = 0; i < (W * ground) / 420; i++) {
      const t = 0.12 + 0.76 * rand();
      tufts.push({ x: Math.round(rand() * W), y: Math.round(sky + t * ground), h: 1 + Math.round(t * 3) });
    }
  }

  const dot = (x, y, c) => { if (x >= 0 && x < W && y >= 0 && y < H) px[y * W + x] = c; };

  function draw(ms) {
    frame = 0;
    if (ms - last < 32) return wake(); // about 30 frames a second suits the art
    last = ms;
    const t = now();
    while (ripples.length && t - ripples[0].start > LIFE) {
      const done = ripples.shift();
      if (done.target >= 0) base = done.target;
    }
    if (calm.matches && base !== goal) { // no movement: flowers change in place, a few at a time
      base += Math.sign(goal - base) * Math.min(0.12, Math.abs(goal - base));
    }
    const rings = ripples.map((r) => {
      const age = t - r.start, radius = 2.6 * age + 1.9 * age * age;
      return { ...r, radius, width: 0.34 + radius * 0.1, power: Math.exp(-age * 0.42) };
    });

    px.set(still);
    if (rings.length) {
      for (let y = sky + 1; y < H; y++) {
        const z = depth(y);
        for (let x = 0; x < W; x++) {
          const wx = across(x, z);
          let v = 0;
          for (const r of rings) {
            const gap = (Math.hypot(wx - r.x, z - r.z) - r.radius) / r.width;
            if (gap > 3 || gap < -5) continue;
            v += (Math.exp(-(gap + 1.7) * (gap + 1.7)) * 1.5 - Math.exp(-gap * gap) * 2.4) * r.power; // bright crest, deeper trough
          }
          if (v) px[y * W + x] = tone(x, y, levels[y] + v * Math.min(1, levels[y]));
        }
      }
    }
    for (const g of tufts) {
      const c = RAMP[4];
      for (let i = 0; i < g.h; i++) { dot(g.x - 1 - (i >> 1), g.y - i, c); dot(g.x + 1 + (i >> 1), g.y - i, c); }
      dot(g.x, g.y, c);
    }

    for (const f of flowers) {
      let turned = f.seed < base, hop = 0, lean = 0;
      for (const r of rings) {
        const dx = f.wx - r.x, dist = Math.hypot(dx, f.z - r.z);
        const gap = (dist - r.radius) / r.width;
        const ring = Math.exp(-gap * gap) * r.power;
        hop += ring;
        lean += (ring * dx) / Math.max(dist, 0.3);
        if (r.target >= 0 && gap + (f.seed - 0.5) * 0.8 < 0) turned = r.target === 1;
      }
      const c = turned ? GOLD : PALE;
      const head = HEADS[f.kind];
      const size = head.length;
      const wind = calm.matches ? 0 : Math.sin(t * 0.9 + f.wx * 0.9 + f.z * 0.5) * 0.9 + Math.sin(t * 2.1 + f.seed * 30) * 0.35;
      const bend = f.kind > 3 ? 0 : Math.round(wind * (f.kind < 2 ? 1 : 0.7) + lean * size * 0.35);
      const stem = f.stem + Math.round(Math.min(hop, 1.2) * size * 0.55);
      for (let i = 0; i < stem; i++) {
        const k = i / stem, sx = f.x + Math.round(bend * k * k);
        dot(sx, f.y - i, c.s);
      }
      if (f.kind < 2) {
        const at = f.y - Math.round(stem * 0.3);
        LEAF.forEach((row, ry) => [...row].forEach((ch, rx) => {
          if (ch === 'l' && (f.kind === 0 || rx > 1)) dot(f.x + f.side * (5 - rx), at - 2 + ry, c.l);
        }));
      }
      const left = f.x + bend - (head[0].length >> 1), top = f.y - stem - size + (size >> 2);
      for (let y = 0; y < size; y++) for (let x = 0; x < head[y].length; x++) {
        const ch = head[y][x];
        if (ch !== '.') dot(left + x, top + y, c[ch]);
      }
    }
    ctx.putImageData(image, 0, 0);
    canvas.classList.add('ready');
    if (!calm.matches || base !== goal) wake();
  }
  function wake(fresh) {
    if (fresh) last = 0;
    if (!frame && visible) frame = requestAnimationFrame(draw);
  }

  function ripple(x, z, target) {
    if (calm.matches) return wake();
    if (ripples.length === MAX) {
      // Drop the oldest touch first, so a color change is never cut short.
      const i = ripples.findIndex((r) => r.target < 0);
      const [gone] = ripples.splice(Math.max(i, 0), 1);
      if (gone.target >= 0) base = gone.target;
    }
    ripples.push({ x, z, target, start: now() });
    wake();
  }

  resize();
  new ResizeObserver(resize).observe(canvas.parentElement);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; wake(); }).observe(canvas);
  calm.addEventListener('change', () => { ripples = []; base = goal; wake(); });

  return {
    turn(on) { goal = on ? 1 : 0; ripple(0, 3.6, goal); },
    touch(clientX, clientY) {
      const b = canvas.getBoundingClientRect();
      const x = (clientX - b.left) / scale, y = (clientY - b.top) / scale;
      if (y < sky + 3) return; // the sky
      const z = depth(y);
      ripple(across(x, z), z, -1);
    },
  };
}
