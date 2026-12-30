// Butterflies. Each wing is a flat shape hinged at the body, with its pattern worked out from the
// distance to its edge and veins, so one drawing gives every size, heading and beat of the wings.
// Shapes are half a butterfly seen from above with its head up: x out from the body, y toward the tail.
const KINDS = {
  // Bright above and brown below, so opening the wings changes its color.
  morpho: {
    fore: [[0.02, -0.2], [0.24, -0.45], [0.5, -0.66], [0.76, -0.77], [0.95, -0.73], [1, -0.6], [0.94, -0.42], [0.87, -0.24], [0.83, -0.06], [0.74, 0.06], [0.45, 0.06], [0.03, 0.02]],
    hind: [[0.03, -0.08], [0.4, -0.02], [0.72, 0.02], [0.83, 0.16], [0.84, 0.36], [0.76, 0.56], [0.62, 0.7], [0.46, 0.78], [0.33, 0.74], [0.2, 0.58], [0.08, 0.34], [0.03, 0.14]],
    margins: { fore: [2.6, 9.2], hind: [2.4, 8.4] }, // the points between which the edge is the outer one
    veins: {
      fore: [[[0.05, -0.1], [0.45, -0.42], [0.93, -0.66]], [[0.45, -0.36], [0.93, -0.46]], [[0.42, -0.26], [0.86, -0.22]], [[0.3, -0.12], [0.8, -0.02]]],
      hind: [[[0.05, 0.02], [0.4, 0.14], [0.82, 0.22]], [[0.38, 0.2], [0.8, 0.46]], [[0.32, 0.24], [0.62, 0.68]], [[0.24, 0.24], [0.36, 0.72]]],
    },
    eyes: { fore: [[0.72, -0.44, 0.075], [0.66, -0.12, 0.1]], hind: [[0.6, 0.16, 0.12], [0.62, 0.42, 0.085], [0.44, 0.56, 0.1]] },
    dots: [[0.86, -0.62, 0.035], [0.9, -0.5, 0.03], [0.85, -0.36, 0.028]],
    above({ wing, edge, vein, far, u, v, px, light, dots }) {
      const band = wing === 'fore' ? 0.066 + 0.138 * Math.max(0, -v - 0.1) + 0.03 : 0.096;
      if (px < 0.05 && wing === 'fore' && dots.some(([x, y, r]) => Math.hypot(u - x, v - y) < Math.max(r, px * 0.7))) return 'w';
      if (edge < Math.max(px * 0.95, band)) return 'e';
      if (px < 0.05 && vein < px * 0.5 && far > 0.3) return far > 0.66 ? 'd' : 'b';
      if (edge < band + Math.max(px, 0.07)) return 'd';
      const sheen = Math.abs(far - 0.56 - light * 0.05) + 0.05 * Math.sin(Math.atan2(v, u) * 5 + 1);
      return sheen < 0.09 ? 'a' : sheen < 0.2 ? 'b' : 'c';
    },
    below({ edge, vein, far, u, v, px, eyes }) {
      if (px < 0.075) for (const [x, y, r] of eyes) {
        const d = Math.hypot(u - x, v - y);
        if (d < Math.max(px * 0.62, r * 0.42)) return 'j';
        if (d < Math.max(px * 1.55, r * 1.15)) return 'i';
      }
      const waved = edge + 0.02 * Math.sin(u * 22 + v * 17);
      if (edge < px * 0.9) return 'h';
      if ((waved > 0.09 && waved < 0.09 + Math.max(px * 0.9, 0.045)) || (px < 0.05 && Math.abs(far - 0.42 - 0.03 * Math.sin(v * 14)) < 0.035)) return 'f';
      return (px < 0.05 && vein < px * 0.5) || far < 0.4 || waved < 0.09 ? 'h' : 'g';
    },
  },
  // Striped, with a tail on each hind wing. It looks much the same from both sides.
  swallowtail: {
    fore: [[0.02, -0.2], [0.28, -0.47], [0.56, -0.7], [0.84, -0.86], [0.97, -0.84], [0.98, -0.7], [0.9, -0.48], [0.8, -0.24], [0.7, -0.04], [0.56, 0.05], [0.3, 0.05], [0.03, 0.02]],
    hind: [[0.03, -0.06], [0.34, -0.02], [0.56, 0.06], [0.66, 0.2], [0.66, 0.36], [0.58, 0.5], [0.56, 0.62], [0.6, 0.82], [0.57, 1], [0.48, 0.98], [0.46, 0.8], [0.4, 0.66], [0.26, 0.62], [0.12, 0.42], [0.03, 0.16]],
    margins: { fore: [2.6, 9.2], hind: [2.6, 13.2] },
    veins: {
      fore: [[[0.05, -0.1], [0.45, -0.42], [0.95, -0.76]], [[0.45, -0.36], [0.92, -0.54]], [[0.42, -0.26], [0.82, -0.3]], [[0.3, -0.12], [0.72, -0.08]]],
      hind: [[[0.05, 0.02], [0.36, 0.14], [0.65, 0.24]], [[0.34, 0.2], [0.6, 0.46]], [[0.3, 0.24], [0.44, 0.62]], [[0.2, 0.24], [0.26, 0.6]]],
    },
    bars: [[[0.3, -0.5], [0.26, -0.2]], [[0.46, -0.64], [0.42, -0.36]], [[0.6, -0.74], [0.57, -0.5]]],
    above({ wing, edge, vein, far, u, v, px, light, bars, under }) {
      if (wing === 'hind' && px < 0.09 && Math.hypot(u - 0.33, v - 0.54) < Math.max(0.07, px * 0.75)) return 'j';
      if (wing === 'hind' && v > 0.66) return 'e';
      if (edge < (wing === 'fore' ? 0.17 : 0.2)) return px < 0.07 && edge > Math.max(px * 0.9, 0.035) && edge < Math.max(px * 1.9, 0.09) && vein > Math.max(px * 0.55, 0.03) ? 'b' : 'e';
      if (wing === 'fore' && (far < 0.2 || bars.some((b) => toPath(u, v, b) < Math.max(px * 0.5, 0.035)))) return 'e';
      if (px < 0.05 && vein < px * 0.5) return under ? 'c' : 'e';
      if (under) return far < 0.45 ? 'b' : 'a';
      return far < 0.36 ? 'c' : far > 0.5 + light * 0.05 ? 'a' : 'b';
    },
  },
  // Small and pale, with dark tips.
  white: {
    fore: [[0.02, -0.18], [0.26, -0.44], [0.54, -0.64], [0.8, -0.72], [0.94, -0.62], [0.93, -0.44], [0.84, -0.22], [0.74, -0.02], [0.58, 0.06], [0.3, 0.05], [0.03, 0.02]],
    hind: [[0.03, -0.08], [0.36, -0.02], [0.62, 0.04], [0.74, 0.2], [0.72, 0.42], [0.58, 0.6], [0.4, 0.66], [0.22, 0.54], [0.08, 0.32], [0.03, 0.12]],
    margins: { fore: [2.6, 8.2], hind: [2.4, 7.4] },
    veins: { fore: [[[0.05, -0.1], [0.45, -0.38], [0.9, -0.52]], [[0.4, -0.26], [0.8, -0.16]]], hind: [[[0.05, 0.04], [0.7, 0.3]], [[0.2, 0.18], [0.42, 0.62]]] },
    above({ wing, edge, vein, far, u, v, px, under }) {
      if (!under && wing === 'fore' && (edge < 0.44 * Math.max(0, -v - 0.12) * 1 + 0.01 || (px < 0.08 && Math.hypot(u - 0.62, v + 0.3) < Math.max(0.07, px * 0.7)))) return 'e';
      if (edge < px * 0.9 || (px < 0.05 && vein < px * 0.5)) return 'c';
      return far < 0.3 ? (under ? 'c' : 'b') : under ? 'b' : 'a';
    },
  },
};
// Color keys: a b c d the bright side from light to dark, e its border, w its dots,
// f g h the brown side, i j the eyes on it, k l the body.
export const INKS = [...'abcdewfghijkl'];

const toSegment = (x, y, [a, b], [c, d]) => {
  const vx = c - a, vy = d - b, t = Math.max(0, Math.min(1, ((x - a) * vx + (y - b) * vy) / (vx * vx + vy * vy || 1)));
  return Math.hypot(x - a - t * vx, y - b - t * vy);
};
const toPath = (x, y, points) => {
  let near = 9;
  for (let i = 0; i + 1 < points.length; i++) near = Math.min(near, toSegment(x, y, points[i], points[i + 1]));
  return near;
};
const inside = (shape, x, y) => {
  let yes = false;
  for (let i = 0, j = shape.length - 1; i < shape.length; j = i++) {
    const [a, b] = shape[i], [c, d] = shape[j];
    if ((b > y) !== (d > y) && x < ((c - a) * (y - b)) / (d - b) + a) yes = !yes;
  }
  return yes;
};
const BENDS = 5; // points along the curve from one corner of a shape to the next
const rounded = (points) => points.flatMap((_, i) => {
  const [a, b, c, d] = [-1, 0, 1, 2].map((k) => points[(i + k + points.length) % points.length]);
  return Array.from({ length: BENDS }, (__, k) => {
    const t = k / BENDS;
    return [0, 1].map((n) => 0.5 * (2 * b[n] + (c[n] - a[n]) * t + (2 * a[n] - 5 * b[n] + 4 * c[n] - d[n]) * t * t + (3 * b[n] - a[n] - 3 * c[n] + d[n]) * t ** 3));
  });
});

// Each wing measured once on a fine grid: whether a point is on it, and how far it is from the edge and a vein.
const CELL = 1 / 56, ACROSS = 60, DOWN = 120, UP = 56;
const measured = {};
function measure(kind, wing) {
  return measured[kind + wing] ??= (() => {
    const { [wing]: corners, margins, veins } = KINDS[kind], shape = rounded(corners);
    const margin = shape.slice(...margins[wing].map((n) => Math.round(n * BENDS)));
    const on = new Uint8Array(ACROSS * DOWN), edge = new Float32Array(ACROSS * DOWN), vein = new Float32Array(ACROSS * DOWN);
    for (let i = 0; i < on.length; i++) {
      const u = (i % ACROSS) * CELL, v = (((i / ACROSS) | 0) - UP) * CELL;
      if (!inside(shape, u, v)) continue;
      on[i] = 1;
      edge[i] = toPath(u, v, margin);
      vein[i] = Math.min(...veins[wing].map((l) => toPath(u, v, l)));
    }
    return { on, edge, vein };
  })();
}
const cell = (u, v) => {
  const x = Math.round(u / CELL), y = Math.round(v / CELL) + UP;
  return x < 0 || x >= ACROSS || y < 0 || y >= DOWN ? -1 : y * ACROSS + x;
};

const RAD = Math.PI / 180;
// Draws one butterfly. fold: the wings from flat (0) to shut above the back (90). turn: heading, 0 is up the
// screen. tip: height of the view, 90 is from straight above. pitch: head raised. swing: fore wings drawn back.
// size: art pixels across the open wings. Dots are measured from the point where the legs hold on.
function draw(kind, { fold, turn, tip, pitch = 0, swing = 0, tuck = 0 }, size) {
  const span = size / 1.96, px = 1 / span, box = Math.ceil(size * 0.75) + 6, wide = box * 2 + 1;
  const grid = new Array(wide * wide).fill('');
  const [ct, st, ch, sh, cp, sp] = [turn, tip, pitch].flatMap((a) => [Math.cos(a * RAD), Math.sin(a * RAD)]);
  const project = (x, y, z) => {
    const back = y * cp + z * sp, up = z * cp - y * sp;
    return [(x * ct - back * st) * span, ((x * st + back * ct) * sh - up * ch) * span];
  };
  const put = (x, y, ink) => { if (Math.abs(x) <= box && Math.abs(y) <= box) grid[(y + box) * wide + x + box] = ink; };
  const at = (x, y) => (Math.abs(x) <= box && Math.abs(y) <= box ? grid[(y + box) * wide + x + box] : '');

  function wing(side, name) {
    const [ox, oy] = project(side * 0.02, 0, 0), [ax, ay] = project(side * (0.02 + Math.cos(fold * RAD)), 0, Math.sin(fold * RAD)), [bx, by] = project(side * 0.02, 1, 0);
    const ux = ax - ox, uy = ay - oy, vx = bx - ox, vy = by - oy, area = ux * vy - uy * vx, under = area * side < 0;
    if (Math.abs(area) < 1e-3) return { under, paint() {} }; // seen edge on
    const drawn = (name === 'fore' ? swing : tuck) * RAD, cd = Math.cos(drawn), sd = Math.sin(drawn), { on, edge, vein } = measure(kind, name);
    const place = (x, y) => {
      const u = ((x - ox) * vy - (y - oy) * vx) / area, v = (ux * (y - oy) - uy * (x - ox)) / area;
      return [u * cd + v * sd, v * cd - u * sd];
    };
    const look = KINDS[kind], pattern = (under && look.below) || look.above, coarse = px * (Math.abs(area) < span * span * 0.5 ? 1.35 : 1);
    return { under, paint() {
      for (let y = -box; y <= box; y++) for (let x = -box; x <= box; x++) {
        const [a, b] = place(x, y);
        if (a < -0.1 || a > 1.1 || b < -1 || b > 1.15) continue;
        let hits = 0;
        for (let k = 0; k < 9; k++) if (on[cell(...place(x + ((k % 3) - 1) / 3, y + (((k / 3) | 0) - 1) / 3))]) hits++;
        if (hits < 5) continue;
        const [u, v] = place(x, y), i = cell(u, v);
        put(x, y, pattern({ wing: name, under, u, v, edge: edge[i] ?? 0, vein: vein[i] ?? 0, far: Math.hypot(u, v), px: coarse, light: -side, dots: look.dots, bars: look.bars, eyes: look.eyes?.[name] }));
      }
    } };
  }
  function body() {
    const [ax, ay] = project(0, -0.26, 0.02), [bx, by] = project(0, 0.4, -0.02), steps = Math.ceil(Math.hypot(bx - ax, by - ay) * 2);
    const fat = span > 17 ? 1.6 : span > 11 ? 1.05 : 0.6;
    for (let k = 0; k <= steps; k++) {
      const t = k / steps, x = ax + (bx - ax) * t, y = ay + (by - ay) * t, r = fat * (t < 0.14 ? 0.85 : t < 0.42 ? 1.15 : 1 - 0.78 * (t - 0.42));
      for (let j = -3; j <= 3; j++) for (let i = -3; i <= 3; i++) {
        const X = Math.round(x + i), Y = Math.round(y + j);
        if (Math.hypot(X - x, Y - y) <= r) put(X, Y, X - x + Y - y < -r * 0.35 && span > 11 ? 'l' : 'k');
      }
    }
    if (span > 8) for (const side of [-1, 1]) {
      const [a, b, c] = [project(side * 0.03, -0.3, 0.03), project(side * 0.12, -0.46, 0.09), project(side * 0.2, -0.62, 0.12)];
      for (let k = 0; k <= 20; k++) {
        const t = k / 20, [x, y] = [0, 1].map((n) => Math.round((1 - t) ** 2 * a[n] + 2 * t * (1 - t) * b[n] + t * t * c[n]));
        if (!at(x, y)) put(x, y, 'k');
      }
    }
  }
  // A wing that shows its upper side is behind the body, and one that shows its underside is in front of it.
  const sides = [-1, 1].map((side) => [wing(side, 'hind'), wing(side, 'fore')]);
  for (const [hind, fore] of sides) if (!fore.under) { hind.paint(); fore.paint(); }
  body();
  for (const [hind, fore] of sides) if (fore.under) { fore.paint(); hind.paint(); }

  const dots = [];
  for (let y = -box; y <= box; y++) for (let x = -box; x <= box; x++) {
    let ink = at(x, y);
    const near = [at(x + 1, y), at(x - 1, y), at(x, y + 1), at(x, y - 1)], full = near.filter(Boolean);
    if (!ink && full.length === 4) ink = full[0]; // a pinhole
    if (!ink || (full.length < 2 && ink !== 'k' && !near.includes('k'))) continue; // a lone speck
    dots.push(x, y, INKS.indexOf(ink));
  }
  return Int16Array.from(dots);
}

const between = (a, b, t) => Object.fromEntries(Object.keys(a).map((k) => [k, a[k] + (b[k] - a[k]) * t]));
// Two ways to sit, each from wings shut to wings open. The body turns to face the light as they open.
const SITS = [
  [{ fold: 89, turn: 62, tip: 14, swing: 42, tuck: 6, pitch: 38 }, { fold: 12, turn: 18, tip: 62, swing: 0, tuck: 0, pitch: 0 }],
  [{ fold: 89, turn: 74, tip: 12, swing: 40, tuck: 6, pitch: 26 }, { fold: 8, turn: -8, tip: 72, swing: 0, tuck: 0, pitch: 0 }],
];
const OPENING = [0, 0.18, 0.38, 0.62, 0.85, 1];
export const OPEN = OPENING.length - 1;
// A beat of the wings in the air, top to bottom, on three headings: across, slanting away and away.
const FOLDS = [80, 58, 32, 6, -18, -38];
export const BEATS = FOLDS.length;
const HEADINGS = [{ turn: 96, tip: 40 }, { turn: 52, tip: 42 }, { turn: 12, tip: 40 }];

// Too small for a pattern: [size, wings shut, half open, open].
const SPECKS = [
  [7, '.gf.\nghgk\nhhk.\n.h..', '.e...\nebgk.\ndbhk.\n.dh..', 'e....e.\nebc.cbe\n.cbkbc.\n.ed.de.'],
  [5, '.g.\nghk\nhh.', 'e..\nbgk\ndh.', 'b...b\ncbkbc\n.d.d.'],
  [3.4, 'g.\nhk', 'bg\ndk', 'b.b\n.c.'],
  [2.4, 'g\nh', 'b\ng', 'bb'],
  [0, 'g', 'b', 'b'],
].map(([size, ...frames]) => [size, frames.map((text) => {
  const rows = text.split('\n');
  return Int16Array.from(rows.flatMap((row, y) => [...row].flatMap((ink, x) => (ink === '.' ? [] : [x - (row.length >> 1), y - (rows.length >> 1), INKS.indexOf(ink)]))));
})]);
const speck = (size, stage) => SPECKS.find(([s]) => size >= s - 0.6)[1][stage];

const SIZES = [8, 10, 12, 14, 17, 20, 24, 28, 34, 40, 48, 56, 64];
const drawings = new Map();
function keep(size, name, make) {
  const near = SIZES.reduce((best, s) => (Math.abs(s - size) < Math.abs(best - size) ? s : best)), key = `${near} ${name}`;
  if (!drawings.has(key)) drawings.set(key, make(near));
  return drawings.get(key);
}
export const sitting = (kind, size, way, frame) => (size < 7.6 ? speck(size, frame < 1 ? 0 : frame < 4 ? 1 : 2)
  : keep(size, `${kind} ${way} ${frame}`, (s) => draw(kind, between(...SITS[way], OPENING[frame]), s)));
export const flying = (kind, size, heading, beat) => (size < 7.6 ? speck(size, beat < 1 ? 0 : beat < 2 ? 1 : 2)
  : keep(size, `${kind} fly ${heading} ${beat}`, (s) => draw(kind, { ...HEADINGS[heading], fold: FOLDS[beat], pitch: 14, swing: 6 }, s)));
