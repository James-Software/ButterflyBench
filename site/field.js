// An endless field of flowers, drawn as instanced sprites in WebGL2.
// A ripple is a ring that grows over the ground. Flowers lift as it passes,
// and a "turn" ripple also changes their color for good.

const MAX = 6;          // ripples alive at once
const LIFE = 7;         // seconds until a ripple has crossed the whole field
const EYE = 1.55;       // camera height
const NEAR = 1.7;
const FAR = 70;
const HORIZON = -0.02;  // clip-space y of the horizon

const VERT = `#version 300 es
precision highp float;
layout(location=0) in vec2 corner;
layout(location=1) in vec4 flower;   // x, z, size, seed
uniform float time, aspect, focal, still, base;
uniform vec4 ripples[${MAX}];        // x, z, age, target (-1 keeps the color)
out vec2 uv;
out float turned, fog, light;

void main() {
  float x = flower.x, z = flower.y, size = flower.z, seed = flower.w;
  float lift = 0., lean = 0.;
  turned = base;
  for (int i = 0; i < ${MAX}; i++) {
    vec4 r = ripples[i];
    if (r.z < 0.) continue;
    vec2 away = vec2(x, z) - r.xy;
    float dist = length(away);
    float radius = 3.2 * r.z + 1.7 * r.z * r.z;
    float width = .42 + radius * .09;
    float gap = dist - radius;
    float ring = exp(-gap * gap / (width * width)) * exp(-r.z * .32);
    lift += ring * .34;
    lean += ring * .5 * away.x / max(dist, .3);
    if (r.w >= 0.) turned = mix(turned, r.w, smoothstep(width * .7, -width * .7, gap + (seed - .5) * width));
  }
  float wind = sin(time * .7 + x * .55 + z * .35) * .05 + sin(time * 1.5 + seed * 40.) * .018;
  lift *= still; lean *= still; wind *= still;

  float up = corner.y;               // 0 at the root, 1 at the top
  float wx = x + (corner.x * .5 + (wind + lean) * up * up) * size;
  float wy = up * size * (1. + lift) - ${EYE.toFixed(2)};
  gl_Position = vec4(wx * focal / aspect, wy * focal + ${HORIZON.toFixed(2)} * z, 0., z);

  float cell = floor(seed * 4.);
  uv = vec2((cell + corner.x * .5 + .5) / 4., 1. - up);
  fog = 1. - exp(-pow(z / 21., 1.5));
  light = .94 + .06 * fract(seed * 91.7) + lift * .1;
}`;

const FRAG = `#version 300 es
precision highp float;
in vec2 uv;
in float turned, fog, light;
uniform sampler2D sprite;
out vec4 color;
void main() {
  vec4 t = texture(sprite, uv);      // r: petal shade, g: heart, a: cover
  if (t.a < .004) discard;
  vec3 s = t.rgb / t.a;
  vec3 pale = mix(vec3(.97, .85, .47), vec3(1., .998, .97), s.r);
  vec3 gold = mix(vec3(.95, .66, .02), vec3(1., .84, .16), s.r);
  vec3 petal = mix(pale, gold, turned);
  vec3 heart = mix(vec3(1., .76, .05), vec3(1., .985, .90), turned);
  vec3 stem = mix(vec3(.93, .80, .36), vec3(.88, .68, .12), turned);
  vec3 c = mix(petal, heart * mix(vec3(.98, .87, .58), vec3(1.), s.r), s.g);
  c = mix(c, stem, s.b) * light;
  c = mix(c, vec3(1.), fog);
  float a = t.a * (1. - fog * .75);
  color = vec4(c * a, a);
}`;

// Four flowers, painted once. Channels are masks, not colors (see FRAG).
function paintSprites() {
  const S = 256, H = 512;
  const c = document.createElement('canvas');
  c.width = S * 4; c.height = H;
  const g = c.getContext('2d');
  const mask = (shade, heart, stem) => `rgb(${shade * 255} ${heart * 255} ${stem * 255})`;
  const petals = [13, 11, 15, 12], tilt = [0.62, 0.8, 0.5, 0.7], turn = [0.1, -0.18, 0.05, 0.22];
  for (let i = 0; i < 4; i++) {
    const cx = S * i + S / 2, cy = 92, n = petals[i];
    g.save();
    g.lineCap = 'round';
    g.strokeStyle = mask(0, 0, 1);
    g.lineWidth = 5;
    g.beginPath();
    g.moveTo(cx, H);
    g.quadraticCurveTo(cx + (i % 2 ? 22 : -22), 330, cx, cy);
    g.stroke();
    g.translate(cx, cy);
    g.rotate(turn[i]);
    g.scale(1, tilt[i]);
    for (let layer = 0; layer < 2; layer++) {
      for (let k = 0; k < n; k++) {
        g.save();
        g.rotate(((k + layer * 0.5) / n) * Math.PI * 2 + Math.sin(k * 7.3 + i) * 0.07);
        const len = 74 - layer * 7 + Math.sin(k * 3.1 + i * 2) * 5;
        const shade = g.createLinearGradient(0, 0, 0, -len);
        const lo = layer ? 0.35 : 0.12, hi = layer ? 1 : 0.72;
        shade.addColorStop(0, mask(lo, 0, 0));
        shade.addColorStop(0.55, mask((lo + hi) / 2 + 0.12, 0, 0));
        shade.addColorStop(1, mask(hi, 0, 0));
        g.fillStyle = shade;
        const w = (Math.PI * 74) / n * 0.74;
        g.beginPath();
        g.moveTo(0, 0);
        g.bezierCurveTo(-w * 0.7, -len * 0.35, -w, -len, 0, -len);
        g.bezierCurveTo(w, -len, w * 0.7, -len * 0.35, 0, 0);
        g.fill();
        g.restore();
      }
    }
    const heart = g.createRadialGradient(-5, -8, 2, 0, 0, 23);
    heart.addColorStop(0, mask(1, 1, 0));
    heart.addColorStop(1, mask(0.15, 1, 0));
    g.fillStyle = heart;
    g.beginPath();
    g.arc(0, 0, 22, 0, Math.PI * 2);
    g.fill();
    g.restore();
  }
  return c;
}

function random(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function createField(canvas) {
  const gl = canvas.getContext('webgl2', { alpha: true, antialias: false, premultipliedAlpha: true });
  if (!gl) return null; // the CSS gradient behind the canvas stands in

  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  const focal = 1.75;
  let program, at, buffer, count = 0, aspect = 1, ripples = [], base = 0, frame = 0, visible = true, goal = 0;
  const now = () => performance.now() / 1000;

  function setup() {
    const compile = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, VERT));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(program);
    gl.useProgram(program);
    at = Object.fromEntries(['time', 'aspect', 'focal', 'still', 'base', 'ripples'].map((n) => [n, gl.getUniformLocation(program, n)]));

    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, 0, 1, 0, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(1, 1);

    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, paintSprites());
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  // Back to front, so nearer flowers cover farther ones without a depth buffer.
  function plant() {
    const rand = random(7);
    count = Math.round(Math.min(9000, 1500 + 2900 * aspect));
    const list = [];
    for (let i = 0; i < count; i++) {
      const z = NEAR * Math.pow(FAR / NEAR, Math.pow(rand(), 0.8));
      const x = (rand() * 2 - 1) * (z * aspect / focal + 0.8);
      list.push([x, z, 0.5 + rand() * 0.5, rand()]);
    }
    list.sort((a, b) => b[1] - a[1]);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(list.flat()), gl.STATIC_DRAW);
  }

  function resize() {
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    gl.viewport(0, 0, canvas.width, canvas.height);
    const next = width / height;
    if (Math.abs(next - aspect) > 0.01 || !count) { aspect = next; plant(); }
    wake();
  }

  function draw() {
    frame = 0;
    const t = now();
    while (ripples.length && t - ripples[0].start > LIFE) {
      const done = ripples.shift();
      if (done.target >= 0) base = done.target;
    }
    let fading = false;
    if (calm.matches && base !== goal) { // no movement: the whole field changes color together
      base += Math.sign(goal - base) * Math.min(0.06, Math.abs(goal - base));
      fading = base !== goal;
    }
    const data = new Float32Array(MAX * 4).fill(-1);
    ripples.forEach((r, i) => data.set([r.x, r.z, t - r.start, r.target], i * 4));
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform1f(at.time, t % 3600);
    gl.uniform1f(at.aspect, aspect);
    gl.uniform1f(at.focal, focal);
    gl.uniform1f(at.still, calm.matches ? 0 : 1);
    gl.uniform1f(at.base, base);
    gl.uniform4fv(at.ripples, data);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
    canvas.classList.add('ready');
    if (!calm.matches || fading) wake();
  }
  function wake() {
    if (!frame && visible && !gl.isContextLost()) frame = requestAnimationFrame(draw);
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

  setup();
  resize();
  new ResizeObserver(resize).observe(canvas);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; wake(); }).observe(canvas);
  calm.addEventListener('change', () => { ripples = []; base = goal; wake(); });
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); canvas.classList.remove('ready'); });
  canvas.addEventListener('webglcontextrestored', () => { count = 0; setup(); resize(); });

  return {
    turn(on) { goal = on ? 1 : 0; ripple(0, 4.2, goal); },
    touch(clientX, clientY) {
      const b = canvas.getBoundingClientRect();
      const nx = ((clientX - b.left) / b.width) * 2 - 1;
      const ny = 1 - ((clientY - b.top) / b.height) * 2;
      const below = HORIZON - ny;
      if (below < 0.06) return; // the sky
      const z = ((EYE - 0.45) * focal) / below;
      ripple((nx * aspect * z) / focal, z, -1);
    },
  };
}
