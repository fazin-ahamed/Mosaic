// The memory plan as a block of tiles seen from above. Twelve rows of ten.
// With a GPU, the left half is its memory and the right half is RAM.
// Taller tiles are in use. Each half is exactly one budget.
import { html, useEffect, useRef, still } from "./lib.js";

const ROWS = 12;
const COLS = 10;
// [height, top, left face, right face]
const KINDS = {
  dark: {
    gpu: [17, 0x82b1ff, 0x2c5fe0, 0x4c82f5],
    ram: [17, 0x6fe3dc, 0x12808f, 0x26a9b2],
    ctx: [26, 0xffe08f, 0xc08a1c, 0xe9b43c],
    over: [31, 0xffa48f, 0xb13b25, 0xe45f45],
    free: [2.5, 0x2b3a68, 0x17213f, 0x1f2c52],
  },
  light: {
    gpu: [17, 0x7ea8ff, 0x2450cf, 0x3f72ec],
    ram: [17, 0x63d3cd, 0x0e7887, 0x1f9aa5],
    ctx: [26, 0xffd873, 0xb9800f, 0xdea52a],
    over: [31, 0xff937b, 0xb0351f, 0xdf5438],
    free: [2.5, 0xe4e9f6, 0xb9c4e0, 0xcdd6ec],
  },
};

export function layout(banks) {
  const gpu = banks.find((b) => b.kind === "gpu");
  const ram = banks.find((b) => b.kind === "ram");
  const size = gpu ? 60 : 120;
  const fill = (bank, kind) => {
    const unit = (n) => (n / Math.max(bank.budget, 1)) * size;
    const used = Math.min(size, Math.max(1, Math.round(unit(bank.need))));
    const context = bank.context ? Math.max(1, Math.round(unit(bank.context))) : 0;
    const over = bank.over ? Math.max(4, Math.min(size, Math.round(unit(bank.need - bank.budget)))) : 0;
    return Array.from({ length: size }, (_, i) =>
      i >= used ? "free" : i >= used - over ? "over" : i >= used - context ? "ctx" : kind,
    );
  };
  const slots = [...(gpu ? fill(gpu, "gpu") : []), ...fill(ram, "ram")];
  // Rows alternate direction, so each kind stays in one piece.
  return slots.map((_, i) => slots[((i / COLS) | 0) % 2 ? i : i - (i % COLS) + COLS - 1 - (i % COLS)]);
}

const rgb = (n) => [n >> 16, (n >> 8) & 255, n & 255];
const css = (c) => `rgb(${c.map(Math.round).join(" ")})`;
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);

export function Field({ banks, label }) {
  const ref = useRef();
  const now = useRef(null); // what each tile looks like at this moment
  const kinds = layout(banks);
  const theme = document.documentElement.dataset.theme || "dark";
  const key = `${theme} ${kinds.join()}`;
  useEffect(() => {
    const canvas = ref.current;
    const target = kinds.map((k) => {
      const [h, ...faces] = KINDS[theme][k];
      return { h, faces: faces.map(rgb) };
    });
    const flat = () => {
      const [, ...faces] = KINDS[theme].free;
      return { h: 0, faces: faces.map(rgb) };
    };
    const from = now.current || target.map(flat);
    const split = banks.length > 1 ? 14 : 0;
    const draw = () => paint(canvas, now.current, split, theme);
    const start = performance.now();
    let frame;
    const step = (time) => {
      const t = Math.max(0, time - start) / 1000;
      const done = t > 0.95 || still();
      now.current = target.map((to, i) => {
        if (done) return to;
        // A damped spring, rippling out from the front corner.
        const s = Math.max(0, t - ((((i / COLS) | 0) % 6) + COLS - 1 - (i % COLS)) * 0.016);
        const lift = 1 - Math.exp(-10.5 * s) * (Math.cos(10 * s) + 1.05 * Math.sin(10 * s));
        const blend = 1 - Math.exp(-11 * s);
        return {
          h: from[i].h + (to.h - from[i].h) * lift,
          faces: to.faces.map((c, k) => mix(from[i].faces[k], c, blend)),
        };
      });
      draw();
      if (!done) frame = requestAnimationFrame(step);
    };
    step(start);
    frame ??= requestAnimationFrame(step);
    const resize = new ResizeObserver(draw);
    resize.observe(canvas);
    return () => {
      cancelAnimationFrame(frame);
      resize.disconnect();
    };
  }, [key]);
  return html`<canvas class="field" ref=${ref} role="img" aria-label=${label}></canvas>`;
}

function paint(canvas, tiles, split, theme) {
  const ratio = devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !tiles) return;
  if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
  if (canvas.height !== Math.round(height * ratio)) canvas.height = Math.round(height * ratio);
  const c = canvas.getContext("2d");
  const scale = Math.min(width / 394, height / 252);
  c.setTransform(ratio * scale, 0, 0, ratio * scale, ((width - 394 * scale) / 2) * ratio, ((height - 252 * scale) / 2) * ratio);
  c.clearRect(-400, -400, 1200, 1200);
  const face = (x, y, points, fill) => {
    c.beginPath();
    points.forEach(([u, v], i) => (i ? c.lineTo(x + u, y + v) : c.moveTo(x + u, y + v)));
    c.closePath();
    c.fillStyle = fill;
    c.fill();
  };
  const at = (i, j) => {
    const gap = i > 5 ? split : 0;
    return [174 + (i - j) * 16.5 + gap, 42 + (i + j) * 8.25 + gap / 2];
  };
  const shadow = theme === "dark" ? "rgb(3 7 26 / 0.34)" : "rgb(36 56 120 / 0.13)";
  tiles.forEach(({ h }, n) => {
    if (h < 4) return;
    const [x, y] = at((n / COLS) | 0, n % COLS);
    const k = h * 0.62;
    face(x + k, y + k / 2, [[-16, 0], [0, -8], [16, 0], [0, 8]], shadow);
  });
  for (let depth = 0; depth < ROWS + COLS - 1; depth++)
    for (let i = Math.max(0, depth - COLS + 1); i <= Math.min(depth, ROWS - 1); i++) {
      const j = depth - i;
      const [x, y] = at(i, j);
      const { h: raw, faces } = tiles[i * COLS + j];
      const h = Math.max(0, raw);
      const [top, left, right] = faces.map(css);
      face(x, y, [[-14.8, -h], [0.3, 7.5 - h], [0.3, 7.8], [-14.8, 0.4]], left);
      face(x, y, [[14.8, -h], [-0.3, 7.5 - h], [-0.3, 7.8], [14.8, 0.4]], right);
      face(x, y - h, [[-15.3, 0], [0, -7.7], [15.3, 0], [0, 7.7]], top);
      if (h > 5)
        for (const dx of [-13.4, 13.4])
          face(x, y - h, [[dx, -0.1], [0, 6.6], [0, 7.3], [dx, 0.6]], "rgb(255 255 255 / 0.38)");
    }
}
