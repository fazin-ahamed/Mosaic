// One kind of memory as a plate of tiles seen from above. The whole plate is
// everything the computer has. Taller tiles are the model.
import { html, useEffect, useRef, still } from "./lib.js";

// [height, top, left face, right face]
const KINDS = {
  dark: {
    gpu: [17, 0x4b8df8, 0x2f5a9e, 0x223f70],
    ram: [17, 0x3fb8ae, 0x27736c, 0x1c534e],
    ctx: [27, 0xf0bf4c, 0x95772f, 0x6c5622],
    over: [32, 0xf0725a, 0x954738, 0x6c3328],
    other: [6, 0x55544f, 0x363531, 0x272623],
    free: [0, 0x252524, 0x252524, 0x252524],
  },
  light: {
    gpu: [17, 0x5a98fb, 0x2f66c4, 0x2450a0],
    ram: [17, 0x4cc3b9, 0x228b82, 0x1a6d66],
    ctx: [27, 0xf3c552, 0xbf932a, 0x9a7520],
    over: [32, 0xf27f68, 0xb94a34, 0x943a28],
    other: [6, 0xc6c4bd, 0xa3a19a, 0x8b8982],
    free: [0, 0xefeeea, 0xefeeea, 0xefeeea],
  },
};
// [columns, rows, tile size]. Both plates cover about the same area.
const GRID = { gpu: [12, 4, 31], ram: [16, 8, 20] };

/** What a plate shows, in bytes. */
export function split(bank, setup) {
  const gpu = bank.kind === "gpu";
  const total = (gpu ? setup.vram : setup.total) || bank.budget;
  const free = Math.min(total, (gpu ? setup.gpu_free : setup.free) || bank.budget);
  const over = bank.over ? bank.need - bank.budget : 0;
  return { total, other: total - free, model: bank.base, ctx: bank.context, over, free: Math.max(0, free - bank.need) };
}
function layout(kind, s) {
  const [cols, rows] = GRID[kind];
  const size = cols * rows;
  const n = (bytes) => (bytes > 0 ? Math.max(1, Math.round((bytes / s.total) * size)) : 0);
  const other = Math.min(n(s.other), size - 3);
  const ctx = Math.min(n(s.ctx), size - other - 2);
  const over = Math.min(n(s.over), size - other - ctx - 1);
  const model = Math.max(1, Math.min(n(s.model + s.ctx) - ctx - over, size - other - ctx - over));
  const row = [["other", other], [kind, model], ["ctx", ctx], ["over", over]].flatMap(([k, c]) => Array(c).fill(k));
  return [...row, ...Array(size - row.length).fill("free")];
}

const rgb = (n) => [n >> 16, (n >> 8) & 255, n & 255];
const css = (c) => `rgb(${c.map(Math.round).join(" ")})`;
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);

export function Plate({ kind, parts, label }) {
  const ref = useRef();
  const now = useRef(null); // what each tile looks like at this moment
  const kinds = layout(kind, parts);
  const theme = document.documentElement.dataset.theme || "dark";
  const key = `${theme} ${kinds.join()}`;
  useEffect(() => {
    const canvas = ref.current;
    const rows = GRID[kind][1];
    const target = kinds.map((k) => {
      const [h, ...faces] = KINDS[theme][k];
      return { h, faces: faces.map(rgb) };
    });
    const from = now.current || target.map(() => ({ h: 0, faces: KINDS[theme].free.slice(1).map(rgb) }));
    const draw = () => paint(canvas, now.current, kind, theme);
    const start = performance.now();
    let frame;
    const step = (time) => {
      const t = Math.max(0, time - start) / 1000;
      const done = t > 1 || still();
      now.current = target.map((to, i) => {
        if (done) return to;
        // A damped spring, rippling along the plate.
        const s = Math.max(0, t - ((i / rows) | 0) * 0.018);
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
  return html`<canvas class="plate" ref=${ref} role="img" aria-label=${label}></canvas>`;
}

const WIDE = 436; // the larger footprint, so both plates share one scale
const TALL = 286;
function paint(canvas, tiles, kind, theme) {
  const ratio = devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !tiles) return;
  if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
  if (canvas.height !== Math.round(height * ratio)) canvas.height = Math.round(height * ratio);
  const c = canvas.getContext("2d");
  const [cols, rows, size] = GRID[kind];
  const a = size * 0.866;
  const b = size * 0.5;
  const scale = Math.min(width / WIDE, height / TALL);
  c.setTransform(ratio * scale, 0, 0, ratio * scale, 0, 0);
  c.clearRect(0, 0, width / scale, height / scale);
  // Left edge lines up with the heading above it.
  const left = rows * a;
  const top = 30 + (TALL - 30 - (cols + rows) * b) / 2;
  const shape = (points, fill) => {
    c.beginPath();
    points.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
    c.closePath();
    c.fillStyle = fill;
    c.fill();
  };
  for (let depth = 0; depth < cols + rows - 1; depth++)
    for (let x = Math.max(0, depth - rows + 1); x <= Math.min(depth, cols - 1); x++) {
      const y = depth - x;
      const { h: raw, faces } = tiles[x * rows + y];
      const h = Math.max(0, raw);
      const [lid, near, far] = faces.map(css);
      const at = (u, v, up) => [left + (x - y + (u - v) * 0.94) * a, top + (x + y + (u + v) * 0.94) * b - up];
      if (h > 0.5) {
        shape([at(0, 1, h), at(1, 1, h), at(1, 1, 0), at(0, 1, 0)], near);
        shape([at(1, 0, h), at(1, 1, h), at(1, 1, 0), at(1, 0, 0)], far);
      }
      shape([at(0, 0, h), at(1, 0, h), at(1, 1, h), at(0, 1, h)], lid);
      if (h < 1) {
        c.strokeStyle = theme === "dark" ? "#3a3a38" : "#d6d4cd";
        c.lineWidth = 0.8;
        c.stroke();
      }
    }
}
