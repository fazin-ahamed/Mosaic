// Shared state, the bridge to Studio, and the small component set.
import { h, render, Fragment } from "./vendor/preact.js";
import { useEffect, useLayoutEffect, useRef, useState } from "./vendor/hooks.js";
import htm from "./vendor/htm.js";
import icons from "./icons.js";

export const html = htm.bind(h);
export { render, Fragment, useEffect, useLayoutEffect, useRef, useState };

const tauri = window.__TAURI__;
export const listen = (name, f) => tauri.event.listen(name, (e) => f(e.payload));
export const appWindow = tauri.window.getCurrentWindow();
/** Call Studio. Failures appear as a toast and resolve to undefined. */
export const call = (name, args) =>
  tauri.core.invoke(name, args).catch((e) => void toast("error", String(e)));

// One store. `set` redraws; the backend stays the source of truth.
export const S = {
  snap: null,
  page: { name: "chat", id: 0 },
  view: null,
  toasts: [],
  palette: false,
  dialog: null,
  drop: null,
};
let redraw = () => {};
export const onRedraw = (f) => (redraw = f);
export function set(patch) {
  Object.assign(S, patch);
  redraw();
}

let toastId = 0;
export function toast(kind, text) {
  const same = S.toasts.find((t) => t.text === text);
  const id = ++toastId;
  const next = { id, kind, text };
  set({ toasts: [...S.toasts.filter((t) => t !== same), next].slice(-3) });
  setTimeout(() => dismiss(id), kind === "error" ? 10000 : 4500);
}
export const dismiss = (id) => set({ toasts: S.toasts.filter((t) => t.id !== id) });
export const ask = (dialog) => set({ dialog });

export const mac = navigator.userAgent.includes("Mac");
export const MOD = mac ? "\u2318" : "Ctrl ";
export const still = () =>
  S.snap?.prefs.no_motion || matchMedia("(prefers-reduced-motion: reduce)").matches;

// Formatting
export const cx = (...names) => names.filter(Boolean).join(" ");
export function bytes(n) {
  if (n >= 2 ** 30) return `${(n / 2 ** 30).toFixed(1)} GiB`;
  if (n >= 2 ** 20) return `${Math.round(n / 2 ** 20)} MiB`;
  return `${Math.max(n ? 1 : 0, Math.round(n / 1024))} KiB`;
}
export const kilo = (n) => (n >= 2 ** 20 ? `${+(n / 2 ** 20).toFixed(1)}M` : `${Math.round(n / 1024)}K`);
export const count = (n) => n.toLocaleString("en-US");
export const plural = (n, word) => `${count(n)} ${word}${n === 1 ? "" : "s"}`;

export async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const area = document.createElement("textarea");
    area.value = text;
    document.body.append(area);
    area.select();
    document.execCommand("copy");
    area.remove();
  }
}

// Components
export function Icon({ name, size = 16 }) {
  const body = icons[name];
  return html`<svg
    class="icon"
    width=${size}
    height=${size}
    viewBox="0 0 24 24"
    aria-hidden="true"
  >
    ${typeof body === "string"
      ? html`<path d=${body} class="solid" />`
      : body?.map(([tag, attrs]) => h(tag, attrs))}
  </svg>`;
}

// The maker's mark, so a model is easy to spot in a list. Many families reuse
// the Llama architecture, so that one is matched by name only.
const MAKERS = [
  [/qwen|qwq/, "qwen", "#8a84ff"],
  [/deepseek/, "deepseek", "#5786fe"],
  [/mi[sx]tral|ministral|codestral|devstral|magistral/, "mistralai", "#fa520f"],
  [/gemma/, "googlegemini", "#5b8def"],
  [/gpt-?oss/, "openai", "currentColor"],
  [/\bphi/, "microsoft", "#00a4ef"],
  [/granite/, "ibm", "#4589ff"],
  [/nemotron/, "nvidia", "#76b900"],
  [/smol(lm|vlm)/, "huggingface", "#ffb41f"],
  [/llama/, "meta", "#0a84ff"],
];
export function Logo({ title = "", arch = "", size = 16 }) {
  const name = `${title} ${/^llama/i.test(arch) ? "" : arch}`.toLowerCase();
  const [, icon, color] = MAKERS.find(([test]) => test.test(name)) || [0, "box", "var(--sub)"];
  return html`<span class="logo" style=${{ color, "--size": `${size}px` }}><${Icon} name=${icon} size=${size} /></span>`;
}

export function Button({ icon, kind = "", label, children, class: extra, size = 16, ...rest }) {
  return html`<button
    type="button"
    class=${cx("btn", kind, !children && "square", extra)}
    aria-label=${label}
    title=${label}
    ...${rest}
  >
    ${icon && html`<${Icon} name=${icon} size=${size} />`}${children}
  </button>`;
}

/** A bar for anything with a job behind it. Without a percentage it sweeps. */
export const Bar = ({ percent }) => html`<span
  class=${cx("track", percent == null && "busy")}
  role="progressbar"
  aria-valuenow=${percent}
  aria-valuemin="0"
  aria-valuemax="100"
  ><i style=${{ width: percent == null ? undefined : `${percent}%` }}></i
></span>`;

export function CopyButton({ text, label = "Copy" }) {
  const [done, setDone] = useState(false);
  return html`<${Button}
    kind="ghost"
    icon=${done ? "check" : "copy"}
    size=${15}
    label=${done ? "Copied" : label}
    onClick=${async () => {
      await copy(typeof text === "function" ? text() : text);
      setDone(true);
      setTimeout(() => setDone(false), 1400);
    }}
  />`;
}

/** A radio group that looks like one control. Arrow keys move the choice. */
export function Segments({ value, options, onChange, label, disabled }) {
  const move = (e) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const at = options.findIndex(([id]) => id === value);
    const next = (at + step + options.length) % options.length;
    onChange(options[next][0]);
    e.currentTarget.children[next].focus();
  };
  return html`<div class="segments" role="radiogroup" aria-label=${label} onKeyDown=${move}>
    ${options.map(
      ([id, text]) => html`<button
        type="button"
        role="radio"
        key=${id}
        aria-checked=${id === value}
        tabindex=${id === value ? 0 : -1}
        disabled=${disabled}
        onClick=${() => id !== value && onChange(id)}
      >
        ${text}
      </button>`,
    )}
  </div>`;
}

export const Switch = ({ on, onChange, label, disabled }) => html`<button
  type="button"
  role="switch"
  class="switch"
  aria-checked=${!!on}
  aria-label=${label}
  disabled=${disabled}
  onClick=${() => onChange(!on)}
>
  <i></i>
</button>`;

/** A button that opens a small panel. Closes on Escape or an outside click. */
export function Menu({ button, children, up, end, width, openRef, class: extra }) {
  const [open, setOpen] = useState(false);
  const root = useRef();
  const close = () => setOpen(false);
  if (openRef) openRef.current = () => setOpen(true);
  useEffect(() => {
    if (!open) return;
    const out = (e) => !root.current?.contains(e.target) && close();
    const esc = (e) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        close();
        root.current?.querySelector("button")?.focus();
      }
    };
    addEventListener("pointerdown", out, true);
    addEventListener("keydown", esc, true);
    return () => {
      removeEventListener("pointerdown", out, true);
      removeEventListener("keydown", esc, true);
    };
  }, [open]);
  useLayoutEffect(() => {
    if (open) root.current.querySelector(".menu").focus();
  }, [open]);
  const keys = (e) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (!step || e.target.tagName === "INPUT") return;
    e.preventDefault();
    const items = [...e.currentTarget.querySelectorAll("button:not([disabled])")];
    const at = items.indexOf(document.activeElement);
    items[at < 0 ? (step > 0 ? 0 : items.length - 1) : (at + step + items.length) % items.length]?.focus();
  };
  return html`<div class=${cx("anchor", extra)} ref=${root}>
    ${button({ "aria-expanded": open, "aria-haspopup": "true", onClick: () => setOpen(!open) })}
    ${open &&
    html`<div
      class=${cx("menu", up && "up", end && "end")}
      tabindex="-1"
      style=${{ width: width && `${width}px` }}
      onKeyDown=${keys}
    >
      ${typeof children === "function" ? children(close) : children}
    </div>`}
  </div>`;
}
export const Item = ({ icon, title, hint, on, children, danger, ...rest }) => html`<button
  type="button"
  class=${cx("item", danger && "danger")}
  ...${rest}
>
  ${icon && html`<${Icon} name=${icon} />`}
  <span class="grow"><b>${title}</b>${hint && html`<small>${hint}</small>`}</span>
  ${children}${on && html`<${Icon} name="check" />`}
</button>`;

/** Native dialog, so focus stays inside and Escape works. */
export function Dialog({ title, children, actions, onClose, class: extra }) {
  const ref = useRef();
  useEffect(() => {
    ref.current.showModal();
  }, []);
  return html`<dialog
    ref=${ref}
    class=${extra}
    aria-label=${title}
    onClose=${onClose}
    onMouseDown=${(e) => e.target === ref.current && ref.current.close()}
  >
    <div class="sheet">
      ${title && html`<h2>${title}</h2>`} ${children}
      ${actions && html`<footer>${actions(() => ref.current.close())}</footer>`}
    </div>
  </dialog>`;
}

// The mark is an M set in tiles. Lighter tiles catch the light.
const MARK = ["a...a", "bb.bb", "b.a.b", "c...c"];
export function Mark({ size = 20, live }) {
  let k = 0;
  return html`<svg
    class=${cx("mark", live && "live")}
    width=${(size * 5) / 4}
    height=${size}
    viewBox="0 0 24.5 19.5"
    aria-hidden="true"
  >
    ${MARK.flatMap((row, y) =>
      [...row].map(
        (c, x) =>
          c !== "." &&
          html`<rect
            key=${x + y * 5}
            class=${`t-${c}`}
            style=${{ "--k": k++ }}
            x=${x * 5}
            y=${y * 5}
            width="4.5"
            height="4.5"
            rx="1.1"
          />`,
      ),
    )}
  </svg>`;
}
