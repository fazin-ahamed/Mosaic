import {
  html, render, S, set, call, listen, onRedraw, toast, dismiss, ask, appWindow,
  useEffect, useRef, useState, Icon, Button, Dialog, Menu, Item, Mark, Tiles, cx, kilo, mac, MOD,
} from "./lib.js";
import { Chat, refresh, delta, awake, openPicker, focusInput } from "./chat.js";
import { Models, Model } from "./models.js";
import { Benchmarks, Settings } from "./pages.js";
import { Server } from "./server.js";

const nav = (name) => set({ page: { name, id: S.page.id }, palette: false });
function openChat(id) {
  const same = S.view?.id === id;
  set({ page: { name: "chat", id }, view: same ? S.view : null, palette: false });
  if (!same) refresh(id);
  focusInput();
}
async function newChat() {
  const id = await call("new_thread");
  if (id) openChat(id);
}

// Every state event carries the whole snapshot, so a missed one can't matter.
function receive(snap) {
  const old = S.snap;
  set({ snap });
  theme();
  const id = S.page.id;
  const now = snap.threads.find((t) => t.id === id);
  if (!now) {
    if (id && old) newest();
    return;
  }
  const key = (s) => `${s?.threads.find((t) => t.id === id)?.rev} ${s?.engine?.name} ${s?.engine?.ctx}`;
  if (key(snap) !== key(old)) refresh(id);
}
function newest() {
  const list = S.snap.threads.filter((t) => !t.hidden);
  const last = list.sort((a, b) => b.updated - a.updated || b.id - a.id)[0];
  if (S.page.name !== "chat") set({ page: { ...S.page, id: last?.id || 0 }, view: null });
  else last ? openChat(last.id) : newChat();
}
function theme() {
  const { theme, no_motion } = S.snap.prefs;
  const root = document.documentElement;
  const dark = theme === "dark" || (theme !== "light" && matchMedia("(prefers-color-scheme: dark)").matches);
  root.dataset.theme = dark ? "dark" : "light";
  root.dataset.os = S.snap.os;
  root.classList.toggle("still", no_motion);
}

function App() {
  const [, tick] = useState(0);
  onRedraw(() => tick((n) => n + 1));
  const { snap, page } = S;
  if (!snap) return null;
  return html`<div class=${cx("app", snap.prefs.folded && "folded")}>
    <${Sidebar} />
    <main>
      <${Topbar} />
      ${snap.warm &&
      html`<p class="banner" role="status">
        <${Icon} name="thermometer" />The SSD is near its temperature limit. Mosaic is slowing disk reads.
      </p>`}
      ${page.name === "chat" && html`<${Chat} />`} ${page.name === "models" && html`<${Models} />`}
      ${page.name === "model" && html`<${Model} key=${page.model} id=${page.model} />`}
      ${page.name === "server" && html`<${Server} />`}
      ${page.name === "benchmarks" && html`<${Benchmarks} />`} ${page.name === "settings" && html`<${Settings} />`}
    </main>
    ${S.palette && html`<${Palette} />`}
    ${S.dialog && html`<${Ask} key=${S.dialog.title} dialog=${S.dialog} />`}
    ${S.drop &&
    html`<div class="drop">
      <div><${Mark} size=${44} live />
      <b>${S.drop}</b></div>
    </div>`}
    <div class="toasts" role="status" aria-live="polite">
      ${S.toasts.map(
        (t) => html`<div key=${t.id} class=${cx("toast", t.kind)}>
          <${Icon} name=${t.kind === "error" ? "circle-alert" : "circle-check"} />
          <p>${t.text}</p>
          <${Button} kind="ghost" icon="x" size=${14} label="Dismiss" onClick=${() => dismiss(t.id)} />
        </div>`,
      )}
    </div>
  </div>`;
}

function Topbar() {
  const { page, view, snap } = S;
  const chat = page.name === "chat" && view;
  const [full, setFull] = useState(false);
  useEffect(() => {
    const check = () => appWindow.isMaximized().then(setFull, () => {});
    check();
    addEventListener("resize", check);
    return () => removeEventListener("resize", check);
  }, []);
  return html`<header class="topbar" data-tauri-drag-region>
    <${Button}
      kind="ghost"
      icon="panel-left"
      label=${snap.prefs.folded ? "Show chats" : "Hide chats"}
      aria-expanded=${!snap.prefs.folded}
      onClick=${() => call("set_flag", { name: "folded", on: !snap.prefs.folded })}
    />
    ${chat && view.turns.length > 0
      ? html`<${Title} view=${view} />`
      : html`<span class="grow" data-tauri-drag-region></span>`}
    ${!mac &&
    html`<div class="caption">
      <button type="button" aria-label="Minimize" onClick=${() => appWindow.minimize()}>
        <svg viewBox="0 0 10 10"><path d="M0 5.5h10" /></svg>
      </button>
      <button type="button" aria-label=${full ? "Restore" : "Maximize"} onClick=${() => appWindow.toggleMaximize()}>
        <svg viewBox="0 0 10 10">
          ${full
            ? html`<path d="M.5 2.5h7v7h-7zM2.5 2.5v-2h7v7h-2" />`
            : html`<path d="M.5.5h9v9h-9z" />`}
        </svg>
      </button>
      <button type="button" class="close" aria-label="Close" onClick=${() => appWindow.close()}>
        <svg viewBox="0 0 10 10"><path d="M0 0l10 10M10 0L0 10" /></svg>
      </button>
    </div>`}
  </header>`;
}
function Title({ view }) {
  const [edit, setEdit] = useState(false);
  const save = (e) => {
    setEdit(false);
    const name = e.currentTarget.value.trim();
    if (name && name !== view.title) call("rename_thread", { id: view.id, name });
  };
  const input = useRef();
  useEffect(() => edit && input.current?.select(), [edit]);
  return html`${edit
      ? html`<input
          class="rename"
          ref=${input}
          value=${view.title}
          maxlength="120"
          aria-label="Chat name"
          onBlur=${save}
          onKeyDown=${(e) => {
            if (e.key === "Enter") e.currentTarget.blur();
            if (e.key === "Escape") {
              e.stopPropagation();
              setEdit(false);
            }
          }}
        />`
      : html`<h1 class="name" data-tauri-drag-region>${view.title}</h1>`}
    <${Menu} width=${210} button=${(p) => html`<${Button} kind="ghost" icon="ellipsis" label="Chat options" ...${p} />`}>
      ${(close) => html`<${Item}
          icon="pencil"
          title="Rename"
          onClick=${() => {
            close();
            setEdit(true);
          }}
        /><${Item}
          icon="trash-2"
          title="Delete chat"
          danger
          onClick=${() => {
            close();
            confirmDelete(view);
          }}
        />`}
    <//>
    <span class="grow" data-tauri-drag-region></span>`;
}
const confirmDelete = (t) =>
  ask({
    title: "Delete this chat?",
    body: `\u201c${t.title}\u201d will be removed from this computer. Project files aren't touched.`,
    action: "Delete",
    danger: true,
    run: () => call("delete_thread", { id: t.id }),
  });
function Ask({ dialog: d }) {
  return html`<${Dialog}
    title=${d.title}
    onClose=${() => S.dialog === d && set({ dialog: null })}
    actions=${(close) => html`<${Button} onClick=${close}>Cancel<//>
      <${Button}
        kind=${cx("primary", d.danger && "danger")}
        onClick=${() => {
          close();
          d.run();
        }}
        >${d.action}<//
      >`}
    ><p>${d.body}</p><//
  >`;
}

function groups(threads) {
  const today = new Date().setHours(0, 0, 0, 0) / 1000;
  const out = [["Today", []], ["Yesterday", []], ["Last 7 days", []], ["Earlier", []]];
  for (const t of threads) {
    const k = t.updated >= today ? 0 : t.updated >= today - 86400 ? 1 : t.updated >= today - 6 * 86400 ? 2 : 3;
    out[k][1].push(t);
  }
  return out.filter(([, list]) => list.length);
}
const visible = () =>
  S.snap.threads.filter((t) => !t.hidden).sort((a, b) => b.updated - a.updated || b.id - a.id);

function Sidebar() {
  const { snap, page } = S;
  const working = snap.job?.thread;
  const tab = (name, icon, label, extra) => html`<button
    type="button"
    class="nav"
    title=${label}
    aria-current=${page.name === name || (name === "models" && page.name === "model") ? "page" : undefined}
    onClick=${() => nav(name)}
  >
    <${Icon} name=${icon} size=${17} /><span>${label}</span>${extra}
  </button>`;
  return html`<aside>
    <div class="brand" data-tauri-drag-region>
      <${Mark} size=${18} /><span data-tauri-drag-region>Mosaic</span>
    </div>
    <nav class="places" aria-label="Mosaic">
      ${tab("models", "boxes", "Models")}
      ${tab("server", "server", "Server", snap.api.running && html`<i class="dot on"></i>`)}
      ${tab("benchmarks", "gauge", "Benchmarks")}
    </nav>
    <div class="start">
      <button type="button" class="nav new" title="New chat" onClick=${newChat}>
        <${Icon} name="square-pen" size=${17} /><span>New chat</span><kbd>${MOD}N</kbd>
      </button>
      <button type="button" class="nav" title="Search" onClick=${() => set({ palette: true })}>
        <${Icon} name="search" size=${17} /><span>Search</span><kbd>${MOD}K</kbd>
      </button>
    </div>
    <nav class="chats" aria-label="Chats">
      ${groups(visible()).map(
        ([name, list]) => html`<section key=${name}>
          <h2>${name}</h2>
          ${list.map(
            (t) => html`<button
              type="button"
              key=${t.id}
              class="thread"
              aria-current=${page.name === "chat" && page.id === t.id ? "page" : undefined}
              onClick=${() => openChat(t.id)}
            >
              <span>${t.title}</span>
              ${t.project_name && html`<small>${t.project_name}</small>`}
              ${t.waiting
                ? html`<em>Needs you</em>`
                : working === t.id && html`<${Mark} size=${11} live />`}
            </button>`,
          )}
        </section>`,
      )}
    </nav>
    <div class="foot">${tab("settings", "settings", "Settings")}</div>
    <${Status} />
  </aside>`;
}
function Status() {
  const { engine, job, updates: u } = S.snap;
  const update = ["available", "downloading", "ready", "installed"].includes(u.phase);
  const loading = job && job.thread == null;
  return html`<div class="status">
    ${update &&
    html`<button type="button" class="update" onClick=${() => nav("settings")}>
      <${Icon} name="download" size=${15} />
      <span>${{ available: `Update to ${u.tag}`, downloading: `Downloading, ${u.percent}%`, ready: "Install the update", installed: "Restart to update" }[u.phase]}</span>
    </button>`}
    ${loading
      ? html`<div class="engine" role="status">
          <${Mark} size=${13} live />
          <span class="grow"><b>${job.label.replace(/\s+/g, " ")}</b></span>
          <${Button} kind="ghost" icon="x" size=${14} label="Cancel" onClick=${() => call("stop")} />
        </div>`
      : html`<button
          type="button"
          class="engine"
          title=${engine?.device || "No model loaded"}
          onClick=${() => (engine?.model ? set({ page: { ...S.page, name: "model", model: engine.model } }) : nav("models"))}
        >
          <i class=${cx("dot", engine?.sleeping ? "sleep" : engine && "on")}></i>
          <span class="grow"
            ><b>${engine ? engine.name : "No model loaded"}</b>
            <small>${!engine ? "Choose one in Models" : engine.sleeping ? "Asleep to free memory" : engine.external ? engine.device : `Ready, ${kilo(engine.ctx)} context`}</small></span
          >
        </button>`}
  </div>`;
}

function Palette() {
  const [query, setQuery] = useState("");
  const [at, setAt] = useState(0);
  const list = useRef();
  const q = query.trim().toLowerCase();
  const model = (m) => set({ page: { ...S.page, name: "model", model: m.id }, palette: false });
  const actions = [
    ["square-pen", "New chat", newChat],
    ["boxes", "Models", () => nav("models")],
    ["server", "Server", () => nav("server")],
    ["gauge", "Benchmarks", () => nav("benchmarks")],
    ["settings", "Settings", () => nav("settings")],
    ...S.snap.models.map((m) => ["sliders-horizontal", `Set up ${m.title}`, () => model(m)]),
  ];
  const { api } = S.snap;
  actions.push([
    api.on ? "square" : "play",
    api.on ? "Stop the server" : "Start the server",
    () => call("set_server", { change: { on: !api.on } }),
  ]);
  if (S.snap.engine && !S.snap.busy) actions.push(["power", "Unload the model", () => call("unload")]);
  const chats = visible().map((t) => ["message-circle", t.title, () => openChat(t.id), t.project_name]);
  const all = [...actions, ...chats]
    .filter(([, text, , more]) => q.split(/\s+/).every((w) => `${text} ${more || ""}`.toLowerCase().includes(w)))
    .slice(0, 60);
  const pick = Math.min(at, all.length - 1);
  const close = () => set({ palette: false });
  const go = (run) => {
    close();
    run();
  };
  useEffect(() => {
    list.current?.children[pick]?.scrollIntoView({ block: "nearest" });
  }, [pick]);
  return html`<${Dialog} class="palette" onClose=${close}>
    <label class="find"
      ><${Icon} name="search" /><input
        value=${query}
        placeholder="Find a chat, model or page"
        aria-label="Search"
        role="combobox"
        aria-expanded="true"
        aria-controls="found"
        aria-activedescendant=${`found-${pick}`}
        onInput=${(e) => {
          setQuery(e.currentTarget.value);
          setAt(0);
        }}
        onKeyDown=${(e) => {
          const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
          if (step && all.length) {
            e.preventDefault();
            setAt((pick + step + all.length) % all.length);
          } else if (e.key === "Enter" && all[pick]) {
            e.preventDefault();
            go(all[pick][2]);
          }
        }}
    /></label>
    <ul id="found" role="listbox" ref=${list}>
      ${all.map(
        ([icon, text, run, more], i) => html`<li
          id=${`found-${i}`}
          role="option"
          aria-selected=${i === pick}
          onPointerMove=${() => i !== pick && setAt(i)}
          onClick=${() => go(run)}
        >
          <${Icon} name=${icon} /><span class="grow">${text}</span>${more && html`<small>${more}</small>`}
        </li>`,
      )}
      ${!all.length && html`<li class="none">Nothing matches \u201c${query}\u201d.</li>`}
    </ul>
  <//>`;
}

// Keyboard, drag and drop, and the events Studio sends.
addEventListener("keydown", (e) => {
  const mod = mac ? e.metaKey : e.ctrlKey;
  const key = e.key.toLowerCase();
  if (mod && !e.altKey && !e.shiftKey) {
    const run = {
      k: () => set({ palette: !S.palette }),
      n: newChat,
      ",": () => nav("settings"),
      b: () => call("set_flag", { name: "folded", on: !S.snap.prefs.folded }),
    }[key];
    if (run) {
      e.preventDefault();
      run();
    }
  }
  // Reloading or printing the page makes no sense in an app.
  if (e.key === "F5" || (mod && ["r", "p", "g", "j", "u"].includes(key))) e.preventDefault();
  if (e.key === "Escape" && !S.palette && !S.dialog && S.page.name === "chat" && S.snap?.job?.thread === S.page.id) {
    e.preventDefault();
    call("stop");
  }
});
addEventListener("contextmenu", (e) => {
  if (!e.target.closest("input, textarea") && !String(getSelection())) e.preventDefault();
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => S.snap && theme());

const inChat = () => S.page.name === "chat" && S.view;
listen("tauri://drag-enter", ({ paths }) => {
  const gguf = paths?.[0]?.toLowerCase().endsWith(".gguf");
  set({ drop: gguf || !inChat() ? "Drop to add this model" : S.view.project ? "This chat already has a folder" : "Drop to work in this folder" });
});
listen("tauri://drag-leave", () => set({ drop: null }));
listen("tauri://drag-drop", ({ paths }) => {
  set({ drop: null });
  const path = paths?.[0];
  if (!path) return;
  if (path.toLowerCase().endsWith(".gguf") || !inChat()) {
    nav("models");
    call("add", { source: path });
  } else call("attach_project", { id: S.view.id, path });
});
listen("delta", delta);
listen("toast", (t) => toast(t.kind, t.text));
listen("awake", awake);
listen("go", ({ page, id }) => {
  if (page === "model") set({ page: { ...S.page, name: "model", model: id } });
  else if (S.page.name !== "chat") S.page.id ? openChat(S.page.id) : newest();
  else focusInput();
});

(async () => {
  await listen("state", receive);
  render(html`<${App} />`, document.body);
  receive(await call("snapshot"));
  // Start on a fresh chat. Earlier ones are one click away.
  await newChat();
  if (!S.snap.models.length) nav("models");
  // The window is still hidden, so animation frames may not run yet.
  await Promise.race([document.fonts.ready, new Promise((done) => setTimeout(done, 400))]);
  call("ready");
})();
