import {
  html, render, S, set, call, listen, onRedraw, toast, dismiss, ask, appWindow,
  useEffect, useRef, useState, Icon, Logo, Button, Dialog, Menu, Item, Mark, cx, bytes, mac, MOD,
} from "./lib.js";
import { Chat, ModelPicker, refresh, delta, awake, focusInput } from "./chat.js";
import { Add, Model, Progress, openModel } from "./models.js";
import { Settings, SETTINGS } from "./pages.js";
import { Server, SERVER } from "./server.js";

const nav = (name, part) => {
  const { id, model } = S.page;
  if (name === "chat" && !id) return newest();
  set({ page: { name, id, model, part }, palette: false });
};
// "Models" is the last model you looked at, or the loaded one.
function shown() {
  const { models, engine } = S.snap;
  const has = (id) => models.some((m) => m.id === id) && id;
  return has(S.page.model) || has(engine?.model) || models[0]?.id;
}
const tabOf = (name) => (["model", "add"].includes(name) ? "models" : name);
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
// A chat in a folder. Without a path, ask for one.
async function newIn(path) {
  const id = await call("new_thread");
  if (!id) return;
  const ok = path
    ? (await call("attach_project", { id, path })) !== undefined
    : await call("pick", { kind: "project", thread: id });
  if (ok) openChat(id);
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
  const model = page.name === "models" ? shown() : page.model;
  const adding = page.name === "add" || (page.name === "models" && !model);
  return html`<div class=${cx("app", snap.prefs.folded && "folded")}>
    <${Topbar} />
    <${Sidebar} key=${tabOf(page.name)} tab=${tabOf(page.name)} model=${!adding && model} />
    <main>
      ${snap.warm &&
      html`<p class="banner" role="status">
        <${Icon} name="thermometer" />The drive is hot, so Mosaic is reading slower.
      </p>`}
      ${page.name === "chat" &&
      html`${S.view && (S.view.turns.length > 0 || S.view.project) && html`<${Title} key=${S.view.id} view=${S.view} />`}<${Chat} />`}
      ${adding && html`<${Add} />`}
      ${!adding && ["model", "models"].includes(page.name) && html`<${Model} key=${model} id=${model} />`}
      ${page.name === "server" && html`<${Server} part=${page.part} />`}
      ${page.name === "settings" && html`<${Settings} part=${page.part} />`}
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
  const { page, snap } = S;
  const u = snap.updates;
  const tab = (name, label, extra) => html`<button
    type="button"
    aria-current=${tabOf(page.name) === name ? "page" : undefined}
    onClick=${() => nav(name)}
  >
    ${label}${extra}
  </button>`;
  const [full, setFull] = useState(false);
  useEffect(() => {
    const check = () => appWindow.isMaximized().then(setFull, () => {});
    check();
    addEventListener("resize", check);
    return () => removeEventListener("resize", check);
  }, []);
  return html`<header class="topbar" data-tauri-drag-region>
    <${Mark} size=${18} />
    <${Button}
      kind="ghost"
      icon="panel-left"
      label=${snap.prefs.folded ? "Show sidebar" : "Hide sidebar"}
      aria-expanded=${!snap.prefs.folded}
      onClick=${() => call("set_flag", { name: "folded", on: !snap.prefs.folded })}
    />
    <nav aria-label="Mosaic">
      ${tab("chat", "Chat")} ${tab("models", "Models")}
      ${tab("server", "Server", snap.api.running && html`<i class="dot on" title="Running"></i>`)}
    </nav>
    <span class="grow" data-tauri-drag-region></span>
    ${["available", "downloading", "ready", "installed"].includes(u.phase) &&
    html`<${Button} kind="ghost update" icon="download" size=${15} onClick=${() => nav("settings", "updates")}>
      ${{ available: "Update", downloading: `${u.percent}%`, ready: "Install update", installed: "Restart" }[u.phase]}
    <//>`}
    <${ModelPicker} />
    <${Button}
      kind="ghost"
      icon="settings"
      size=${17}
      label="Settings"
      aria-current=${page.name === "settings" ? "page" : undefined}
      onClick=${() => nav("settings")}
    />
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
  return html`<header class="bar">
    ${view.project &&
    html`<span class="where" title=${view.project}><${Icon} name="folder" size=${15} />${view.project_name}</span>`}
    ${edit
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
      : html`<h1 class="name" onDblClick=${() => setEdit(true)}>${view.title}</h1>`}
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
  </header>`;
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

const folded = new Set(); // projects closed in the sidebar
function Sidebar({ tab, model }) {
  const { snap, page } = S;
  const [find, setFind] = useState("");
  const words = find.trim().toLowerCase().split(/\s+/);
  const has = (...text) => words.every((w) => text.join(" ").toLowerCase().includes(w));
  const top = (label, icon, title, run) => html`<div class="top">
    <label><${Icon} name="search" size=${15} /><input
      value=${find}
      placeholder="Search"
      aria-label=${label}
      spellcheck=${false}
      onInput=${(e) => setFind(e.currentTarget.value)}
      onKeyDown=${(e) => e.key === "Escape" && setFind("")}
    /></label>
    <${Button} kind="ghost" icon=${icon} size=${17} label=${title} onClick=${run} />
  </div>`;
  const parts = { server: SERVER, settings: SETTINGS }[tab];
  if (parts) {
    const part = page.part || parts[0][0];
    return html`<aside>
      <nav class="list" aria-label="Sections">
        ${parts.map(
          ([id, icon, label]) => html`<button
            type="button"
            class="row-item"
            key=${id}
            aria-current=${part === id ? "page" : undefined}
            onClick=${() => nav(tab, id)}
          >
            <${Icon} name=${icon} /><span>${label}</span>
          </button>`,
        )}
      </nav>
    </aside>`;
  }
  if (tab === "models") {
    const { job } = snap;
    const coming = job && ["import", "download"].includes(job.kind);
    return html`<aside>
      ${top("Search models", "plus", "Add a model", () => set({ page: { ...page, name: "add" } }))}
      <nav class="list" aria-label="Models">
        ${snap.models
          .filter((m) => has(m.title, m.quant, m.arch))
          .map(
            (m) => html`<button
              type="button"
              class="row-item tall"
              key=${m.id}
              aria-current=${model === m.id ? "page" : undefined}
              onClick=${() => openModel(m.id)}
            >
              <${Logo} ...${m} size=${18} />
              <span><b>${m.title}</b><small>${[m.quant, bytes(m.bytes)].filter(Boolean).join(" \u00b7 ")}</small></span>
              ${m.loaded && html`<i class=${cx("dot", snap.engine?.sleeping ? "sleep" : "on")} title="Loaded"></i>`}
            </button>`,
          )}
      </nav>
      ${coming && page.name !== "add" && html`<${Progress} job=${job} />`}
    </aside>`;
  }
  const chats = visible().filter((t) => has(t.title, t.project_name || ""));
  const projects = new Map();
  for (const t of chats) if (t.project) projects.set(t.project, [...(projects.get(t.project) || []), t]);
  return html`<aside>
    ${top("Search chats", "square-pen", `New chat (${MOD}N)`, newChat)}
    <nav class="list" aria-label="Chats">
      <section>
        <h2><span>Projects</span><${Button} kind="ghost" icon="folder-plus" size=${15} label="Open a folder" onClick=${() => newIn()} /></h2>
        ${[...projects].map(([path, list]) => {
          const open = !folded.has(path) || !!find;
          return html`<div class="project" key=${path}>
            <button
              type="button"
              class="row-item"
              title=${path}
              aria-expanded=${open}
              onClick=${() => {
                open ? folded.add(path) : folded.delete(path);
                set({});
              }}
            >
              <${Icon} name=${open ? "folder-open" : "folder"} /><span>${list[0].project_name}</span>
            </button>
            <${Button} kind="ghost" icon="plus" size=${15} label=${`New chat in ${list[0].project_name}`} onClick=${() => newIn(path)} />
            ${open && list.map((t) => html`<${Thread} key=${t.id} t=${t} />`)}
          </div>`;
        })}
      </section>
      ${groups(chats.filter((t) => !t.project)).map(
        ([name, list]) => html`<section key=${name}>
          <h2>${name}</h2>
          ${list.map((t) => html`<${Thread} key=${t.id} t=${t} />`)}
        </section>`,
      )}
      ${find && !chats.length && html`<p class="note pad">No matches</p>`}
    </nav>
  </aside>`;
}
function Thread({ t }) {
  const { page, snap } = S;
  return html`<button
    type="button"
    class="row-item"
    aria-current=${page.name === "chat" && page.id === t.id ? "page" : undefined}
    onClick=${() => openChat(t.id)}
  >
    <span>${t.title}</span>
    ${t.waiting ? html`<em>Needs you</em>` : snap.job?.thread === t.id && html`<${Mark} size=${11} live />`}
  </button>`;
}

function Palette() {
  const [query, setQuery] = useState("");
  const [at, setAt] = useState(0);
  const list = useRef();
  const q = query.trim().toLowerCase();
  const actions = [
    ["square-pen", "New chat", newChat],
    ["folder-plus", "Open a folder", () => newIn()],
    ["plus", "Add a model", () => set({ page: { ...S.page, name: "add" } })],
    ["boxes", "Models", () => nav("models")],
    ["server", "Server", () => nav("server")],
    ["gauge", "Benchmarks", () => nav("settings", "benchmarks")],
    ["settings", "Settings", () => nav("settings")],
    ...S.snap.models.map((m) => ["sliders-horizontal", m.title, () => openModel(m.id)]),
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
      1: () => nav("chat"),
      2: () => nav("models"),
      3: () => nav("server"),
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
    set({ page: { ...S.page, name: "add" } });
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
