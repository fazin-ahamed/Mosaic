import {
  html, S, set, call, ask, useEffect, useLayoutEffect, useRef, useState,
  Icon, Logo, Bar, Button, CopyButton, Menu, Item, Mark, Segments,
  bytes, kilo, count, plural, cx, still,
} from "./lib.js";
import { Markdown } from "./markdown.js";
import { Progress } from "./models.js";

// The open chat. Text streams in as deltas; everything else is refetched
// whenever the backend says the chat changed.
let fetching = 0;
let held = [];
export async function refresh(id = S.page.id) {
  const ticket = ++fetching;
  held = [];
  const view = id ? await call("thread", { id }) : null;
  if (ticket !== fetching) return;
  fetching = 0;
  if (view) held.forEach((d) => place(view, d));
  held = [];
  set({ view: view || null });
}
function place(view, { id, at, text }) {
  const turn = view.id === id && view.turns.at(-1);
  if (!turn || at + text.length <= turn.reply.length) return true;
  if (at !== turn.reply.length) return false;
  turn.reply += text;
  return true;
}
export function delta(d) {
  if (d.id !== S.page.id) return;
  if (fetching) return void held.push(d);
  if (!S.view || !place(S.view, d)) return void refresh();
  set({});
}

// Drafts live here while typing and are saved shortly after.
const drafts = new Map();
let saving;
function keepDraft(id, text) {
  drafts.set(id, text);
  clearTimeout(saving);
  saving = setTimeout(() => call("draft", { id, text }), 300);
}
let resend = null;
export function awake() {
  const again = resend;
  resend = null;
  if (again && S.page.id === again.id && drafts.get(again.id) === again.text) send(again.id, again.text);
}
const picker = {};
export const openPicker = () => picker.current?.();
const field = {};
export const focusInput = () => requestAnimationFrame(() => field.current?.focus());

async function send(id, text, confirmed = false) {
  if (!text.trim()) return;
  const result = await call("send", { id, text, confirmed });
  if (result === "queued") {
    if (drafts.get(id) === text) keepDraft(id, "");
    if (S.view?.id === id) S.view.draft = "";
    set({});
  } else if (result === "waking") {
    resend = { id, text };
  } else if (result === "no_model") {
    openPicker();
  } else if (result === "confirm_server") {
    ask({
      title: "Share this chat with the local server?",
      body: "This chat was written with another model. Sending now gives the whole conversation to the server you connected.",
      action: "Share and send",
      run: () => send(id, text, true),
    });
  }
}

export function Chat() {
  const view = S.view;
  const scroll = useRef();
  const pinned = useRef(true);
  const [away, setAway] = useState(false);
  const [limit, setLimit] = useState(40);
  const last = view?.turns.at(-1);
  useLayoutEffect(() => {
    pinned.current = true;
    setLimit(40);
  }, [view?.id]);
  useLayoutEffect(() => {
    const el = scroll.current;
    if (el && pinned.current) el.scrollTop = el.scrollHeight;
  });
  if (!view) return html`<div class="chat"></div>`;
  const job = S.snap.job;
  const working = job?.thread === view.id;
  const queued = S.snap.queue
    .map((q, index) => ({ ...q, index }))
    .filter((q) => q.thread === view.id);
  const empty = !view.turns.length && !queued.length;
  const onScroll = (e) => {
    const el = e.currentTarget;
    pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 48;
    setAway(!pinned.current);
  };
  const first = Math.max(0, view.turns.length - limit);
  return html`<div class=${cx("chat", empty && "empty")}>
    ${empty
      ? html`<div class="hello" key="hello">
          <${Mark} size=${52} />
          <h1>${S.snap.engine ? "Ask anything" : S.snap.job?.kind === "load" ? "Loading" : "Pick a model"}</h1>
        </div>`
      : html`<div class="scroll" ref=${scroll} onScroll=${onScroll} key=${`log${view.id}`}>
          <div class="log" role="log" aria-label="Conversation">
            ${first > 0 &&
            html`<${Button} kind="quiet" class="center" onClick=${() => setLimit(limit + 40)}>
              Show earlier messages
            <//>`}
            ${view.turns.slice(first).map(
              (turn, k) => html`<${Turn}
                key=${first + k}
                turn=${turn}
                index=${first + k}
                view=${view}
                last=${turn === last}
                working=${working && turn === last}
                label=${working && turn === last ? job.label : ""}
              />`,
            )}
          </div>
        </div>`}
    <div class="dock">
      ${away &&
      html`<${Button}
        kind="round"
        class="tolast"
        icon="arrow-down"
        label="Go to the latest message"
        onClick=${() => {
          const el = scroll.current;
          el.scrollTo({ top: el.scrollHeight, behavior: still() ? "auto" : "smooth" });
        }}
      />`}
      ${view.waiting && html`<${Review} view=${view} />`}
      ${queued.length > 0 && html`<${Queue} items=${queued} waiting=${view.waiting} />`}
      <${Composer} key=${view.id} view=${view} working=${working} empty=${empty} />
      ${empty && !S.snap.engine && html`<${Start} />`}
      ${empty && S.snap.engine && !view.project && html`<${Folders} view=${view} />`}
    </div>
  </div>`;
}

// Recent project folders, one click from a new chat.
function Folders({ view }) {
  const recent = [...S.snap.threads].filter((t) => t.project).sort((a, b) => b.updated - a.updated);
  const list = [...new Map(recent.map((t) => [t.project, t.project_name]))].slice(0, 3);
  if (!list.length) return null;
  return html`<div class="ideas">
    ${list.map(
      ([path, name]) => html`<button
        type="button"
        key=${path}
        title=${path}
        onClick=${async () => {
          await call("attach_project", { id: view.id, path });
          focusInput();
        }}
      >
        <${Icon} name="folder" size=${15} />${name}
      </button>`,
    )}
  </div>`;
}

// With nothing loaded, the first thing to do is choose a model.
function Start() {
  const { models, job, busy } = S.snap;
  const go = (page) => set({ page: { ...S.page, ...page } });
  if (job?.kind === "load") return html`<div class="quick"><${Progress} job=${job} /></div>`;
  if (!models.length)
    return html`<div class="ideas">
      <${Button} kind="primary" icon="plus" onClick=${() => go({ name: "add" })}>Add a model<//>
    </div>`;
  return html`<ul class="quick">
    ${models.slice(0, 4).map(
      (m) => html`<li key=${m.id}>
        <button type="button" class="main" onClick=${() => go({ name: "model", model: m.id })}>
          <${Logo} ...${m} size=${20} />
          <span class="grow"><b>${m.title}</b><small>${[m.quant, bytes(m.bytes)].filter(Boolean).join(" \u00b7 ")}</small></span>
        </button>
        <${Button}
          disabled=${busy}
          onClick=${() => call("load", { id: m.id, choice: null, check: false, original: false })}
          >Load<//
        >
      </li>`,
    )}
  </ul>`;
}

function Turn({ turn, index, view, last, working, label }) {
  const { reply, steps, stats, status } = turn;
  const think = /^\s*<think>([\s\S]*?)(?:<\/think>|$)([\s\S]*)$/.exec(reply);
  const text = think ? think[2] : reply;
  const unusual = !["Working", "Done", "Needs you"].includes(status);
  const changed = steps.some((s) => s.applied);
  const idle = !S.snap.busy;
  return html`<article class="turn">
    <div class="you"><p>${turn.question}</p></div>
    <div class="reply">
      ${steps.length > 0 && html`<${Steps} steps=${steps} open=${working || status === "Needs you"} />`}
      ${think &&
      html`<details class="think">
        <summary>${working && !think[2] ? "Reasoning" : "Show reasoning"}</summary>
        <${Markdown} text=${think[1]} />
      </details>`}
      ${text && html`<${Markdown} text=${text} />`}
      ${working &&
      html`<p class="working" role="status">
        <${Mark} size=${14} live />${!text && html`<span>${label}</span>`}
      </p>`}
      ${unusual && html`<p class="state">${STATES[status] || status}</p>`}
      ${!working &&
      status !== "Needs you" &&
      html`<footer>
        ${text && html`<${CopyButton} text=${text.trim()} label="Copy reply" />`}
        ${last &&
        status !== "Undone" &&
        html`<${Button}
          kind="ghost"
          icon="refresh-cw"
          size=${15}
          label=${changed ? "Undo the file changes before retrying" : "Try again"}
          disabled=${!idle || changed || !S.snap.engine}
          onClick=${() => call("retry", { id: view.id })}
        />`}
        ${changed &&
        html`<${Button}
          kind="ghost"
          icon="undo-2"
          size=${15}
          disabled=${!idle}
          onClick=${() =>
            ask({
              title: "Undo these file changes?",
              body: last
                ? "This restores the files from before this reply."
                : "This restores the files from before this reply, including changes made by every later reply.",
              action: "Undo changes",
              run: () => call("undo", { id: view.id, from: index }),
            })}
          >Undo changes<//
        >`}
        ${stats?.completion > 0 && stats.elapsed_ms > 0 && html`<${Stats} stats=${stats} model=${turn.model} />`}
      </footer>`}
    </div>
  </article>`;
}
const STATES = {
  Stopped: "Stopped",
  Interrupted: "Interrupted. Send \u201ccontinue\u201d to pick up where it left off.",
  "Length limit": "Reached the reply length limit. Ask it to continue.",
  "Step limit": "Paused after eight tool steps. Review the results, then continue.",
  Redirected: "You sent a new message instead.",
  Declined: "You declined this action.",
  Undone: "File changes undone. This reply is out of date.",
  Unsent: "Not sent.",
};
function Stats({ stats, model }) {
  const secs = (ms) => `${(ms / 1000).toFixed(1)} s`;
  const parts = [
    stats.decode_tps && `${stats.decode_tps.toFixed(1)} tok/s`,
    plural(stats.completion, "token"),
    secs(stats.elapsed_ms),
  ].filter(Boolean);
  const more = [model, stats.decode_tps && "Speed is decode only", stats.first_ms != null && `First text after ${secs(stats.first_ms)}`];
  return html`<span class="stats" title=${more.filter(Boolean).join("\n")}>${parts.map((p) => html`<span>${p}</span>`)}</span>`;
}

const TOOL = {
  read: ["file-text", "Read"],
  list: ["folder", "List"],
  write: ["file-pen", "Write"],
  tests: ["flask-conical", "Run tests"],
  calculate: ["calculator", "Calculate"],
};
function Steps({ steps, open }) {
  return html`<ol class="steps">
    ${steps.map((step, i) => {
      const [icon, name] = TOOL[step.call.tool] || ["wrench", step.call.tool];
      const failed = /^(Failed|Interrupted|Declined|Stopped)/.test(step.output);
      const pending = !step.output;
      return html`<li key=${i}>
        <details open=${open && i === steps.length - 1 && !pending && step.call.tool === "tests"}>
          <summary>
            <${Icon} name=${icon} size=${15} /><b>${name}</b><code>${step.call.input}</code>
            <span class=${cx("result", failed && "bad")}>
              ${pending
                ? "Waiting"
                : step.stale
                  ? "Out of date"
                  : failed
                    ? step.output.split(/[.\n]/)[0]
                    : step.applied
                      ? "Saved"
                      : "Done"}
            </span>
            <${Icon} name="chevron-right" size=${14} />
          </summary>
          ${step.call.tool === "write" && html`<${Diff} before=${step.before} after=${step.call.text} />`}
          ${step.output && html`<pre class="output" tabindex="0">${step.output}</pre>`}
        </details>
      </li>`;
    })}
  </ol>`;
}

// A plain line diff. Large files fall back to showing the new text.
function lines(before, after) {
  const a = before == null ? [] : before.split("\n");
  const b = after.split("\n");
  let start = 0;
  while (start < a.length && start < b.length && a[start] === b[start]) start++;
  let end = 0;
  while (end < a.length - start && end < b.length - start && a.at(-1 - end) === b.at(-1 - end)) end++;
  const x = a.slice(start, a.length - end);
  const y = b.slice(start, b.length - end);
  const out = a.slice(Math.max(0, start - 3), start).map((t) => [" ", t]);
  if (x.length * y.length > 400000) {
    out.push(...x.map((t) => ["-", t]), ...y.map((t) => ["+", t]));
  } else {
    const w = y.length + 1;
    const best = new Uint32Array((x.length + 1) * w);
    for (let i = x.length - 1; i >= 0; i--)
      for (let j = y.length - 1; j >= 0; j--)
        best[i * w + j] =
          x[i] === y[j]
            ? best[(i + 1) * w + j + 1] + 1
            : Math.max(best[(i + 1) * w + j], best[i * w + j + 1]);
    let i = 0;
    let j = 0;
    while (i < x.length || j < y.length) {
      if (i < x.length && j < y.length && x[i] === y[j]) {
        out.push([" ", x[i++]]);
        j++;
      } else if (i < x.length && (j === y.length || best[(i + 1) * w + j] >= best[i * w + j + 1]))
        out.push(["-", x[i++]]);
      else out.push(["+", y[j++]]);
    }
  }
  out.push(...a.slice(a.length - end, a.length - end + 3).map((t) => [" ", t]));
  return out;
}
function Diff({ before, after }) {
  const rows = lines(before, after);
  const added = rows.filter((r) => r[0] === "+").length;
  const removed = rows.filter((r) => r[0] === "-").length;
  return html`<div class="diff">
    <p>
      ${before == null ? "New file" : "Changes"}<ins>+${added}</ins>${removed > 0 &&
      html`<del>-${removed}</del>`}
    </p>
    <pre tabindex="0">${rows.map(([mark, text]) => html`<span class=${mark === "+" ? "add" : mark === "-" ? "cut" : ""}>${mark} ${text}${"\n"}</span>`)}</pre>
  </div>`;
}

function Review({ view }) {
  const step = view.turns.at(-1).steps.at(-1);
  if (!step) return null;
  const { tool, input } = step.call;
  const title = {
    write: step.before == null ? "Create this file?" : "Change this file?",
    list: "List this folder?",
    read: "Read this file?",
    tests: "Run the project tests?",
  }[tool];
  return html`<section class="review" aria-label="Approval needed">
    <header>
      <${Icon} name=${TOOL[tool]?.[0] || "wrench"} size=${18} />
      <div>
        <h2>${title || "Allow this action?"}</h2>
        <p><code>${tool === "tests" ? "python3 -m unittest discover" : input}</code> in ${view.project_name || "this chat"}</p>
      </div>
    </header>
    ${tool === "write" && html`<${Diff} before=${step.before} after=${step.call.text} />`}
    ${tool === "tests" &&
    html`<p class="note">
      Tests can read the whole folder. They run in a sandbox that can't change the project or use the network.
    </p>`}
    <footer>
      <span class="note grow">Sending a new message declines this.</span>
      <${Button} onClick=${() => call("decide", { id: view.id, allow: false })}>Deny<//>
      <${Button} kind="primary" onClick=${() => call("decide", { id: view.id, allow: true })}
        >Allow once<//
      >
    </footer>
  </section>`;
}
function Queue({ items, waiting }) {
  const act = (q, now) => call("queue", { index: q.index, text: q.text, now });
  return html`<ul class="queue" aria-label="Queued messages">
    ${items.map(
      (q) => html`<li key=${q.index}>
        <${Icon} name="clock" size=${14} /><span class="grow">${q.text}</span>
        <${Button} kind="ghost" disabled=${waiting} onClick=${() => act(q, true)}>Send now<//>
        <${Button} kind="ghost" icon="x" label="Remove from queue" size=${14} onClick=${() => act(q, false)} />
      </li>`,
    )}
  </ul>`;
}

const MODES = [
  ["chat", "message-circle", "Chat", "No tools"],
  ["ask", "shield-check", "Ask first", "Asks before using files"],
  ["read", "eye", "Read only", "Can't change files"],
  ["full", "zap", "Full access", "Edits and tests without asking"],
];
function Composer({ view, working, empty }) {
  const { snap } = S;
  const text = drafts.get(view.id) ?? view.draft;
  const input = useRef();
  const loading = snap.job && snap.job.thread == null;
  useLayoutEffect(() => {
    field.current = input.current;
    input.current.focus();
  }, []);
  useLayoutEffect(() => {
    const el = input.current;
    el.style.height = "0";
    el.style.height = `${Math.min(el.scrollHeight, innerHeight * 0.36)}px`;
  }, [text, empty]);
  const submit = () => send(view.id, text);
  const busy = snap.busy && !view.waiting;
  const mode = MODES.find((m) => m[0] === view.mode) || [
    "custom", "sliders-horizontal", "Custom", "Your own choices below.",
  ];
  const ready = text.trim() && !loading;
  return html`<form
    class="composer"
    onClick=${(e) => !e.target.closest("button, .menu") && input.current.focus()}
    onSubmit=${(e) => {
      e.preventDefault();
      submit();
    }}
  >
    <textarea
      ref=${input}
      rows="1"
      value=${text}
      aria-label="Message"
      placeholder=${working
        ? "Add a follow-up"
        : view.agent
          ? "Describe the task"
          : "Message"}
      onInput=${(e) => {
        keepDraft(view.id, e.currentTarget.value);
        set({});
      }}
      onKeyDown=${(e) => {
        if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
          e.preventDefault();
          if (ready) submit();
        }
      }}
    />
    <div class="tools">
      <${Menu}
        up
        width=${318}
        button=${(p) => html`<${Button} kind="chip" icon=${mode[1]} disabled=${busy} ...${p}>${mode[2]}<//>`}
      >
        ${(close) => html`<${Permissions} view=${view} close=${close} />`}
      <//>
      ${view.project
        ? html`<span class="chip still" title=${view.project}
            ><${Icon} name="folder" /><span>${view.project_name}</span></span
          >`
        : html`<${Button}
            kind="chip"
            icon="folder-plus"
            disabled=${busy}
            label="Let the model work in a folder"
            onClick=${() => call("pick", { kind: "project", thread: view.id })}
            >Folder<//
          >`}
      <span class="grow"></span>
      ${loading && !empty && html`<span class="working" role="status"><${Mark} size=${12} live /><span>${snap.job.label}</span></span>`}
      ${view.usage > 0 && view.ctx > 0 && html`<${Context} used=${view.usage} total=${view.ctx} />`}
      ${working && !text.trim()
        ? html`<${Button} kind="send" icon="square" size=${13} label="Stop" onClick=${() => call("stop")} />`
        : html`<${Button}
            kind="send"
            type="submit"
            icon="arrow-up"
            size=${18}
            disabled=${!ready}
            label=${working ? "Add to queue" : "Send"}
          />`}
    </div>
  </form>`;
}
function Context({ used, total }) {
  const part = Math.min(1, used / total);
  const label = `${count(used)} of ${count(total)} context tokens used`;
  return html`<span class="context" role="img" aria-label=${label} title=${label}>
    <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true">
      <circle cx="10" cy="10" r="7.5" /><circle class="used" cx="10" cy="10" r="7.5" pathLength="100" stroke-dasharray=${`${Math.max(2, part * 100)} 100`} />
    </svg>
    ${Math.round(part * 100)}%
  </span>`;
}
const RULES = [
  ["calc", "Calculator", "calculator"],
  ["read", "Read files", "file-text"],
  ["write", "Change files", "file-pen"],
  ["tests", "Run tests", "flask-conical"],
];
function Permissions({ view, close }) {
  const [custom, setCustom] = useState(view.mode === "custom");
  return html`${MODES.map(
      ([id, icon, title, hint]) => html`<${Item}
        key=${id}
        icon=${icon}
        title=${title}
        hint=${hint}
        on=${view.mode === id}
        onClick=${() => {
          call("set_mode", { id: view.id, mode: id });
          close();
        }}
      />`,
    )}
    <hr />
    ${custom
      ? RULES.filter((r) => r[0] !== "tests" || S.snap.os === "linux").map(
          ([tool, title]) => html`<div class="rule" key=${tool}>
            <span>${title}</span>
            <${Segments}
              label=${title}
              value=${view.agent ? view.rules[tool] : "Off"}
              options=${[["Off", "Off"], ["Ask", "Ask"], ["Allow", "Allow"]]}
              onChange=${(policy) => call("set_rule", { id: view.id, tool, policy })}
            />
          </div>`,
        )
      : html`<${Item} icon="sliders-horizontal" title="Choose per tool" onClick=${() => setCustom(true)} />`}`;
}

/** The one place that says which model is loaded. */
export function ModelPicker() {
  const { engine, models, job, busy } = S.snap;
  const loading = job && job.thread == null;
  const current = models.find((m) => m.id === engine?.model);
  const go = (page) => set({ page: { ...S.page, ...page } });
  if (loading)
    return html`<div class="pill" role="status">
      <${Mark} size=${13} live /><span>${job.label.replace(/\s+/g, " ")}</span>
      <${Button} kind="ghost" icon="x" size=${14} label="Cancel" onClick=${() => call("stop")} />
      <${Bar} percent=${job.percent} />
    </div>`;
  return html`<${Menu}
    end
    width=${300}
    openRef=${picker}
    button=${(p) => html`<button type="button" class="pill" ...${p}>
      ${engine
        ? html`<${Logo} title=${engine.name} arch=${current?.arch} size=${15} /><span>${engine.name}</span>
            <i class=${cx("dot", engine.sleeping ? "sleep" : engine.slow ? "slow" : "on")}></i>`
        : html`<span>No model</span>`}
      <${Icon} name="chevron-down" size=${14} />
    </button>`}
  >
    ${(close) => {
      const run = (f) => () => {
        close();
        f();
      };
      const loaded = engine && [engine.sleeping ? "Asleep" : "Loaded", `${kilo(engine.ctx)} context`, engine.mode].filter(Boolean).join(" \u00b7 ");
      return html`
        ${engine?.slow &&
        html`<button type="button" class="alert warn" onClick=${run(() => go({ name: "model", model: engine.model }))}>
          <${Icon} name="triangle-alert" /><span>This setup reads from the drive, so replies can be slow. Change it</span>
        </button>`}
        ${models.length === 0 && !engine && html`<p class="note pad">No models yet</p>`}
        ${engine && !current && html`<${Item} title=${engine.name} hint=${engine.device} on />`}
        ${models.map(
          (m) => html`<div class="pick" key=${m.id}>
            <button
              type="button"
              class="item"
              disabled=${busy && !m.loaded}
              onClick=${run(() => (m.loaded ? go({ name: "chat" }) : call("load", { id: m.id, choice: null, check: false, original: false })))}
            >
              <${Logo} ...${m} size=${18} />
              <span class="grow"><b>${m.title}</b><small>${m.loaded ? loaded : [m.quant, bytes(m.bytes)].filter(Boolean).join(" \u00b7 ")}</small></span>
              ${m.loaded && html`<${Icon} name="check" />`}
            </button>
            <${Button} kind="ghost" icon="sliders-horizontal" label=${`Set up ${m.title}`} onClick=${run(() => go({ name: "model", model: m.id }))} />
          </div>`,
        )}
        <hr />
        ${engine && html`<${Item} icon="power" title=${engine.external ? "Disconnect" : "Unload"} disabled=${busy} onClick=${run(() => call("unload"))} />`}
        <${Item} icon="plus" title="Add a model" onClick=${run(() => go({ name: "add" }))} />
      `;
    }}
  <//>`;
}
