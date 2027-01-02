import {
  html, S, set, call, ask, useEffect, useRef, useState,
  Icon, Button, CopyButton, Segments, Tiles, Mark, bytes, kilo, plural, count, cx,
} from "./lib.js";
import { Field } from "./field.js";

export const Page = ({ title, lead, back, actions, children, class: extra }) => html`<div
  class=${cx("page", extra)}
>
  <div class="column">
    ${back &&
    html`<${Button} kind="ghost" class="back" icon="arrow-left" onClick=${back[1]}>${back[0]}<//>`}
    <header class="title">
      <div>
        <h1>${title}</h1>
        ${lead && html`<p>${lead}</p>`}
      </div>
      ${actions}
    </header>
    ${children}
  </div>
</div>`;

const facts = (m) =>
  [m.quant, bytes(m.bytes), m.files > 1 && plural(m.files, "file"), `up to ${kilo(m.limit)} context`]
    .filter(Boolean)
    .join(", ");
const openModel = (id) => set({ page: { ...S.page, name: "model", model: id } });

export function Models() {
  const { models, job, starter, local_qwen4 } = S.snap;
  const empty = !models.length;
  return html`<${Page}
    title="Models"
    lead=${empty
      ? "Mosaic runs GGUF models on your own hardware. Add one to start chatting."
      : "Everything here runs on this computer."}
  >
    <${Computer} />
    ${!empty &&
    html`<ul class="library">
      ${models.map((m) => html`<${ModelRow} key=${m.id} model=${m} />`)}
    </ul>`}
    ${local_qwen4 &&
    html`<div class="notice">
      <${Icon} name="qwen" size=${18} />
      <span class="grow">Qwen4 Unified is already in your project folder.</span>
      <${Button} disabled=${!!job} onClick=${() => call("add", { source: "local-qwen4" })}>Add it<//>
    </div>`}
    <${Add} job=${job} starter=${starter} empty=${empty} />
  <//>`;
}
// Live memory on this machine, so it is clear what there is to work with.
function Computer() {
  const { device: d } = S.snap;
  if (!d.checked) return html`<section class="computer"><p class="sub">Checking this computer</p></section>`;
  const meter = (name, what, free, total, kind) => html`<div>
    <p><b>${name}</b><span>${what}</span></p>
    <${Tiles} parts=${[[kind, total - free]]} total=${total} tiles=${30} label=${`${name}: ${bytes(free)} of ${bytes(total)} free`} />
    <small>${bytes(free)} free of ${bytes(total)}</small>
  </div>`;
  return html`<section class="computer" aria-label="This computer">
    ${d.vram > 0
      ? meter("GPU memory", d.adapter, d.gpu_free, d.vram, "weights")
      : d.adapter && html`<div><p><b>GPU</b></p><p class="only">${d.adapter}</p><small>Used through ${d.backend}</small></div>`}
    ${meter("RAM", "", d.free, d.total, "ram")}
  </section>`;
}
function ModelRow({ model: m }) {
  const { busy, engine } = S.snap;
  return html`<li class=${m.loaded && "loaded"}>
    <button type="button" class="main" onClick=${() => openModel(m.id)}>
      <${Icon} name=${/qwen/i.test(m.title + m.arch) ? "qwen" : "box"} size=${20} />
      <span class="grow"><b>${m.title}</b><small>${facts(m)}</small></span>
    </button>
    ${m.loaded
      ? html`<span class="ready"><i class="dot on"></i>Loaded, ${kilo(engine.ctx)}</span>
          <${Button} disabled=${busy} onClick=${() => call("unload")}>Unload<//>`
      : html`<${Button} kind="ghost" onClick=${() => openModel(m.id)}>Set up<//>
          <${Button}
            disabled=${busy}
            onClick=${() => call("load", { id: m.id, choice: null, check: false, original: false })}
            >Load<//
          >`}
  </li>`;
}

const SUGGESTED = [
  {
    source: "fazinahamed/Qwen4-35B-A3B-MSC-Unified",
    title: "Qwen4 35B A3B, Unified",
    text: "Our main model. A 35B mixture of experts that keeps most of its weights out of GPU memory.",
  },
  {
    source: "starter",
    title: "Qwen2.5 0.5B",
    text: "Small and quick to download. Good for checking that everything works.",
  },
];
function Add({ job, starter, empty }) {
  const [source, setSource] = useState("");
  const { remote } = S.snap;
  const looking = job?.kind === "resolve";
  const working = job && ["import", "download"].includes(job.kind);
  const find = (e) => {
    e.preventDefault();
    if (source.trim()) call("add", { source });
  };
  return html`<section class="add">
    <h2>${empty ? "Get a model" : "Add a model"}</h2>
    ${working
      ? html`<${Progress} job=${job} />`
      : html`<form class="find" onSubmit=${find}>
            <${Icon} name="search" />
            <input
              value=${source}
              placeholder="Paste a Hugging Face link or owner/model"
              aria-label="Hugging Face link, model name or file path"
              spellcheck=${false}
              onInput=${(e) => setSource(e.currentTarget.value)}
            />
            <${Button} type="submit" kind="primary" disabled=${!source.trim() || !!job}>
              ${looking ? "Looking" : "Find"}
            <//>
          </form>
          <div class="local">
            <${Button} icon="file-box" disabled=${!!job} onClick=${() => call("pick", { kind: "file", thread: null })}
              >Open a GGUF file<//
            >
            <${Button} icon="folder-open" disabled=${!!job} onClick=${() => call("pick", { kind: "folder", thread: null })}
              >Open a folder<//
            >
            <span class="note">or drop one anywhere in this window</span>
          </div>`}
    ${remote.length > 0 && html`<${Results} list=${remote} busy=${!!job} />`}
    ${!remote.length &&
    !working &&
    html`<ul class="suggested">
      ${SUGGESTED.filter((s) => !(S.snap.local_qwen4 && s.source !== "starter")).filter((s) => empty || !S.snap.models.some((m) => m.title.startsWith(s.title.split(",")[0]))).map(
        (s) => html`<li key=${s.source}>
          <span class="grow"><b>${s.title}</b><small>${s.text}</small></span>
          <${Button} disabled=${!!job} onClick=${() => call("add", { source: s.source })}>
            ${s.source === "starter" && starter ? "Add" : "See files"}
          <//>
        </li>`,
      )}
    </ul>`}
  </section>`;
}
export function Progress({ job }) {
  return html`<div class="progress" role="status">
    <p>
      <span class="grow">${job.label.replace(/\s+\d+%$/, "")}</span>${job.percent != null &&
      html`<b>${job.percent}%</b>`}
      <${Button} kind="ghost" onClick=${() => call("stop")}>Cancel<//>
    </p>
    <${Tiles}
      parts=${[["weights", job.percent || 0]]}
      total=${100}
      tiles=${50}
      label=${`${job.percent || 0}% done`}
    />
  </div>`;
}
function Results({ list, busy }) {
  const [all, setAll] = useState(false);
  const shown = all ? list : list.slice(0, 8);
  return html`<div class="results">
    <header>
      <div class="grow">
        <h3>${list[0].repo}</h3>
        <small>Files are pinned to revision ${list[0].revision.slice(0, 10)} and checked after download.</small>
      </div>
      <${Button} kind="ghost" icon="x" label="Close results" onClick=${() => call("clear_results")} />
    </header>
    <ul>
      ${shown.map(
        (d, index) => html`<li key=${d.name}>
          <span class="grow"><b>${d.name.split("/").at(-1)}</b><small>${bytes(d.bytes)}${d.files > 1 ? ` in ${d.files} files` : ""}</small></span>
          <${Button} icon=${d.owned ? "check" : "download"} disabled=${busy} onClick=${() => call("download", { index })}>
            ${d.owned ? "In library" : "Download"}
          <//>
        </li>`,
      )}
    </ul>
    ${list.length > shown.length &&
    html`<${Button} kind="quiet" onClick=${() => setAll(true)}>Show all ${list.length} files<//>`}
  </div>`;
}

// Setup for one model. Studio does the arithmetic; this page draws it.
const choices = new Map();
export function Model({ id }) {
  const model = S.snap.models.find((m) => m.id === id);
  const [setup, setSetup] = useState(null);
  const ticket = useRef(0);
  const ask_ = async (choice) => {
    const mine = ++ticket.current;
    const next = await call("setup", { id, choice: choice || null });
    if (next && mine === ticket.current) setSetup(next);
  };
  const { device, prefs, engine, job } = S.snap;
  useEffect(() => {
    if (model) ask_(choices.get(id));
  }, [
    id, device.total, device.free >> 28, device.gpu_free >> 26, device.gpu, device.backend,
    prefs.ram_limit_gib, engine?.model, engine?.ctx, engine?.sleeping, S.snap.trials.length, !!model,
    job?.kind === "load",
  ]);
  if (!model || setup?.id !== id) return html`<div class="page"></div>`;
  const c = setup.choice;
  const change = (patch) => {
    const next = { ...c, ...patch };
    choices.set(id, next);
    setSetup({ ...setup, choice: next });
    ask_(next);
  };
  const loading = job?.kind === "load";
  const load = (check, original) => call("load", { id, choice: c, check, original });
  const blocked = setup.status === "over" || setup.status === "issue" || setup.status === "checking";
  return html`<${Page}
    class="model"
    back=${["Models", () => set({ page: { ...S.page, name: "models" } })]}
    title=${model.title}
    lead=${facts(model)}
  >
    <section class=${cx("plan", setup.status)}>
      <header>
        <div class="grow" role="status">
          <h2>${setup.headline}</h2>
          <p>${setup.issue || setup.engine}</p>
        </div>
        ${loading
          ? html`<${Button} onClick=${() => call("stop")}>Cancel<//>`
          : html`<${Button}
              kind="primary big"
              disabled=${S.snap.busy || (blocked && setup.status !== "loaded")}
              onClick=${() => (setup.status === "loaded" ? set({ page: { ...S.page, name: "chat" } }) : load(false, false))}
              >${setup.action}<//
            >`}
      </header>
      ${loading &&
      html`<p class="working" role="status"><${Mark} size=${14} live /><span>${job.label}</span></p>`}
      <ul class="banks">
        ${setup.banks.map((b) => html`<${Bank} key=${b.kind} bank=${b} />`)}
      </ul>
      <p class="note">${setup.about}</p>
      <${Field}
        banks=${setup.banks}
        label=${setup.banks.map((b) => `${bankName(b)}: needs ${bytes(b.need)} of ${bytes(b.budget)}`).join(". ")}
      />
    </section>

    <section class="controls">
      <div class="control">
        <h3>Context</h3>
        <p>How much of the conversation the model can see at once.</p>
        <${Segments}
          label="Context"
          value=${c.ctx}
          options=${setup.contexts.map((n) => [n, kilo(n)])}
          onChange=${(ctx) => change({ ctx })}
        />
      </div>
      ${setup.goals.length > 1 &&
      html`<div class="control">
        <h3>Priority</h3>
        <p>${setup.goals.find((g) => g.id === c.goal)?.hint}</p>
        <${Segments}
          label="Priority"
          value=${c.goal}
          options=${setup.goals.map((g) => [g.id, g.label])}
          onChange=${(goal) => change({ goal, automatic: true })}
        />
      </div>`}
      <${RamLimit} ram=${setup.ram} />
      ${setup.manual &&
      html`<div class="control">
        <h3>Run on</h3>
        <p>Mosaic picks this from the priority unless you choose.</p>
        <${Segments}
          label="Run on"
          value=${c.automatic ? "auto" : c.gpu ? "gpu" : "cpu"}
          options=${[["auto", "Automatic"], ["gpu", "GPU"], ["cpu", "CPU"]]}
          onChange=${(v) => change(v === "auto" ? { automatic: true } : { automatic: false, gpu: v === "gpu" })}
        />
      </div>`}
    </section>

    <section class="about">
      <p>${setup.detail}</p>
      ${setup.notes.map((n) => html`<p key=${n}>${n}</p>`)}
      ${setup.can_check &&
      !loading &&
      html`<div class="row">
        <${Button} disabled=${S.snap.busy} onClick=${() => load(true, false)}>
          ${setup.saved ? "Check caching again" : "Load and check caching"}
        <//>
        <${Button} kind="ghost" disabled=${S.snap.busy} onClick=${() => load(false, true)}>Load without caching<//>
      </div>`}
    </section>

    <section class="files">
      <h2>Files</h2>
      <p class="path"><code>${setup.folder}</code></p>
      <ul>
        ${setup.files.map(
          (f) => html`<li key=${f.name}>
            <span class="grow"><b>${f.name}</b><small
                >${f.bytes == null ? "Missing" : bytes(f.bytes)}${f.hash && html`, SHA-256 <code>${f.hash.slice(0, 16)}</code>`}</small
              ></span
            >
            ${f.hash && html`<${CopyButton} text=${f.hash} label="Copy SHA-256" />`}
          </li>`,
        )}
      </ul>
      <div class="row">
        <${Button} icon="folder-open" onClick=${() => call("reveal", { what: "model", id })}>Show in folder<//>
        <${Button}
          kind="ghost danger"
          disabled=${model.loaded || S.snap.busy}
          onClick=${() =>
            ask({
              title: `Remove ${model.title} from your library?`,
              body: "The files stay on your disk.",
              action: "Remove",
              run: async () => {
                await call("remove_model", { id });
                set({ page: { ...S.page, name: "models" } });
              },
            })}
          >Remove from library<//
        >
      </div>
    </section>
  <//>`;
}

const bankName = (b) => (b.kind === "gpu" ? "GPU memory" : "RAM");
function Bank({ bank: b }) {
  return html`<li>
    <p>
      <b>${bankName(b)}</b>
      <span class=${b.over ? "bad" : ""}>${bytes(b.need)} of ${bytes(b.budget)}</span>
    </p>
    <ul class="key">
      <li><i class=${b.kind === "gpu" ? "weights" : "ram"}></i>Model<b>${bytes(b.base)}</b></li>
      ${b.context > 0 && html`<li><i class="ctx"></i>Context<b>${bytes(b.context)}</b></li>`}
      ${b.over
        ? html`<li><i class="over"></i>Over<b>${bytes(b.need - b.budget)}</b></li>`
        : html`<li><i class="free"></i>Free<b>${bytes(b.budget - b.need)}</b></li>`}
    </ul>
  </li>`;
}

export function RamLimit({ ram }) {
  const [draft, setDraft] = useState(null);
  const value = draft ?? ram.limit;
  const top = Math.max(ram.max, ram.limit);
  return html`<div class="control">
    <h3>RAM limit</h3>
    <p>
      ${value
        ? `Mosaic stops the model if it uses more than ${value} GiB.`
        : `Automatic. Mosaic uses up to ${bytes(ram.auto)} right now.`}
    </p>
    <div class="slider">
      <input
        type="range"
        min="1"
        max=${top}
        value=${value || 1}
        disabled=${S.snap.busy}
        style=${{ "--at": `${((value || 1) - 1) / Math.max(1, top - 1) * 100}%` }}
        aria-label="RAM limit in GiB"
        aria-valuetext=${value > 1 ? `${value} GiB` : "Automatic"}
        onInput=${(e) => setDraft(+e.currentTarget.value > 1 ? +e.currentTarget.value : 0)}
        onChange=${async (e) => {
          const gib = +e.currentTarget.value > 1 ? +e.currentTarget.value : 0;
          await call("set_ram_limit", { gib });
          setDraft(null);
        }}
      />
      <output>${value ? `${value} GiB` : "Auto"}</output>
    </div>
  </div>`;
}
