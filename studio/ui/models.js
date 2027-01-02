import {
  html, S, set, call, ask, useEffect, useRef, useState,
  Icon, Logo, Bar, Button, CopyButton, Segments, Menu, Item, bytes, kilo, plural, cx,
} from "./lib.js";
import { Plate, split } from "./field.js";

export const Page = ({ title, actions, children, class: extra }) => html`<div class=${cx("page", extra)}>
  <div class="column">
    ${title && html`<header class="title"><h1>${title}</h1>${actions}</header>`}
    ${children}
  </div>
</div>`;

const facts = (m) =>
  [m.quant, bytes(m.bytes), m.files > 1 && plural(m.files, "file"), `up to ${kilo(m.limit)} context`].filter(Boolean);
export const openModel = (id) => set({ page: { ...S.page, name: "model", model: id } });

const SUGGESTED = [
  {
    source: "fazinahamed/Qwen4-35B-A3B-MSC-Unified",
    title: "Qwen4 35B A3B",
    text: "Large, runs mostly from RAM",
  },
  { source: "starter", title: "Qwen2.5 0.5B", text: "Small and quick to download" },
];
export function Add() {
  const { models, job, starter, local_qwen4, remote } = S.snap;
  const [source, setSource] = useState("");
  const working = job && ["import", "download"].includes(job.kind);
  const find = (e) => {
    e.preventDefault();
    if (source.trim()) call("add", { source });
  };
  const suggested = SUGGESTED.filter((s) => !models.some((m) => m.title.startsWith(s.title))).map((s) =>
    local_qwen4 && s.source !== "starter" ? { ...s, source: "local-qwen4", text: "Already in your project folder" } : s,
  );
  return html`<${Page} title="Add a model" class="add">
    ${working && html`<${Progress} job=${job} />`}
    <section>
      <form class="find" onSubmit=${find}>
        <${Icon} name="huggingface" size=${18} />
        <input
          value=${source}
          placeholder="Hugging Face link or owner/model"
          aria-label="Hugging Face link, model name or file path"
          spellcheck=${false}
          onInput=${(e) => setSource(e.currentTarget.value)}
        />
        <${Button} type="submit" kind="primary" disabled=${!source.trim() || !!job}>
          ${job?.kind === "resolve" ? "Looking" : "Find"}
        <//>
      </form>
      <div class="local">
        <${Button} icon="file-box" disabled=${!!job} onClick=${() => call("pick", { kind: "file", thread: null })}
          >GGUF file<//
        >
        <${Button} icon="folder-open" disabled=${!!job} onClick=${() => call("pick", { kind: "folder", thread: null })}
          >Folder<//
        >
        <span class="note">or drop one here</span>
      </div>
    </section>
    ${remote.length > 0
      ? html`<${Results} list=${remote} busy=${!!job} />`
      : suggested.length > 0 &&
        html`<section>
          <h2>Suggested</h2>
          <ul class="rows">
            ${suggested.map(
              (s) => html`<li key=${s.title}>
                <${Logo} title=${s.title} size=${20} />
                <span class="grow"><b>${s.title}</b><small>${s.text}</small></span>
                <${Button} disabled=${!!job} onClick=${() => call("add", { source: s.source })}>
                  ${s.source === "local-qwen4" || (s.source === "starter" && starter) ? "Add" : "See files"}
                <//>
              </li>`,
            )}
          </ul>
        </section>`}
  <//>`;
}
export function Progress({ job }) {
  return html`<div class="progress" role="status">
    <p>
      <span class="grow">${job.label.replace(/\s+\d+%$/, "")}</span>${job.percent != null &&
      html`<b>${job.percent}%</b>`}
      <${Button} kind="ghost" icon="x" size=${14} label="Cancel" onClick=${() => call("stop")} />
    </p>
    <${Bar} percent=${job.percent} />
  </div>`;
}
function Results({ list, busy }) {
  const [all, setAll] = useState(false);
  const shown = all ? list : list.slice(0, 8);
  return html`<section>
    <header class="head">
      <h2 class="grow" title=${`Revision ${list[0].revision.slice(0, 10)}. Files are checked after download.`}>${list[0].repo}</h2>
      <${Button} kind="ghost" icon="x" label="Close results" onClick=${() => call("clear_results")} />
    </header>
    <ul class="rows">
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
  </section>`;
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
  const { device, prefs, engine, job, busy } = S.snap;
  useEffect(() => {
    if (model) ask_(choices.get(id));
  }, [
    id, device.total, device.free >> 28, device.gpu_free >> 26, device.gpu, device.backend,
    prefs.ram_limit_gib, prefs.more_vram, engine?.model, engine?.ctx, engine?.sleeping, S.snap.trials.length, !!model,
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
  const stuck = ["over", "issue", "checking"].includes(setup.status);
  const goal = setup.goals.find((g) => g.id === c.goal);
  const recorded = model.unified && !S.snap.native && setup.vram > 0 && c.goal === "balanced" && c.ctx === 8192;
  const remove = () =>
    ask({
      title: `Remove ${model.title}?`,
      body: "It leaves your library. The files stay on your disk.",
      action: "Remove",
      run: async () => {
        await call("remove_model", { id });
        set({ page: { ...S.page, name: "models" } });
      },
    });
  return html`<${Page} class="model">
    <header class="title">
      <${Logo} ...${model} size=${26} />
      <div class="grow">
        <h1>${model.title}</h1>
        <p class="facts">${facts(model).map((f) => html`<span key=${f}>${f}</span>`)}</p>
      </div>
      <${Menu} end width=${230} button=${(p) => html`<${Button} kind="ghost" icon="ellipsis" label="More" ...${p} />`}>
        ${(close) => {
          const row = (icon, title, run, rest) => html`<${Item}
            icon=${icon}
            title=${title}
            onClick=${() => {
              close();
              run();
            }}
            ...${rest}
          />`;
          return html`${row("folder-open", "Show in folder", () => call("reveal", { what: "model", id }))}
            ${row("gauge", "Benchmarks", () => set({ page: { ...S.page, name: "settings", part: "benchmarks" } }))}
            ${setup.can_check &&
            html`<hr />${row("flask-conical", setup.saved ? "Check caching again" : "Load and check caching", () => load(true, false), { disabled: busy })}
              ${row("play", "Load without caching", () => load(false, true), { disabled: busy })}`}
            <hr />
            ${row("trash-2", "Remove from library", remove, { danger: true, disabled: model.loaded || busy })}`;
        }}
      <//>
      ${model.loaded && !loading && html`<${Button} kind="big" disabled=${busy} onClick=${() => call("unload")}>Unload<//>`}
      ${loading
        ? null
        : html`<${Button}
            kind="primary big"
            disabled=${busy || stuck}
            onClick=${() => (setup.status === "loaded" ? set({ page: { ...S.page, name: "chat" } }) : load(false, false))}
            >${setup.action}<//
          >`}
    </header>

    ${loading
      ? html`<${Progress} job=${job} />`
      : stuck
        ? html`<p class="alert bad" role="status">
            <${Icon} name="triangle-alert" /><span><b>${setup.headline}</b>${setup.issue && ` ${setup.issue}`}</span>
          </p>`
        : setup.slow &&
          c.goal === "dflash" &&
          html`<div class="alert warn" role="status">
            <${Icon} name="triangle-alert" />
            <span class="grow">At ${kilo(c.ctx)}, DFlash2 reads the model from the drive, so replies can be slow.</span>
            ${setup.quick.slice(0, 1).map((ctx) => html`<${Button} key=${ctx} onClick=${() => change({ ctx })}>Use ${kilo(ctx)}<//>`)}
            <${Button} onClick=${() => change({ goal: "balanced", automatic: true })}>Use Balanced<//>
          </div>`}

    <section class=${cx("plates", setup.banks.length === 1 && "one")}>
      ${setup.banks.map((b) => html`<${Bank} key=${b.kind} bank=${b} setup=${setup} />`)}
    </section>

    <section class="controls">
      <div class="control">
        <h3>Context</h3>
        <${Segments}
          label="Context"
          value=${c.ctx}
          options=${setup.contexts.map((n) => [n, kilo(n)])}
          onChange=${(ctx) => change({ ctx })}
        />
      </div>
      ${setup.goals.length > 1 &&
      html`<div class="control">
        <h3>Mode</h3>
        <${Segments}
          label="Mode"
          value=${c.goal}
          options=${setup.goals.map((g) => [g.id, g.label])}
          onChange=${(goal) => change({ goal, automatic: true })}
        />
        <small>${goal?.hint}</small>
        ${recorded &&
        html`<button type="button" class="link" onClick=${() => set({ page: { ...S.page, name: "settings", part: "benchmarks" } })}>
          66.8 tok/s recorded on an RTX 3060
        </button>`}
      </div>`}
      <${RamLimit} ram=${setup.ram} />
      ${setup.more_vram != null &&
      html`<div class="control">
        <h3>GPU memory</h3>
        <${Segments}
          label="GPU memory"
          value=${setup.more_vram}
          options=${[[false, "6 GB"], [true, "8 GB"]]}
          onChange=${(on) => call("set_more_vram", { on })}
        />
        <small>${setup.more_vram ? "Faster, less room for other apps" : "Leaves more room for other apps"}</small>
      </div>`}
      ${setup.manual &&
      html`<div class="control">
        <h3>Run on</h3>
        <${Segments}
          label="Run on"
          value=${c.automatic ? "auto" : c.gpu ? "gpu" : "cpu"}
          options=${[["auto", "Auto"], ["gpu", "GPU"], ["cpu", "CPU"]]}
          onChange=${(v) => change(v === "auto" ? { automatic: true } : { automatic: false, gpu: v === "gpu" })}
        />
      </div>`}
    </section>

    <details class="more">
      <summary><${Icon} name="chevron-right" size=${14} />Details</summary>
      <dl>
        <div><dt>Engine</dt><dd>${setup.engine}</dd></div>
        <div><dt>Folder</dt><dd><code>${setup.folder}</code></dd></div>
        ${setup.files.map(
          (f) => html`<div key=${f.name}>
            <dt>${f.bytes == null ? "Missing" : bytes(f.bytes)}</dt>
            <dd>${f.name}${f.hash && html`<small>SHA-256 <code>${f.hash.slice(0, 16)}</code></small>`}</dd>
            ${f.hash && html`<${CopyButton} text=${f.hash} label="Copy SHA-256" />`}
          </div>`,
        )}
      </dl>
      ${[setup.about, setup.detail, ...setup.notes].map((n) => html`<p key=${n}>${n}</p>`)}
    </details>
  <//>`;
}

const gib = (n) => (n / 2 ** 30).toFixed(1);
function Bank({ bank: b, setup }) {
  const gpu = b.kind === "gpu";
  const name = gpu ? "GPU" : "RAM";
  const s = split(b, setup);
  const key = (kind, label, n) => html`<li key=${label}><i class=${kind}></i>${label}<b>${gib(n)}</b></li>`;
  return html`<figure>
    <figcaption>
      <h2>${name}</h2>
      <p class=${b.over ? "bad" : ""}>${gib(b.need)} of ${gib(b.budget)} GiB</p>
      <small>${gpu ? S.snap.device.adapter.replace(/^NVIDIA (GeForce )?/, "") : `${bytes(s.total)} installed`}</small>
    </figcaption>
    <${Plate} kind=${b.kind} parts=${s} label=${`${name}: needs ${bytes(b.need)} of ${bytes(b.budget)} available`} />
    <ul class="key">
      ${key(b.kind, "Model", s.model)} ${s.ctx > 0 && key("ctx", "Context", s.ctx)}
      ${s.over > 0 && key("over", "Too much", s.over)} ${s.other > 0 && key("other", "Other apps", s.other)}
      ${!b.over && key("free", "Free", s.free)}
    </ul>
  </figure>`;
}

export function RamLimit({ ram }) {
  const [draft, setDraft] = useState(null);
  const value = draft ?? ram.limit;
  const top = Math.max(ram.max, ram.limit);
  return html`<div class="control">
    <h3>RAM limit</h3>
    <div class="slider" title=${value ? `Mosaic stops the model above ${value} GiB` : `Up to ${bytes(ram.auto)} right now`}>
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
