import {
  html, S, call, Bar, Button, Segments, Switch, bytes, kilo, count, cx, copy, toast,
} from "./lib.js";
import { Page, RamLimit } from "./models.js";

// Recorded studies. Each one keeps its own conditions and is never compared
// with the user's own results.
const STUDY =
  "https://huggingface.co/fazinahamed/Qwen4-35B-A3B-MSC-Unified/blob/6b8039fe4fe39ff5bdcaaf9acc876d0ccf2041b4/evidence/packet/README.md";
const RECORDED = [
  ["Balanced", 66.84, 58.68, "4.08 GiB", "7.73 GiB", "All 2,766 tokens matched across 22 requests"],
  ["Speed, earlier runtime", 76.54, 66.25, "5.90 GiB", "7.43 GiB", "Separate study with a larger expert cache"],
];
const DRAFTING = [
  ["Reference", 35.24, "Baseline"],
  ["Expert cache", 48.8, "All tokens matched"],
  ["Cache and drafting", 60.14, "0 of 8 replies matched"],
];
function Benchmarks() {
  const { trials } = S.snap;
  return html`<${Page} title="Benchmarks">
    ${trials.length > 0 &&
    html`<section>
      <h2>Caching on this computer</h2>
      <ul class="rows">
        ${trials
          .map((t, index) => ({ ...t, index }))
          .reverse()
          .map((t) => html`<${Trial} key=${t.index} trial=${t} />`)}
      </ul>
      <p class="note">Three short answers. Caching stays on only if every token matches and it is over 10% faster.</p>
    </section>`}
    <section>
      <h2>Qwen4 35B A3B, Unified</h2>
      <table class="data">
        <thead>
          <tr>
            <th>Mode</th><th class="num">Decode</th><th class="num">With prompt and HTTP</th><th class="num">RAM</th><th class="num">GPU</th>
          </tr>
        </thead>
        <tbody>
          ${RECORDED.map(
            ([name, decode, total, ram, vram, note]) => html`<tr key=${name}>
              <td><b>${name}</b><small>${note}</small></td>
              <td class="num"><b>${decode.toFixed(2)}</b> tok/s</td>
              <td class="num">${total.toFixed(2)} tok/s</td>
              <td class="num">${ram}</td>
              <td class="num">${vram}</td>
            </tr>`,
          )}
        </tbody>
      </table>
      <p class="note">Recorded on Linux with an RTX 3060 12 GB at 8K context. Your speed will differ.</p>
    </section>
    <section>
      <h2>Caching and drafting study</h2>
      <ul class="bars">
        ${DRAFTING.map(
          ([name, speed, note]) => html`<li key=${name}>
            <span><b>${name}</b><small>${note}</small></span>
            <div class="track"><i style=${{ width: `${(speed / 64) * 100}%` }}></i></div>
            <b class="num">${speed.toFixed(2)}<small> tok/s</small></b>
          </li>`,
        )}
      </ul>
      <p class="note">An earlier runtime on the same computer. Drafting was faster, but its replies differed from the reference.</p>
      <div class="row"><${Button} icon="external-link" onClick=${() => call("open_link", { url: STUDY })}>Full study<//></div>
    </section>
  <//>`;
}
function Trial({ trial: t }) {
  const change = Math.round((1 - t.cached / t.original) * 100);
  return html`<li>
    <span class="grow"
      ><b>${t.model}</b><small>${t.device}, ${kilo(t.ctx)} context, build ${t.build || "unknown"}</small></span
    >
    <span class="pair num"><small>Original</small>${count(t.original)} ms</span>
    <span class="pair num"><small>Cached</small>${count(t.cached)} ms</span>
    <span class=${cx("verdict", t.cache && "good")}>
      ${t.cache
        ? `Caching on, ${change}% faster`
        : t.matched < 3
          ? `Caching off, ${t.matched} of 3 matched`
          : "Caching off"}
    </span>
    ${t.cache &&
    html`<${Button} kind="ghost" onClick=${() => call("revert_trial", { index: t.index })}>Turn off<//>`}
    <${Button}
      kind="ghost"
      icon="copy"
      label="Copy the full result"
      onClick=${async () => {
        const text = await call("trial", { index: t.index });
        if (text) {
          await copy(text);
          toast("info", "Copied the result as JSON.");
        }
      }}
    />
  </li>`;
}

const Row = ({ title, hint, children }) => html`<div class="setting">
  <div class="grow"><b>${title}</b>${hint && html`<small>${hint}</small>`}</div>
  ${children}
</div>`;

const BACKENDS = {
  windows: [["auto", "Automatic"], ["cuda", "CUDA"], ["vulkan", "Vulkan"], ["hip", "ROCm (HIP)"]],
};
export const SETTINGS = [
  ["general", "settings", "General"],
  ["computer", "cpu", "This computer"],
  ["updates", "download", "Updates"],
  ["benchmarks", "gauge", "Benchmarks"],
];
export function Settings({ part = "general" }) {
  const { snap } = S;
  const { prefs, device: d, engine } = snap;
  const flag = (name, title, hint) => html`<${Row} title=${title} hint=${hint}>
    <${Switch} label=${title} on=${prefs[name]} onChange=${(on) => call("set_flag", { name, on })} />
  <//>`;
  const limits = {
    limit: prefs.ram_limit_gib,
    max: Math.max(2, Math.floor(d.total / 2 ** 30) - (snap.native ? 2 : 10)),
    auto: d.auto_ram,
  };
  if (part === "benchmarks") return html`<${Benchmarks} />`;
  if (part === "updates")
    return html`<${Page} title="Updates">
      <section><${Updates} /> ${flag("updates", "Check daily", "Asks GitHub. Nothing installs without you.")}</section>
      <p class="note">Mosaic ${snap.version} for ${{ windows: "Windows", macos: "macOS", linux: "Linux" }[snap.os] || snap.os}</p>
    <//>`;
  if (part === "computer")
    return html`<${Page} title="This computer">
      <section>
        <${Row}
          title=${d.adapter || (d.checked ? "No supported GPU" : "Checking")}
          hint=${d.vram
            ? `${bytes(d.gpu_free)} of ${bytes(d.vram)} free${d.driver ? ` \u00b7 driver ${d.driver}` : ""}`
            : d.adapter
              ? d.backend
              : "Models run on the CPU"}
        >
          <${Button} icon="refresh-cw" onClick=${() => call("refresh")}>Check again<//>
        <//>
        <${Row} title="RAM" hint=${d.checked ? `${bytes(d.free)} of ${bytes(d.total)} free` : "Checking"} />
        ${d.checked && html`<${RamLimit} ram=${limits} />`}
        ${BACKENDS[snap.os] &&
        html`<${Row} title="GPU backend" hint=${prefs.forced_backend && `Set to ${prefs.forced_backend} by MOSAIC_BACKEND`}>
          <${Segments}
            label="GPU backend"
            value=${prefs.backend}
            disabled=${!!prefs.forced_backend || snap.busy}
            options=${BACKENDS[snap.os]}
            onChange=${(backend) => call("set_backend", { backend })}
          />
        <//>`}
        ${snap.os === "linux" && flag("pacing", "Pace SSD reads", "Loads slower, keeps the drive cooler")}
      </section>
    <//>`;
  return html`<${Page} title="General">
    <section>
      <${Row} title="Theme">
        <${Segments}
          label="Theme"
          value=${prefs.theme || "system"}
          options=${[["system", "System"], ["light", "Light"], ["dark", "Dark"]]}
          onChange=${(theme) => call("set_theme", { theme })}
        />
      <//>
      ${flag("no_motion", "Reduce motion")}
      <${Row} title="Chats and settings" hint=${snap.home}>
        <${Button} onClick=${() => call("reveal", { what: "library", id: null })}>Show in folder<//>
      <//>
      ${engine?.log &&
      html`<${Row} title="Model log">
        <${Button} onClick=${() => call("reveal", { what: "log", id: null })}>Show in folder<//>
      <//>`}
    </section>
  <//>`;
}
function Updates() {
  const { updates: u, busy } = S.snap;
  const act = (action) => () => call("update_action", { action });
  const view = {
    idle: ["Updates come from GitHub releases"],
    checking: ["Checking for updates"],
    current: ["You have the latest version"],
    available: [`Mosaic ${u.tag} is available`, `${bytes(u.size || 0)} download`],
    downloading: [`Downloading ${u.tag}`, `${u.percent}%`],
    ready: [`Mosaic ${u.tag} is ready`, u.image && u.replaces ? "Installs over this copy. Restart to finish." : "Opens the installer. Close Mosaic when it asks."],
    installing: ["Verifying the download"],
    installed: [`Mosaic ${u.tag} is installed`, "Restart Mosaic to use it."],
    failed: ["The update didn't finish", u.message],
  }[u.phase];
  return html`<${Row} title=${view[0]} hint=${view[1]}>
      ${u.phase === "available" &&
      html`<${Button} kind="ghost" onClick=${act("later")}>Remind me tomorrow<//>
        <${Button} kind="primary" onClick=${act("download")}>Download<//>`}
      ${u.phase === "ready" && html`<${Button} kind="primary" disabled=${busy} onClick=${act("install")}>Install<//>`}
      ${u.phase === "failed" && u.tag && html`<${Button} kind="primary" onClick=${act("download")}>Download again<//>`}
      ${["idle", "current", "failed"].includes(u.phase) && html`<${Button} onClick=${act("check")}>Check now<//>`}
    <//>
    ${u.phase === "downloading" &&
    html`<${Bar} percent=${u.percent} />`}`;
}
