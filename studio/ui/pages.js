import {
  html, S, set, call, useEffect, useState,
  Icon, Button, Segments, Switch, Tiles, bytes, kilo, count, cx, copy, toast,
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
export function Benchmarks() {
  const { trials } = S.snap;
  return html`<${Page} title="Benchmarks" lead="Measured results, with the conditions they were measured under.">
    ${trials.length > 0 &&
    html`<section>
      <h2>On this computer</h2>
      <p class="sub">
        Three short answers, timed with and without prompt caching. Caching is used only when every token matches and it is
        over 10% faster. This doesn't measure sustained speed.
      </p>
      <ul class="trials">
        ${trials
          .map((t, index) => ({ ...t, index }))
          .reverse()
          .map((t) => html`<${Trial} key=${t.index} trial=${t} />`)}
      </ul>
    </section>`}
    <section>
      <h2>Qwen4 35B A3B, Unified</h2>
      <p class="sub">Recorded on Linux with an RTX 3060 12 GB and an 8K context. Your speed will differ.</p>
      <table class="data">
        <thead>
          <tr>
            <th>Profile</th><th class="num">Decode</th><th class="num">With prompt and HTTP</th><th class="num">RAM</th><th class="num">GPU memory</th>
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
    </section>
    <section>
      <h2>Caching and drafting study</h2>
      <p class="sub">
        An earlier runtime on the same computer. Drafting was faster, but its replies differed from the reference, so it
        isn't used by default.
      </p>
      <ul class="bars">
        ${DRAFTING.map(
          ([name, speed, note]) => html`<li key=${name}>
            <span><b>${name}</b><small>${note}</small></span>
            <${Tiles} parts=${[["weights", speed]]} total=${64} tiles=${32} label=${`${speed} tokens per second`} />
            <b class="num">${speed.toFixed(2)}<small> tok/s</small></b>
          </li>`,
        )}
      </ul>
      <${Button} icon="external-link" onClick=${() => call("open_link", { url: STUDY })}>Read the full study<//>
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
export function Settings() {
  const { snap } = S;
  const { prefs, device: d, engine } = snap;
  const limits = {
    limit: prefs.ram_limit_gib,
    max: Math.max(2, Math.floor(d.total / 2 ** 30) - (snap.native ? 2 : 10)),
    auto: d.auto_ram,
  };
  return html`<${Page} title="Settings">
    <section>
      <h2>Appearance</h2>
      <${Row} title="Theme">
        <${Segments}
          label="Theme"
          value=${prefs.theme || "system"}
          options=${[["system", "System"], ["light", "Light"], ["dark", "Dark"]]}
          onChange=${(theme) => call("set_theme", { theme })}
        />
      <//>
      <${Row} title="Reduce motion" hint="Turns off animation in Mosaic.">
        <${Switch} label="Reduce motion" on=${prefs.no_motion} onChange=${(on) => call("set_flag", { name: "no_motion", on })} />
      <//>
    </section>
    <section>
      <h2>This computer</h2>
      <${Row}
        title=${d.adapter || (d.checked ? "No supported GPU found" : "Checking")}
        hint=${d.vram
          ? `${bytes(d.gpu_free)} of ${bytes(d.vram)} GPU memory free${d.driver ? `, driver ${d.driver}` : ""}`
          : d.adapter
            ? `Used through ${d.backend}.`
            : "Models run on the CPU."}
      >
        <${Button} icon="refresh-cw" onClick=${() => call("refresh")}>Check again<//>
      <//>
      <${Row} title=${d.checked ? `${bytes(d.total)} RAM` : "RAM"} hint=${d.checked ? `${bytes(d.free)} available now` : "Checking"} />
      ${BACKENDS[snap.os] &&
      html`<${Row}
        title="GPU backend"
        hint=${prefs.forced_backend
          ? `Set to ${prefs.forced_backend} by MOSAIC_BACKEND.`
          : "Automatic tests the packaged workers and picks the best one that runs."}
      >
        <${Segments}
          label="GPU backend"
          value=${prefs.backend}
          disabled=${!!prefs.forced_backend || snap.busy}
          options=${BACKENDS[snap.os]}
          onChange=${(backend) => call("set_backend", { backend })}
        />
      <//>`}
      ${d.checked && html`<${RamLimit} ram=${limits} />`}
      ${snap.os === "linux" &&
      html`<${Row} title="Pace SSD reads" hint="Slows model loading to keep the drive cooler.">
        <${Switch} label="Pace SSD reads" on=${prefs.pacing} onChange=${(on) => call("set_flag", { name: "pacing", on })} />
      <//>`}
    </section>
    <section>
      <h2>Updates</h2>
      <${Updates} />
      <${Row} title="Check for updates" hint="Asks GitHub once a day. Nothing installs without you.">
        <${Switch} label="Check for updates" on=${prefs.updates} onChange=${(on) => call("set_flag", { name: "updates", on })} />
      <//>
    </section>
    <section>
      <h2>Your data</h2>
      <${Row} title="Chats and settings" hint=${snap.home}>
        <${Button} onClick=${() => call("reveal", { what: "library", id: null })}>Show in folder<//>
      <//>
      ${engine?.log &&
      html`<${Row} title="Worker log" hint="Useful when a model fails to load.">
        <${Button} onClick=${() => call("reveal", { what: "log", id: null })}>Show in folder<//>
      <//>`}
    </section>
    <p class="version">Mosaic ${snap.version} for ${{ windows: "Windows", macos: "macOS", linux: "Linux" }[snap.os] || snap.os}</p>
  <//>`;
}
export function Updates() {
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
    html`<${Tiles} parts=${[["weights", u.percent]]} total=${100} tiles=${50} label=${`${u.percent}% downloaded`} />`}`;
}
