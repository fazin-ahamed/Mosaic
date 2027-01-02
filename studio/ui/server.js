import {
  html, S, call, ask, useState,
  Icon, Button, CopyButton, Segments, Switch, kilo, count, cx,
} from "./lib.js";
import { Page } from "./models.js";

const change = (patch) => call("set_server", { change: patch });
export const baseUrl = (a) => `http://${a.network && a.address ? a.address : "localhost"}:${a.port}/v1`;

export function Server() {
  const { api: a, models, engine } = S.snap;
  const loaded = a.models.find((m) => m.loaded);
  const name = loaded?.name || (a.autoload && a.models[0]?.name) || "model";
  const state = a.error
    ? ["bad", "Not running", a.error]
    : a.running && !a.starting
      ? [
          "on",
          a.active ? `Answering ${a.active === 1 ? "a request" : `${a.active} requests`}` : "Running",
          loaded
            ? `Serving ${engine.name} with a ${kilo(engine.ctx)} context.`
            : a.autoload && models.length
              ? "A model loads when the first request arrives."
              : "Load a model to answer requests.",
        ]
      : a.starting
        ? ["", "Starting", ""]
        : ["", "Stopped", "Start it to use your model from editors, scripts and other chat apps."];
  return html`<${Page}
    title="Server"
    lead="An OpenAI-compatible API for the model on this computer."
  >
    <section class="serve">
      <header>
        <i class=${cx("dot", state[0])}></i>
        <div class="grow" role="status">
          <h2>${state[1]}</h2>
          <p class=${state[0]}>${state[2]}</p>
        </div>
        <${Button}
          kind=${cx("big", !a.on && "primary")}
          icon=${a.on ? "square" : "play"}
          size=${a.on ? 13 : 16}
          onClick=${() => change({ on: !a.on })}
          >${a.on ? "Stop" : "Start server"}<//
        >
      </header>
      <dl>
        <div>
          <dt>Base URL</dt>
          <dd><code>${baseUrl(a)}</code></dd>
          <${CopyButton} text=${baseUrl(a)} label="Copy base URL" />
        </div>
        <div>
          <dt>Model</dt>
          <dd><code>${name}</code></dd>
          <${CopyButton} text=${name} label="Copy model name" />
        </div>
        <${Key} api=${a} />
      </dl>
    </section>
    <${Snippets} api=${a} model=${name} />
    <section>
      <h2>Options</h2>
      <${Port} api=${a} />
      <${Option} api=${a} name="autoload" title="Load models on request" hint="Loads the model a request names, or the last one you used." />
      <${Option} api=${a} name="require_key" title="Require the API key" hint=${a.network ? "Always on while other devices can connect." : "Requests without the key are refused."} locked=${a.network} />
      <${Option} api=${a} name="network" title="Let other devices connect" hint=${a.network && a.address ? `Reachable at ${a.address} on your network. Traffic isn't encrypted.` : "Listens on your local network. Your firewall may ask for permission."} />
      <${Option} api=${a} name="web" title="Let websites connect" hint="Pages on this computer and desktop apps already can. Turn on only for sites you trust." />
    </section>
    <${Requests} log=${a.log} running=${a.running} />
    <section>
      <h2>Use a server you already run</h2>
      <p class="sub">Chat here with a model served by another OpenAI-compatible app on this computer.</p>
      <${Connect} />
    </section>
  <//>`;
}
const Option = ({ api, name, title, hint, locked }) => html`<div class="setting">
  <div class="grow"><b>${title}</b><small>${hint}</small></div>
  <${Switch} label=${title} on=${api[name]} disabled=${locked} onChange=${(on) => change({ [name]: on })} />
</div>`;
function Key({ api: a }) {
  const [shown, setShown] = useState(false);
  if (!a.key) return null;
  return html`<div>
    <dt>API key</dt>
    <dd>
      ${a.require_key
        ? html`<code>${shown ? a.key : `${a.key.slice(0, 10)}${"\u2022".repeat(14)}`}</code>`
        : html`Not required. <span class="note">Use any text if an app insists.</span>`}
    </dd>
    ${a.require_key &&
    html`<${Button} kind="ghost" icon="eye" size=${15} label=${shown ? "Hide key" : "Show key"} onClick=${() => setShown(!shown)} />
      <${Button}
        kind="ghost"
        icon="refresh-cw"
        size=${15}
        label="Make a new key"
        onClick=${() =>
          ask({
            title: "Make a new API key?",
            body: "Apps using the current key stop working until you give them the new one.",
            action: "Make new key",
            run: () => change({ key: "" }),
          })}
      />
      <${CopyButton} text=${a.key} label="Copy API key" />`}
  </div>`;
}
function Port({ api: a }) {
  const [text, setText] = useState(null);
  const value = text ?? String(a.port);
  const good = +value >= 1024 && +value <= 65535;
  const save = () => {
    if (good && +value !== a.port) change({ port: +value });
    setText(null);
  };
  return html`<form
    class="setting"
    onSubmit=${(e) => {
      e.preventDefault();
      save();
    }}
  >
    <div class="grow"><b>Port</b><small>${good ? "Apps connect to this port." : "Use a number from 1024 to 65535."}</small></div>
    <label class="port"
      ><input inputmode="numeric" value=${value} aria-label="Port" aria-invalid=${!good} onInput=${(e) => setText(e.currentTarget.value.replace(/\D/g, "").slice(0, 5))} onBlur=${save}
    /></label>
  </form>`;
}

const LANGS = [["curl", "curl"], ["python", "Python"], ["js", "JavaScript"], ["env", "Editors and tools"]];
function Snippets({ api: a, model }) {
  const [lang, setLang] = useState("curl");
  const url = baseUrl(a);
  const key = a.require_key ? a.key : "mosaic";
  const shown = a.require_key ? "YOUR_API_KEY" : "mosaic";
  const make = (k) =>
    ({
      curl: `curl ${url}/chat/completions \\\n  -H "Content-Type: application/json" \\\n${a.require_key ? `  -H "Authorization: Bearer ${k}" \\\n` : ""}  -d '{"model": "${model}", "messages": [{"role": "user", "content": "Hello"}]}'`,
      python: `from openai import OpenAI\n\nclient = OpenAI(base_url="${url}", api_key="${k}")\nreply = client.chat.completions.create(\n    model="${model}",\n    messages=[{"role": "user", "content": "Hello"}],\n)\nprint(reply.choices[0].message.content)`,
      js: `import OpenAI from "openai";\n\nconst client = new OpenAI({ baseURL: "${url}", apiKey: "${k}" });\nconst reply = await client.chat.completions.create({\n  model: "${model}",\n  messages: [{ role: "user", content: "Hello" }],\n});\nconsole.log(reply.choices[0].message.content);`,
      env: `OPENAI_BASE_URL=${url}\nOPENAI_API_KEY=${k}\nOPENAI_MODEL=${model}`,
    })[lang];
  return html`<section>
    <h2>Connect an app</h2>
    <figure class="code">
      <figcaption>
        <div class="tabs">
          <${Segments} label="Example" value=${lang} options=${LANGS} onChange=${setLang} />
        </div>
        <${CopyButton} text=${() => make(key)} label="Copy example" />
      </figcaption>
      <pre tabindex="0"><code>${make(shown)}</code></pre>
    </figure>
    <ul class="routes" aria-label="Endpoints">
      ${["/v1/models", ...a.routes].map((r) => html`<li key=${r}><code>${r}</code></li>`)}
    </ul>
  </section>`;
}
function Requests({ log, running }) {
  if (!log.length)
    return running
      ? html`<section>
          <h2>Requests</h2>
          <p class="sub">Nothing yet. Requests appear here without their contents.</p>
        </section>`
      : null;
  return html`<section>
    <h2>Requests</h2>
    <table class="data requests">
      <thead>
        <tr>
          <th>Time</th><th>Endpoint</th><th>Result</th><th class="num">Tokens</th><th class="num">Decode</th><th class="num">Total</th>
        </tr>
      </thead>
      <tbody>
        ${log.slice(0, 20).map(
          (r) => html`<tr key=${r.id}>
            <td>${new Date(r.at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}</td>
            <td><code>${r.route}</code></td>
            <td class=${r.done && r.status >= 400 ? "bad" : ""}>${!r.done ? "Running" : r.status < 400 ? "Done" : `Error ${r.status}`}</td>
            <td class="num">${r.tokens == null ? "" : count(r.tokens)}</td>
            <td class="num">${r.tps ? `${r.tps.toFixed(1)} tok/s` : ""}</td>
            <td class="num">${r.done ? `${(r.ms / 1000).toFixed(1)} s` : ""}</td>
          </tr>`,
        )}
      </tbody>
    </table>
  </section>`;
}
function Connect() {
  const [port, setPort] = useState("8080");
  const { servers, job, engine, busy } = S.snap;
  const n = +port;
  return html`<form
      class="setting"
      onSubmit=${(e) => {
        e.preventDefault();
        call("connect", { port: n });
      }}
    >
      <div class="grow"><b>Find models on a local port</b><small>For example llama.cpp, Ollama or vLLM.</small></div>
      <label class="port">localhost:<input inputmode="numeric" value=${port} aria-label="Port to connect to" onInput=${(e) => setPort(e.currentTarget.value.replace(/\D/g, "").slice(0, 5))} /></label>
      <${Button} type="submit" disabled=${!!job || !(n > 0 && n < 65536)}>${job?.kind === "connect" ? "Looking" : "Find"}<//>
    </form>
    ${servers.map(
      (s, index) => html`<div class="setting" key=${s.name}>
        <div class="grow"><b>${s.name}</b><small>${s.device}</small></div>
        ${engine?.external && engine.name === s.name && engine.device === s.device
          ? html`<span class="ready"><i class="dot on"></i>In use</span>`
          : html`<${Button} disabled=${busy} onClick=${() => call("use_server", { index })}>Use this model<//>`}
      </div>`,
    )}`;
}
