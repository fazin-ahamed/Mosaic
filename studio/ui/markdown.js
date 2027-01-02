// Markdown to virtual nodes. Model output is never parsed as HTML.
import { html, call, CopyButton } from "./lib.js";

const INLINE =
  /(`+)([\s\S]*?[^`])\1(?!`)|\*\*(?=\S)([\s\S]*?\S)\*\*|__(?=\S)([\s\S]*?\S)__|~~(?=\S)([\s\S]*?\S)~~|\*(?=[^\s*])([\s\S]*?[^\s*])\*(?!\*)|(?<![\w_])_(?=[^\s_])([\s\S]*?[^\s_])_(?![\w_])|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)[^)]*\)|(https?:\/\/[^\s<>"')\]]*[^\s<>"')\].,;:!?])|\\([\\`*_{}[\]()#+\-.!~|])/;

export function inline(text, depth = 0) {
  const out = [];
  while (text) {
    const m = depth < 6 && INLINE.exec(text);
    if (!m) {
      out.push(text);
      break;
    }
    if (m.index) out.push(text.slice(0, m.index));
    const [all, , code, bold, bold2, strike, italic, italic2, label, href, bare, escaped] = m;
    if (code) out.push(html`<code>${code.trim()}</code>`);
    else if (bold || bold2) out.push(html`<strong>${inline(bold || bold2, depth + 1)}</strong>`);
    else if (strike) out.push(html`<s>${inline(strike, depth + 1)}</s>`);
    else if (italic || italic2) out.push(html`<em>${inline(italic || italic2, depth + 1)}</em>`);
    else if (href || bare) out.push(html`<${Link} url=${href || bare}>${label || bare}<//>`);
    else out.push(escaped);
    text = text.slice(m.index + all.length);
  }
  return out;
}
export const Link = ({ url, children }) => html`<a
  href=${url}
  title=${url}
  onClick=${(e) => {
    e.preventDefault();
    call("open_link", { url });
  }}
  >${children}</a
>`;

const WORDS =
  "abstract and as assert async await bool break case catch class const constexpr continue crate def default del do elif else enum except export extends extern false False finally fn for from func function if impl implements import in interface is lambda let loop match mod module mut namespace new nil None not null or package pass pub public private protected raise return self static struct super switch template this throw trait true True try type typedef typeof union unsafe use using var void where while with yield select insert update delete create table join on group by order limit then fi done echo".split(
    " ",
  );
const TOKEN =
  /(\/\/[^\n]*|\/\*[\s\S]*?(?:\*\/|$)|(?<![\w$&])#(?![\da-fA-F]{3,8}\b)[^\n]*|--\s[^\n]*|<!--[\s\S]*?(?:-->|$))|("""[\s\S]*?(?:"""|$)|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`?)|\b(\d[\d_.]*(?:e[+-]?\d+)?\w*)\b|\b([A-Za-z_]\w*)\b(\s*\()?/g;
const known = new Set(WORDS);
function paint(code) {
  if (code.length > 60000) return code;
  const out = [];
  let at = 0;
  for (const m of code.matchAll(TOKEN)) {
    const [all, comment, string, number, word, paren] = m;
    const kind = comment
      ? "c"
      : string
        ? "s"
        : number
          ? "n"
          : known.has(word)
            ? "k"
            : paren
              ? "f"
              : "";
    if (!kind) continue;
    if (m.index > at) out.push(code.slice(at, m.index));
    const text = kind === "f" || kind === "k" ? word : all;
    out.push(html`<span class=${`k-${kind}`}>${text}</span>`);
    at = m.index + text.length;
  }
  out.push(code.slice(at));
  return out;
}
export const Code = ({ code, lang }) => html`<figure class="code">
  <figcaption>
    <span>${lang || "text"}</span><${CopyButton} text=${code} label="Copy code" />
  </figcaption>
  <pre tabindex="0"><code>${paint(code)}</code></pre>
</figure>`;

const LIST = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const cells = (row) =>
  row
    .trim()
    .replace(/^\||\|$/g, "")
    .split(/(?<!\\)\|/)
    .map((c) => c.trim().replace(/\\\|/g, "|"));

function blocks(lines, depth = 0) {
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    let m;
    if (!line.trim()) {
      i++;
    } else if ((m = /^\s*(`{3,}|~{3,})\s*([^\s`]*)/.exec(line))) {
      const body = [];
      const indent = line.match(/^\s*/)[0].length;
      const end = new RegExp(`^\\s*${m[1][0]}{${m[1].length},}\\s*$`);
      for (i++; i < lines.length && !end.test(lines[i]); i++)
        body.push(lines[i].replace(new RegExp(`^\\s{0,${indent}}`), ""));
      i++;
      out.push(html`<${Code} code=${body.join("\n")} lang=${m[2]} />`);
    } else if ((m = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/.exec(line))) {
      // The page owns h1 and h2.
      const tag = `h${Math.min(6, m[1].length + 2)}`;
      out.push(html`<${tag}>${inline(m[2])}<//>`);
      i++;
    } else if (/^\s{0,3}([-*_])(\s*\1){2,}\s*$/.test(line)) {
      out.push(html`<hr />`);
      i++;
    } else if (/^\s{0,3}>/.test(line)) {
      const body = [];
      while (i < lines.length && lines[i].trim() && (/^\s{0,3}>/.test(lines[i]) || body.length))
        body.push(lines[i++].replace(/^\s{0,3}>\s?/, ""));
      out.push(html`<blockquote>${depth < 6 ? blocks(body, depth + 1) : body.join("\n")}</blockquote>`);
    } else if (LIST.test(line)) {
      const [, pad, mark] = LIST.exec(line);
      const ordered = /\d/.test(mark);
      const items = [];
      while (i < lines.length) {
        const item = LIST.exec(lines[i]);
        if (item && item[1].length <= pad.length + 1 && /\d/.test(item[2]) === ordered) {
          items.push([item[3]]);
          i++;
        } else if (!lines[i].trim()) {
          const next = lines[i + 1];
          if (!next || !(LIST.test(next) || /^\s{2,}\S/.test(next))) break;
          items.at(-1).push("");
          i++;
        } else if (/^\s/.test(lines[i]) && lines[i].search(/\S/) > pad.length) {
          items.at(-1).push(lines[i++].slice(Math.min(lines[i - 1].search(/\S/), pad.length + mark.length + 1)));
        } else break;
      }
      const tag = ordered ? "ol" : "ul";
      out.push(html`<${tag} start=${ordered ? parseInt(mark) : undefined}>
        ${items.map((body) => {
          const task = /^\[([ xX])\]\s+/.exec(body[0]);
          if (task) body[0] = body[0].slice(task[0].length);
          const content =
            body.length === 1 ? inline(body[0]) : depth < 6 ? blocks(body, depth + 1) : body.join("\n");
          return html`<li class=${task && "task"}>
            ${task && html`<input type="checkbox" disabled checked=${task[1] !== " "} />`}${content}
          </li>`;
        })}
      <//>`);
    } else if (line.includes("|") && /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/.test(lines[i + 1] || "")) {
      const head = cells(line);
      const align = cells(lines[i + 1]).map((c) =>
        c.endsWith(":") ? (c.startsWith(":") ? "center" : "right") : undefined,
      );
      const rows = [];
      for (i += 2; i < lines.length && lines[i].includes("|"); i++) rows.push(cells(lines[i]));
      const cell = (tag) => (c, k) =>
        html`<${tag} style=${{ textAlign: align[k] }}>${inline(c)}<//>`;
      out.push(html`<div class="table" tabindex="0">
        <table>
          <thead>
            <tr>
              ${head.map(cell("th"))}
            </tr>
          </thead>
          <tbody>
            ${rows.map((r) => html`<tr>${head.map((_, k) => cell("td")(r[k] || "", k))}</tr>`)}
          </tbody>
        </table>
      </div>`);
    } else {
      const body = [line];
      for (
        i++;
        i < lines.length &&
        lines[i].trim() &&
        !/^\s*(`{3,}|~{3,})|^\s{0,3}(#{1,6}\s|>)/.test(lines[i]) &&
        !LIST.test(lines[i]);
        i++
      )
        body.push(lines[i]);
      const text = body.join("\n");
      out.push(html`<p>${inline(text)}</p>`);
    }
  }
  return out;
}

export function Markdown({ text }) {
  return html`<div class="prose">${blocks(text.replace(/\r\n?/g, "\n").split("\n"))}</div>`;
}
