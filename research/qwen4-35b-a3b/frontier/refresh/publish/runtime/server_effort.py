"""Patch Mosaic's pinned llama.cpp source before building llama-server."""
from pathlib import Path
import sys

PATCHES = [
    ('server-context.cpp', '        {"aliases",  meta.model_aliases},', '''
        {"context_length", meta.slot_n_ctx},
        {"max_model_len", meta.slot_n_ctx},
        {"supported_parameters", json::array({"reasoning_effort", "reasoning_budget_tokens", "max_tokens", "temperature", "top_p"})},
        {"reasoning_effort_levels", json::array({"off", "low", "high", "xhigh"})},'''),
    # The template decides how to reason. Only explicit budgets should cap it.
    ('server-common.cpp', '        if (reasoning_effort == "none" || reasoning_effort == "off") {', """        if (reasoning_effort == "none" || reasoning_effort == "off") {
            inputs.chat_template_kwargs["enable_thinking"] = "false";
            reasoning_effort = "off";"""),
    ('server-common.cpp', '        } else if (!reasoning_effort.empty()) {', """        } else if (reasoning_effort == "low" || reasoning_effort == "high" ||
                   reasoning_effort == "xhigh" || reasoning_effort == "medium") {
            inputs.enable_thinking = true;
            inputs.chat_template_kwargs["enable_thinking"] = "true";
            inputs.chat_template_kwargs["reasoning_effort"] =
                json(reasoning_effort == "medium" ? "high" : reasoning_effort).dump();
        } else if (!reasoning_effort.empty()) {"""),
]


def patch(root):
    server = Path(root) / "tools/server"
    changes = {}
    for filename, anchor, replacement in PATCHES:
        path = server / filename
        src = changes.get(path) or path.read_text()
        if replacement in src:
            continue
        if src.count(anchor) != 1:
            raise SystemExit(f"Unsupported source in {path}. Expected llama.cpp d317870.")
        changes[path] = src.replace(anchor, (anchor if filename == "server-context.cpp" else "") + replacement)
    for path, src in changes.items():
        path.write_text(src)


if __name__ == "__main__":
    patch(sys.argv[1])
