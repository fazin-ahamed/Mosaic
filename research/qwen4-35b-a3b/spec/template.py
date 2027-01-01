"""Plain text subset of the pinned Qwen4 template with reasoning disabled."""


def render(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Missing conversation")
    parts = ["<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"]
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Invalid message")
        role, body = message.get("role"), message.get("content")
        if role not in ("user", "assistant", "system") or not isinstance(body, str) or "<|" in body:
            raise ValueError("DFlash2 accepts plain text messages only")
        if role == "assistant":
            body = "<think></think>" + body.strip()
        parts.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
    if messages[-1]["role"] != "user":
        raise ValueError("Expected a user turn")
    parts.append("<|im_start|>assistant\n<think></think>")
    return "".join(parts)
