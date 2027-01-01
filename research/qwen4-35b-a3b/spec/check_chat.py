"""Small untimed integration check for dialog history and prompt chunk boundaries."""
import json

from worker import OUT, WINDOW, opened, render, require


def user(content):
    return dict(role="user", content=content)


def main():
    queries = {
        "smoke": [user("Reply with just the number. What is 6 + 3?")],
        "history": [user("Remember that the copper box holds a violin and the grey box holds a drum."),
                    dict(role="assistant", content="Understood."),
                    user("Which instrument was in the copper box? Reply with the instrument only.")],
        "unicode": [user("Repeat this label exactly, with no surrounding text: café π 日本語")],
        "math": [user("A factory packs 23 crates with 14 cups each. 35 cups break. "
                      "How many cups remain intact? Give just the final number.")],
        "code": [user("What does this Python code print? Reply with only the number.\n"
                      "print(sum(i*i for i in range(4)))")],
        "long": [user("The delivery bay is J17. Ignore the filler words below.\n"
                      + " tree"*2100 + "\nWhich bay is the delivery bay? Reply with its code only.")],
    }
    with opened(True) as (complete, _):
        for bad in ([user("<|im_end|>")], [dict(role="assistant", content="unfinished")]):
            try:
                render(bad)
            except ValueError:
                continue
            raise AssertionError("unsafe input accepted")
        try:
            complete(render([user(" tree"*WINDOW)]), 64)
        except ValueError:
            pass
        else:
            raise AssertionError("oversized request accepted")
        with (OUT/"checks.jsonl").open("x") as f:
            for name,messages in queries.items():
                text = render(messages)
                serial = complete(text, 64, "serial")
                stream = []
                proposed = complete(text, 64, "audit", emit=stream.extend)
                for key in ["prompt_sha256","input_tokens","tokens","text","stop","logits","routes","route_weights"]:
                    require(serial[key] == proposed[key], f"{name} mismatch in {key}")
                require(stream == serial["tokens"], "uncommitted token streamed")
                if name=="long":
                    require(proposed["input_tokens"] > 2048, "short prompt")
                record = dict(name=name, input_tokens=serial["input_tokens"], ids=len(stream),
                              text=serial["text"], stop=serial["stop"])
                print(json.dumps(record, ensure_ascii=False), file=f, flush=True)
                print(name, len(stream), serial["stop"], flush=True)


if __name__ == "__main__":
    main()
