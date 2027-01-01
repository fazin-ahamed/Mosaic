"""Local end-of-window decode and retrieval probe for MSC Unified."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
import urllib.request


def retrieved_key(text, key):
    return re.match(re.escape(key)+r"(?!\d)",text.lstrip()) is not None


def validate(result, length, count):
    if result.get("truncated", True) or result.get("tokens_evaluated") != length:
        raise ValueError("Missing, truncated or mismatched prompt count")
    timing = result["timings"]
    if result.get("tokens_predicted") != count or timing["predicted_n"] != count:
        raise ValueError("Incomplete generation")
    return timing["predicted_per_second"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sizes=p.add_mutually_exclusive_group()
    sizes.add_argument("--smoke", action="store_true")
    sizes.add_argument("--index", action="store_true",help="Exercise long-index dispatch at 8K capacity")
    p.add_argument("--text", type=Path, help="Local UTF-8 document instead of synthetic records")
    pair = p.add_mutually_exclusive_group()
    pair.add_argument("--record", type=Path, help="Write a fresh greedy reference")
    pair.add_argument("--compare", type=Path, help="Require identical prompt and output IDs")
    args = p.parse_args()
    baseline = json.loads(args.compare.read_text()) if args.compare else None
    url = "http://127.0.0.1:"+os.getenv("PORT","8080")
    def request(path, data=None):
        req = urllib.request.Request(url+path, None if data is None else json.dumps(data).encode(),
                                     {"Content-Type":"application/json"})
        return urllib.request.urlopen(req, timeout=86400)
    def encode(text):
        with request("/tokenize",dict(content=text,add_special=False)) as response:
            return json.load(response)["tokens"]

    full=not (args.smoke or args.index)
    length,count,needed=(128,16,512) if args.smoke else (6144,64,8192) if args.index else (130560,256,131072)
    with request("/props") as response:
        cap = json.load(response)["default_generation_settings"]["n_ctx"]
    if cap < needed:
        raise SystemExit(f"Start with CTX={needed} or larger")
    if args.compare and baseline.get("context")!=cap:
        raise ValueError("Reference context differs or is missing. Record a fresh baseline.")
    key = baseline["key"] if args.compare else str(random.SystemRandom().randrange(100000,1000000))
    if not isinstance(key,str) or len(key)!=6 or not key.isascii() or not key.isdigit():
        raise ValueError("Expected a six-digit reference key")
    prefix = encode(f"Remember this archive password: {key}.\n")
    suffix = encode("\nWrite the archive password first, then explain how archives are organized in detail.\nPassword:")
    size = length-len(prefix)-len(suffix)
    rng = random.Random(813)
    text = args.text.read_text() if args.text else ''.join(
        f"Item {i} is stored in room {rng.randrange(100)}, shelf {rng.randrange(80)}.\n"
        for i in range(16 if args.smoke else 800 if args.index else 12000))
    ids = encode(text)
    if len(ids)<size:
        raise SystemExit("Document too short for target length")
    body = dict(prompt=prefix+ids[:size]+suffix,n_predict=count,temperature=0,ignore_eos=True,
                return_progress=True,stream=True,cache_prompt=False)
    start = time.monotonic()
    if args.record or args.compare:
        digest = hashlib.sha256(json.dumps(body["prompt"]).encode()).hexdigest()
        if args.compare and baseline["prompt_sha256"]!=digest:
            raise ValueError("Reference prompt differs")
        body.update(return_progress=False,stream=False,return_tokens=True,seed=42)
        with request("/completion",body) as response:
            result=json.load(response)
        validate(result,length,count)
        ids=result["tokens"]
        timing=result["timings"]
        if not isinstance(ids,list) or any(type(i)!=int or i<0 for i in ids) or len(ids)!=count or timing["cache_n"]!=0 or timing["prompt_n"]!=length or timing["predicted_ms"]<=0:
            raise ValueError("Missing IDs, reused prefix or incomplete timing")
        speed=1000*(count-1)/timing["predicted_ms"]
        retrieved=retrieved_key(result["content"],key)
        same=ids==baseline["tokens"] if args.compare else None
        print(json.dumps(dict(smoke=args.smoke,index_probe=args.index,context=cap,decode_tok_s=speed,retrieved=retrieved,
            identical=same,input_tokens=length,output_tokens=count,timings=timing,
            passed100=bool(same and retrieved and full and speed>=100),
            passed70=bool(same and retrieved and full and speed>=70),
            passed60=bool(same and retrieved and full and speed>=60))))
        if not retrieved:raise SystemExit("Retrieval failed")
        if args.record:
            with args.record.open("x") as f:
                json.dump(dict(key=key,context=cap,prompt_sha256=digest,tokens=ids,timings=timing),f)
        elif not same:
            j=next((i for i,(a,b) in enumerate(zip(ids,baseline["tokens"])) if a!=b),min(len(ids),len(baseline["tokens"])))
            raise SystemExit(f"Greedy output changed at token {j}")
        return
    last = -30
    chunks = []
    result = None
    with request("/completion",body) as response:
        for raw in response:
            if not raw.startswith(b"data:") or raw[5:].strip()==b"[DONE]":
                continue
            event = json.loads(raw[5:])
            if "error" in event:
                raise ValueError(event["error"])
            elapsed = time.monotonic()-start
            if event.get("prompt_progress") and elapsed-last>=30:
                last = elapsed
                print("Prefill",event["prompt_progress"],flush=True)
            chunks.append(event.get("content",""))
            if event.get("stop"):
                result = event
    if not result:
        raise SystemExit("Stream stopped before completion")
    speed = validate(result,length,count)
    print(json.dumps(dict(smoke=args.smoke,index_probe=args.index,context=cap,input_tokens=length,output_tokens=count,
        decode_tok_s=speed,wall_seconds=round(time.monotonic()-start,2),
        retrieved=retrieved_key(''.join(chunks),key),timings=result["timings"]),indent=2))


if __name__ == "__main__":
    main()
