"""Run with a local, single-slot Mosaic multicast server already started."""
from pathlib import Path
import argparse, hashlib, json, os, urllib.request
parser = argparse.ArgumentParser()
parser.add_argument('log', type=Path)
parser.add_argument('--reverse', action='store_true')
parser.add_argument('--holdout', action='store_true')
args = parser.parse_args()
prompts = json.loads(Path(__file__).with_name('holdout.json' if args.holdout else 'prompts.json').read_text())
url = 'http://127.0.0.1:%d/v1/chat/completions' % int(os.getenv('PORT','8080'))

def request(prompt, count):
    payload = dict(messages=[dict(role='user',content=prompt)], temperature=0,
                   seed=42, max_tokens=count, ignore_eos=True, cache_prompt=False,
                   chat_template_kwargs=dict(enable_thinking=False))
    req = urllib.request.Request(url, json.dumps(payload).encode(),
                                 {'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)

elapsed = 0
with args.log.open('x') as log:
    request('Describe an apple.', 32)
    order = list(range(len(prompts)))
    if args.reverse:
        order.reverse()
    for i in order:
        row = request(prompts[i],160)
        stats = row['timings']
        if stats['predicted_n'] != 160 or stats.get('cache_n',0):
            raise RuntimeError('Unexpected token count or prompt reuse')
        elapsed += stats['predicted_ms']
        digest = hashlib.sha256(row['choices'][0]['message']['content'].encode()).hexdigest()
        print(json.dumps(dict(i=i, sha256=digest, timings=stats)),file=log,flush=True)
print(f'{len(order)*159000/elapsed:.2f} output tokens/s')
