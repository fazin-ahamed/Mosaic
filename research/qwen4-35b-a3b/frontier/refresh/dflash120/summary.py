"""Pool full, uninstrumented five-request trials after serial checks."""
import json
import os
import sys
from pathlib import Path

from compare import compare, read, CONTROL

out=Path(os.environ['H2_OUTPUT_DIR'])
reference=read(out.parent/sys.argv[1])
original={x['task']:x for x in read(CONTROL)}
original['code']=json.loads((CONTROL/'code.json').read_text())
if [x['task'] for x in reference]!=list(original) or not all(x['logits'] for x in reference):
    raise ValueError('expected the full serial audit')
trials={}
for tag in sys.argv[2:]:
    folder=out.parent/tag
    rows=read(folder)
    report=compare(reference,rows,original)
    if tag in trials or any(x['logits'] for x in rows) or any(
            not (x['same_ids'] and x['same_routes'] and x['same_weights']) for x in report['checks']):
        raise ValueError(f'invalid timing run {tag}')
    guard=json.loads((folder/'supervisor.json').read_text())
    samples=[json.loads(line) for line in (folder/'supervisor_samples.jsonl').read_text().splitlines()]
    trials[tag]=dict(**report['totals'],per_request=[x['tok_s'] for x in rows],
        peak_host_gib=guard['cgroup_memory_peak_gib'],swap_bytes=guard['cgroup_swap_peak_bytes'],
        peak_whole_gpu_mib=max(x['gpu_mem_used_bytes'] for x in samples)/2**20,
        worker_wall_s=guard['wall_s'])
if not trials: raise ValueError('provide at least one timed run')
tokens=sum(x['visible'] for x in trials.values())
seconds=sum(x['decode_s'] for x in trials.values())
cycles=sum(x['cycles'] for x in trials.values())
rate=tokens/seconds
result=dict(trials=trials,visible=tokens,decode_s=seconds,tok_s=rate,
            gain_over_prior_percent=100*(rate/75.14-1),cycle_ms=seconds*1000/cycles,
            target_cycle_ms=tokens*1000/(120*cycles),remaining_ms_per_token=1000/rate-1000/120)
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='trials'}))
