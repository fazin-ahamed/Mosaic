"""Compare committed output IDs against an independently generated width-one trace."""
import argparse
import json
import os
from pathlib import Path

OUT=Path(os.environ['H2_OUTPUT_DIR'])
CONTROL=OUT.parent.parent/'run-20261230-project100/resumeControl'

def read(folder):
    status=json.loads((folder/'supervisor.json').read_text())
    if status['exit_code'] or status['stopped_reason']:
        raise ValueError(f'incomplete worker {folder.name}')
    return [json.loads(line) for line in (folder/'answers.jsonl').read_text().splitlines()]

def compare(reference, run, original):
    if len(reference)!=len(run) or not run:
        raise ValueError('unequal run lengths or no results')
    checks=[]
    for a,b in zip(reference,run):
        if a['speculation'] is not None or b['speculation'] is None:
            raise ValueError('expected serial reference and speculative candidate')
        task=a['task']
        if any(a[key]!=b[key] for key in ('task','prompt_sha256','input_tokens')):
            raise ValueError('different prompts')
        prev=original[task]
        if a['prompt_sha256']!=prev['prompt_sha256']:
            raise ValueError('different archive')
        match=a['tokens']==b['tokens'] and a['stop']==b['stop']
        logits=None
        if a['logits'] and b['logits']:
            logits=(match and len(a['logits'])==len(a['tokens']) and a['logits']==b['logits'])
        same_weights=None
        if 'route_weights' in a and 'route_weights' in b:
            same_weights=a['route_weights']==b['route_weights']
        spec=b['speculation']
        if spec and (len(b['tokens'])-1!=spec['accepted']+spec['cycles']
                     or spec['target_rows']-spec['rollback_rows']!=len(b['tokens'])-1):
            raise ValueError('invalid speculative counters')
        checks.append(dict(task=task,ids=len(b['tokens']),same_ids=match,
                           same_routes=a['routes']==b['routes'],same_weights=same_weights,same_logits=logits,
                           previous_server=b['tokens']==prev['tokens'],tok_s=b['tok_s']))
    totals={key:sum(x[key] for x in run) for key in ('visible','decode_s')}
    totals['tok_s']=totals['visible']/totals['decode_s']
    if run[0]['speculation']:
        for key in ('cycles','proposed','accepted','target_rows','rollback_rows','draft_s'):
            totals[key]=sum(x['speculation'][key] for x in run)
        for key in ('copy_cycles','copy_accepted'):
            totals[key]=sum(x['speculation'].get(key,0) for x in run)
    totals['swap_bytes_each_way']=sum(x['swap_bytes'] for x in run)
    return dict(checks=checks,totals=totals)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('reference')
    parser.add_argument('run')
    args=parser.parse_args()
    original={x['task']:x for x in read(CONTROL)}
    original['code']=json.loads((CONTROL/'code.json').read_text())
    run=read(OUT.parent/args.run)
    tasks={row['task'] for row in run}
    reference=[row for row in read(OUT.parent/args.reference) if row['task'] in tasks]
    report=compare(reference,run,original)
    for row in report['checks']: print(row)
    print(report['totals'])
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    if any(not x['same_ids'] or not x['same_routes'] or x['same_weights'] is False or
           x['same_logits'] is False for x in report['checks']):
        raise SystemExit('serial comparison failed')
