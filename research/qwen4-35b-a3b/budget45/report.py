"""Aggregate hardware trials. Use live.py report via run.sh for guarded analysis."""
from pathlib import Path
import json
import os

import numpy as np

def summary(paths,reference):
    rows={}
    timings=[]
    device=host=rss=0
    for path in paths:
        guard=json.loads((path/'supervisor.json').read_text())
        assert guard['exit_code']==0 and not guard['stopped_reason']
        host=max(host,guard['cgroup_memory_peak_gib'])
        rss=max(rss,guard['worker_peak_rss_gib'])
        device=max(device,max(json.loads(x)['gpu_mem_used_bytes'] for x in (path/'supervisor_samples.jsonl').read_text().splitlines()))
        for line in (path/'outputs.jsonl').read_text().splitlines():
            r=json.loads(line)
            i=r['case']
            assert i not in rows
            rows[i]=r
            r['source']=path.name
            trace=np.load(path/f'trace{i}.npz')
            assert trace['ids'].shape == (r['steps'],40,8)
            r.setdefault('policy','uncertainty')
            retried=(trace['stats'][:,1]>0) & (r['policy']=='uncertainty')
            r['read_steps']=int((trace['stats'][:,1]>0).sum())
            assert retried.sum()==r['replays'] and np.isclose(trace['step_s'].sum(),r['decode_s'])
            timings.append((retried,trace['step_s']))
            prompt=np.load(path/f'plan{i}.npz')
            r['prompt_tokens']=len(prompt['tok'])
            r['prefill_s']=float(prompt['prefill_s'])
            if 'prefill_bytes' in prompt:
                r['prefill_disk_bytes']=int(prompt['prefill_bytes'])
            assert len(r['tokens'])==r['steps']+1
            if reference:
                gold=json.loads(reference.read_text().splitlines()[i])
                assert gold['task']==i and gold['rep']==gold['depth']==0 and gold['timing']['prompt_n']==r['prompt_tokens']
                assert len(gold['ids'])>=len(r['tokens'])
                matches=[a==b for a,b in zip(r['tokens'],gold['ids'])]
                if r['serial_agree'] is None:
                    r['first_difference_1based']=next((k for k,ok in enumerate(matches,1) if not ok),None)
                else:
                    assert r['serial_agree']==sum(matches)
                    r['decode_matches']=sum(matches[1:])
            del r['tokens'],r['content']
    assert rows
    policy,={r['policy'] for r in rows.values()}
    def total(k):
        return sum(r[k] for r in rows.values())
    steps=total('steps')
    if not steps: raise ValueError('no continuation steps to measure')
    retry,gaps=map(np.concatenate,zip(*timings))
    result=dict(cases=rows,policy=policy,steps=steps,decisions=steps*40*8,read_steps=total('read_steps'),
                peak_cgroup_gib=host,peak_worker_rss_gib=rss,peak_device_gib=device/2**30,
                max_expert_gib=max(r['expert_bytes'] for r in rows.values())/2**30,
                replays=total('replays'),replay_rate=total('replays')/steps,read_mb_step=total('read_bytes')/steps/1e6,
                level_hits=np.sum([r['level_hits'] for r in rows.values()],axis=0).tolist(),
                disk_mb_step=total('disk_read_bytes')/steps/1e6,
                mean_setup_s=total('setup_s')/len(rows),mean_prefill_s=total('prefill_s')/len(rows),
                winner_changes=total('winner_changes') if policy=='uncertainty' else None)
    if all(r.get('mapped_weight_bytes') for r in rows.values()):
        result['max_mapped_gib']=max(r['mapped_weight_bytes'] for r in rows.values())/2**30
        result['graph_replays']=total('graph_replays') if 'graph_replays' in next(iter(rows.values())) else None
    if all(r['decode_tok_s'] for r in rows.values()):
        result.update(pooled_tok_s=steps/total('decode_s'),median_tok_s=float(np.median([r['decode_tok_s'] for r in rows.values()])))
        for label,mask in [('replayed',retry),('single_pass',~retry)]:
            if mask.any(): result[label+'_mean_ms']=float(gaps[mask].mean()*1000)
    if all(r['serial_agree'] is not None for r in rows.values()):
        result.update(agreement=total('serial_agree')/(steps+len(rows)),correct=total('serial_agree'))
        if reference: result.update(decode_matches=total('decode_matches'),decode_agreement=total('decode_matches')/steps)
    output=json.dumps(result,indent=2,allow_nan=False)
    (Path(os.environ['H2_OUTPUT_DIR'])/'summary.json').write_text(output)
    print(output)


def compare(paths, baseline):
    """Validate complete matched passes before pooling their timings."""
    def read(path):
        guard=json.loads((path/'supervisor.json').read_text())
        assert guard['exit_code']==0 and not guard['stopped_reason']
        rows=[json.loads(line) for line in (path/'outputs.jsonl').read_text().splitlines()]
        assert [r['case'] for r in rows]==list(range(4))
        for r in rows:
            assert r['policy']=='router' and r['serial_agree'] is None and not r['verified']
            assert r['steps']==99 and len(r['tokens'])==100 and r['expert_bytes']<=4608<<20
            assert r['decode_s']>0 and r['replays']==0
        return rows

    assert paths and len(set(p.resolve() for p in paths))==len(paths)
    gold=read(baseline)
    assert not any(r.get('mapped_weight_bytes') for r in gold)
    runs=[]
    passes=[]
    for path in paths:
        actual=read(path)
        for i,(a,b) in enumerate(zip(actual,gold)):
            assert a['mapped_weight_bytes']>0 and a['graph_replays']>0
            for name in ('tokens','expert_bytes','read_bytes','level_hits','admitted'):
                assert a[name]==b[name], (path,i,name)
            for stem,keys in [('plan',('tok','first','levels','mass','ids','weights')),
                              ('trace',('ids','weights','stats','levels'))]:
                file=f'{stem}{i}.npz'
                with np.load(path/file) as trial,np.load(baseline/file) as ref:
                    for key in keys:
                        x,y=trial[key],ref[key]
                        assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),(path,file,key)
                    if stem=='trace':
                        assert np.isclose(trial['step_s'].sum(),a['decode_s'])
        runs+=actual
        passes.append(dict(run=path.name,pooled_tok_s=396/sum(r['decode_s'] for r in actual)))
    def per_step(rows,field):
        return sum(r[field] for r in rows)/sum(r['steps'] for r in rows)
    disk=per_step(runs,'disk_read_bytes')
    rates=[r['decode_tok_s'] for r in runs]
    result=dict(baseline=baseline.name,passes=passes,ids_matched=len(runs)*100,
                route_decisions_matched=len(runs)*99*40*8,
                pooled_tok_s=1/per_step(runs,'decode_s'),baseline_tok_s=1/per_step(gold,'decode_s'),
                min_tok_s=min(rates),max_tok_s=max(rates),median_tok_s=float(np.median(rates)),
                step_speedup=per_step(gold,'decode_s')/per_step(runs,'decode_s'),
                disk_bytes_per_step=disk,baseline_disk_bytes_per_step=per_step(gold,'disk_read_bytes'),
                disk_reduction_percent=100*(1-disk/per_step(gold,'disk_read_bytes')))
    output=json.dumps(result,indent=2,allow_nan=False)
    (Path(os.environ['H2_OUTPUT_DIR'])/'comparison.json').write_text(output)
    print(output)
