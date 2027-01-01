"""Fresh process per mode. Count only committed post-first-token decode."""
import hashlib,json,os,platform,re,subprocess,sys,time
from pathlib import Path
from importlib.metadata import version
here=Path(__file__).resolve().parent

def io_sample(*,footprint=False):
    if sys.platform!='darwin':return None
    import ctypes as c
    # Darwin sys/resource.h, rusage_info_v2. UUID followed by 18 uint64s.
    info=(c.c_uint64*20)()
    if c.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage(os.getpid(),2,c.byref(info))!=0:return None
    # UUID occupies words 0 and 1. Page-ins are word 6, physical footprint is 9.
    return (info[18],info[9]) if footprint else (info[18],info[6],info[9])

def run(path):
    from mlx_rows import main
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from engine import Engine
    from direct import Direct
    from experts import Routed
    from verified import generate
    step=16
    if os.getenv('MOSAIC_TEST')=='window' or (
            os.getenv('MOSAIC_TEST')=='direct8' and path.stem!='stock'):
        from window import prompt_step
        step=prompt_step()
    model,tok,_=main(benchmark=True)
    routed=[l.mlp.switch_mlp for l in model.model.layers
             if isinstance(getattr(l.mlp,'switch_mlp',None),Routed)]
    engines=[e for e in routed if isinstance(e,Engine)]
    counters=[getattr(e,'_route',None) or e for e in engines]
    queued=any(a is not b for a,b in zip(counters,engines))
    direct=[e for e in routed if isinstance(e,Direct)]
    stationary = path.stem in ("stationary","stationary-draft","stationary-ane")
    if stationary:
        from stationary import Stationary
        if len(engines)!=40 or not all(isinstance(e,Stationary) for e in engines):
            raise RuntimeError("Expected 40 stationary layers")
    if path.stem in ('direct','direct8','fused') and len(direct)!=40:raise RuntimeError('Expected 40 direct layers')
    if path.stem in ('slots','bounded','parallel','packet4','pipeline','duplex','duplex4','window','window8') and len(engines)!=40:
        raise RuntimeError('No custom engine layers')
    if path.stem in ('stationary-draft','stationary-ane','hyperstream','slots','packet4','duplex4','window8','direct8'):
        from apple import attach
        drafter=attach(model)
        if path.stem=='stationary-ane' or (drafter.pages is not None and os.getenv('MOSAIC_DRAFT_ANE')=='1'):
            import numpy as np
            from ane_head import compute_plan
            if drafter.projector is None:
                raise RuntimeError("Core ML draft projection unavailable")
            probe=dict(plan=compute_plan(drafter.projector.model),placement="unverified",
                       impulse_max_abs=drafter.projector.check_layout(np.asarray(drafter.w['fc.weight'].astype(mx.float16))))
            path.with_name('draft-projection.json').write_text(json.dumps(probe,indent=2)+'\n')
    prompts=json.loads((here.parent/'multicast/holdout.json').read_text())
    length=int(os.getenv('MOSAIC_PROMPT_TOKENS','0'))
    duplex4=os.getenv('MOSAIC_TEST')=='duplex4'
    if length not in (0,2048,8192,65536) and not (duplex4 and length==130560):
        raise ValueError('Invalid benchmark length')
    if length:
        if not duplex4 and os.getenv('MOSAIC_TEST') not in ('direct8','stationary','stationary-ane'):
            raise ValueError('Long comparison requires direct8, stationary or duplex4')
        # Fixed public code context. No generated completions or answer keys.
        source=tok.encode((here/'verified.py').read_text(),add_special_tokens=False)
        if not source:raise ValueError('Empty source context')
    parity=stationary or path.stem in ('paired','bounded','parallel','packet4','pipeline','duplex','duplex4','window','window8','direct8') or (
        path.stem=='direct' and os.getenv('MOSAIC_TEST')=='direct8')
    if parity:
        baseline_tokens=[None]+[json.loads(line)['token_ids'] for line in path.with_name('stock.jsonl').read_text().splitlines()]
    with path.open('x') as f:
        for i,p in enumerate(['Describe an apple.']+prompts):
            prompt=tok.apply_chat_template([{'role':'user','content':p}],tokenize=True,
                        add_generation_prompt=True,enable_thinking=False)
            if i and length:
                if len(prompt)>=length:raise ValueError('Prompt exceeds requested length')
                prompt=(source*(1+length//len(source)))[:length-len(prompt)]+list(prompt)
                assert len(prompt)==length
            limit=512 if i else 8
            if stationary:
                uses=sum(e.calls for e in engines)
                fallback=sum(e.fallbacks for e in engines)
            fused=sum(e.fused_calls for e in direct)
            calls=sum(e.calls for e in direct)
            streamed=sum(e.streamed for e in routed)
            fences=sum(getattr(e,'reader_fences',0) for e in engines)
            packets=sum(getattr(e,'shared_packets',0) for e in engines)
            saved=sum(getattr(e,'saved_rows',0) for e in engines)
            fill=sum(getattr(e,'fill_time',0) for e in engines)
            route=sum(getattr(e,'route_time',0) for e in engines)
            requests=sum(e.requests for e in counters)
            hits=sum(e.hits for e in counters)
            samples=[io_sample()]
            if path.stem in ('stationary-draft','stationary-ane','hyperstream','slots','packet4','duplex4','window8','direct8'):
                tokens,stats=generate(model,tok,prompt,limit,4 if path.stem in ('packet4','duplex4') else 8,path.stem in ('window8','direct8'),drafter,prefill_step=step,on_first=lambda:samples.append(io_sample()))
            else:
                tokens=[]
                begin=time.perf_counter()
                for token,_ in generate_step(mx.array(prompt,dtype=mx.int32),model,max_tokens=limit,prefill_step_size=step):
                    if not tokens:
                        samples.append(io_sample())
                        start=time.perf_counter()
                    tokens.append(int(token))
                    if token in tok.eos_token_ids or len(tokens)==limit:break
                stats=dict(seconds=time.perf_counter()-start,ttft_seconds=start-begin,prefill_tps=len(prompt)/(start-begin),
                           peak_GB=mx.get_peak_memory()/1e9)
            if not i:continue
            samples.append(io_sample())
            if all(samples):
                stats['sampled_footprint_GB']=max(s[2] for s in samples)/1e9
                for field,(before,first,end) in zip(('disk_bytes','pageins'),zip(*samples)):
                    if before<=first<=end:
                        stats['prefill_'+field]=first-before
                        stats['decode_'+field]=end-first
            stats['random_read']=bool(direct and os.getenv('MOSAIC_RANDOM_READ')=='1')
            stats['prompt_sha256']=hashlib.sha256(json.dumps(list(prompt)).encode()).hexdigest()
            steps=len(tokens)-1-int(tokens[-1] in tok.eos_token_ids)
            if steps<1:raise RuntimeError('No decode interval')
            requests=sum(e.requests for e in counters)-requests
            hits=sum(e.hits for e in counters)-hits
            streamed=sum(e.streamed for e in routed)-streamed
            fused=sum(e.fused_calls for e in direct)-fused
            calls=sum(e.calls for e in direct)-calls
            if direct and (not calls or (path.stem=='fused' and not fused)):
                raise RuntimeError('Direct dispatch missing')
            row=dict(prompt_tokens=len(prompt),prefill_step=step,reader_fences=sum(getattr(e,'reader_fences',0) for e in engines)-fences,
                     fill_seconds=sum(getattr(e,'fill_time',0) for e in engines)-fill,
                     route_wait_seconds=sum(getattr(e,'route_time',0) for e in engines)-route,direct_calls=calls,fused_calls=fused,streamed_experts=streamed,prompt=i,steps=steps,token_ids=tokens,sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                     overflow_total=sum(e.overflow for e in engines),requests=requests,hits=hits,logical_fill_bytes=(streamed+requests-hits)*1769472,**stats)
            if stationary:
                row.update(stationary_calls=sum(e.calls for e in engines)-uses,
                           fallback_calls=sum(e.fallbacks for e in engines)-fallback,
                           cached_bytes=sum(len(e._cache)*e.expert_bytes for e in engines))
                if not row['stationary_calls'] or any(not e.checked or not e.enabled for e in engines):
                    raise RuntimeError("Stationary dispatch unavailable or failed the shadow comparison")
            row.update(shared_packets=sum(getattr(e,'shared_packets',0) for e in engines)-packets,
                       saved_rows=sum(getattr(e,'saved_rows',0) for e in engines)-saved)
            if queued:row.update(queued_routes=True,fill_seconds=None,route_wait_seconds=None)
            if path.stem in ('window','window8'):
                row.update(lend=queued and os.getenv('MOSAIC_LEND')=='1',
                           paired_q4=os.getenv('MOSAIC_PAIR_Q4')=='1',
                           down_ahead=queued and os.getenv('MOSAIC_DOWN_AHEAD')=='1',
                           repair_rows=path.stem=='window8' and os.getenv('MOSAIC_REPAIR_ROWS')=='1',
                           lookahead=path.stem=='window8' and os.getenv('MOSAIC_LOOKAHEAD')=='1',
                           prefix_cost=path.stem=='window8' and os.getenv('MOSAIC_PREFIX_COST')=='1')
            print(json.dumps(row),file=f,flush=True)
            if parity and tokens!=baseline_tokens[i]:
                j=next((j for j,(u,v) in enumerate(zip(tokens,baseline_tokens[i])) if u!=v),min(len(tokens),len(baseline_tokens[i])))
                raise RuntimeError(f'Stock parity failed on prompt {i}, token index {j}. Stop.')
            print(path.stem,i,round(steps/row['seconds'],2),'tokens/s',flush=True)
        if engines and not row['requests']:raise RuntimeError('Decode path did not execute')

def score(rows,baseline):
    if len(rows)!=6 or [r['prompt'] for r in rows]!=list(range(1,7)):raise ValueError('Incomplete run')
    if len(baseline)!=6 or any(a.get('prompt_sha256')!=b.get('prompt_sha256') for a,b in zip(rows,baseline)):
        raise ValueError('Unmatched input prompts')
    matched=sum((a['sha256'],a['steps'])==(b['sha256'],b['steps']) for a,b in zip(rows,baseline))
    total=sum(x['steps'] for x in rows)
    seconds=sum(x['seconds'] for x in rows)
    rate=total/seconds
    timings={}
    if all('prompt_tokens' in x for x in rows):
        timings['prefill_tps']=sum(x['prompt_tokens'] for x in rows)/sum(x['prompt_tokens']/x['prefill_tps'] for x in rows)
        timings['peak_mlx_GB']=max(x['peak_GB'] for x in rows)
        if all('sampled_footprint_GB' in x for x in rows):
            timings['sampled_footprint_GB']=max(x['sampled_footprint_GB'] for x in rows)
        timings['min_prefill_tps']=min(x['prefill_tps'] for x in rows)
        timings['coreml_draft_rows']=sum(x.get('coreml_draft_rows',0) for x in rows)
        timings['coreml_failures']=sum(x.get('coreml_failures',0) for x in rows)
        timings['reduced_draft_rows']=sum(x.get('reduced_draft_rows',0) for x in rows)
        if 'offered' in rows[0]:
            for field in ('offered','accepted','draft_seconds','verify_seconds','repair_seconds','copy_packets','copy_accepted',
                          'coreml_late_rows','page_packets','full_packets','page_misses','draft_head_rows','top_packets'):
                timings[field]=sum(x.get(field,0) for x in rows)
            timings['acceptance']=timings['accepted']/max(1,timings['offered'])
        timings['request_tps']=total/(seconds+sum(x['prompt_tokens']/x['prefill_tps'] for x in rows))
    packets=sum(sum(x.get('packets',{}).values()) for x in rows)
    if all('decode_disk_bytes' in x for x in rows):
        mb=sum(x['decode_disk_bytes'] for x in rows)/1e6
        timings['process_MB_per_step']=mb/total
        if packets:timings['process_MB_per_packet']=mb/packets
    if packets:
        timings.update(committed_per_packet=total/packets,ms_per_packet=1000*seconds/packets,
                       budget_ms_at_150=1000*total/(150*packets))
    slowest=min(x['steps']/x['seconds'] for x in rows)
    minimum=256 if os.getenv('MOSAIC_TEST') in ('stationary','stationary-ane') else 128
    eligible=matched==6 and min(x['steps'] for x in rows)>=minimum
    divergences={}
    for a,b in zip(rows,baseline):
        if a['sha256']!=b['sha256'] and 'token_ids' in a and 'token_ids' in b:
            pairs=zip(a['token_ids'],b['token_ids'])
            divergences[a['prompt']]=next((j for j,(u,v) in enumerate(pairs) if u!=v),
                                            min(len(a['token_ids']),len(b['token_ids'])))
    return dict(tps=rate,min_steps_required=minimum,first_difference=divergences,passed100=eligible and slowest>=100,min_tps=slowest,steps=total,matched=matched,passed150=eligible and slowest>=150,
                passed=eligible and slowest>=200,**timings)

def swap_mib():
    line=subprocess.check_output(['sysctl','-n','vm.swapusage'],text=True)
    value=re.search(r'used\s*=\s*([0-9.]+)([MGT])',line)
    if not value:raise RuntimeError('Cannot monitor swap: '+line)
    return float(value[1])*{'M':1,'G':1024,'T':1048576}[value[2]]

def guarded(cmd,env,path):
    start=swap_mib()
    peak=start
    with path.open('x') as log,subprocess.Popen(cmd,env=env) as worker:
        try:
            while worker.poll() is None:
                used=swap_mib()
                peak=max(peak,used)
                print(time.time(),used,file=log,flush=True)
                if used-start>=2048:raise RuntimeError('Swap grew by 2 GiB. Stopping benchmark.')
                try:worker.wait(timeout=2)
                except subprocess.TimeoutExpired:pass
            if worker.returncode:raise subprocess.CalledProcessError(worker.returncode,cmd)
            return max(peak,swap_mib())-start
        finally:
            if worker.poll() is None:
                worker.terminate()
                try:worker.wait(timeout=5)
                except subprocess.TimeoutExpired:worker.kill()

def page_result(mode, rows, baseline):
    result=score(rows,baseline)
    if result['matched']!=6 or any(r['token_ids']!=b['token_ids'] for r,b in zip(rows,baseline)):
        raise RuntimeError('Token mismatch')
    if mode=='prefix' and not result['reduced_draft_rows']:raise RuntimeError('Unused prefix control')
    if mode in ('mlx','metal','hybrid','combined','hybrid-combined'):
        backend='mlx' if mode=='mlx' else 'metal'
        if not all(r.get('draft_head_backend')==backend and r.get('page_packets',0)>0 for r in rows):
            raise RuntimeError('Missing draft head dispatch')
    if mode.endswith('combined'):
        if not all(r.get('continuation') and r.get('top_packets',0)==r['page_packets']+r.get('full_packets',0)
                   for r in rows):
            raise RuntimeError('Missing continuation or compact selection')
    if mode.startswith('hybrid') and (result['coreml_failures'] or not all(r.get('coreml_draft_rows',0)>0 for r in rows)):
        raise RuntimeError('Core ML draft projection unused or failed')
    if mode!='stock' and os.getenv('MOSAIC_MLX_ROUTE4')=='1' and not sum(r['shared_packets'] for r in rows):
        raise RuntimeError('No shared expert dispatch')
    return result

def page_matrix(folder, report):
    """Run each variant with a fresh process and the same target, slots and width."""
    hybrid=os.getenv('MOSAIC_DRAFT_ANE')=='1'
    if hybrid:
        from importlib.util import find_spec
        if find_spec('coremltools') is None:raise RuntimeError('Install coremltools in the MLX environment for the Core ML test')
    subprocess.run([sys.executable,str(here/'test_draft_pages.py'),'--metal'],check=True)
    report['prompt_tokens']=int(os.getenv('MOSAIC_PROMPT_TOKENS','0'))
    if hybrid and not report['prompt_tokens']:report['prompt_tokens']=2048
    report['coreml_placement']='unverified' if hybrid else 'disabled'
    modes=['stock','full','prefix','mlx','metal']
    if hybrid:modes.append('hybrid')
    combined_run=os.getenv('MOSAIC_COMBINED')=='1'
    if combined_run:
        modes.append('combined')
        if hybrid:modes.append('hybrid-combined')
    for mode in modes:
        work=folder/mode
        work.mkdir()
        stock=mode=='stock'
        path=work/('stock.jsonl' if stock else 'duplex4.jsonl')
        if not stock:(work/'stock.jsonl').write_bytes((folder/'stock/stock.jsonl').read_bytes())
        backend='metal' if mode.startswith('hybrid') or mode=='combined' else mode if mode in ('metal','mlx') else ''
        combined='1' if mode.endswith('combined') else '0'
        env=dict(os.environ,MOSAIC_MLX='stock' if stock else 'duplex',
                 MOSAIC_DRAFT_PAGES=backend,MOSAIC_DEFER_DRAFT='1',
                 MOSAIC_DRAFT_VOCAB='65536' if mode=='prefix' else '0',
                 MOSAIC_DRAFT_ANE='1' if mode.startswith('hybrid') else '0',
                 MOSAIC_CONTINUATION=combined,MOSAIC_DRAFT_TOP=combined,
                 MOSAIC_PROMPT_TOKENS=str(report['prompt_tokens']))
        growth=guarded([sys.executable,__file__,'--worker',str(path)],env,work/'swap-mib.txt')
        rows=list(map(json.loads,path.read_text().splitlines()))
        if stock:baseline=rows
        result=report[mode]=page_result(mode,rows,baseline)
        result['system_swap_growth_MiB']=growth
        (folder/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        print(mode,result,flush=True)
    if any(report[k]['system_swap_growth_MiB']>0 for k in modes):
        raise SystemExit('System swap grew during comparison. Results are diagnostic only.')
    fastest=max(report[k]['tps'] for k in ('stock','full','prefix'))
    def improves(k):
        controls={'hybrid':['metal'],'combined':['metal'],'hybrid-combined':['metal','hybrid','combined']}
        return all(report[k][metric]>report[base][metric]
                   for base in controls.get(k,()) for metric in ('tps','request_tps'))
    winners=[k for k in modes[3:] if report[k]['passed100'] and report[k]['min_tps']>100
             and report[k]['tps']>fastest and improves(k)]
    report['qualified_modes']=winners
    (folder/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    if combined_run and modes[-1] not in winners:
        raise SystemExit(f'{modes[-1]} missed the comparison gate. Keep stock.')
    if not winners:raise SystemExit('Draft pages missed speed, coverage or parity requirements. Keep stock.')
    print('Passed the speed and greedy checks on this prompt suite only:',winners)
    if hybrid:print('Core ML ran. Device placement still requires a trace.')

def compare(folder):
    from mlx_rows import REV
    from dflash import REV as draft_rev
    def sysctl(key):return subprocess.check_output(['sysctl','-n',key],text=True).strip()
    import mlx.core as mx
    report=dict(device=str(mx.device_info()),chip=sysctl('machdep.cpu.brand_string'),ram_bytes=int(sysctl('hw.memsize')),
                macOS=platform.mac_ver()[0],mlx=version('mlx'),mlx_lm=version('mlx-lm'),
                revision=REV,draft_revision=draft_rev,slots=int(os.environ['MOSAIC_SLOTS']),layers=40)
    bounded=os.getenv('MOSAIC_TEST') in ('bounded','cache4','pipeline','duplex4','window')
    stationary=os.getenv('MOSAIC_TEST') in ('stationary','stationary-ane')
    experiment=bounded or os.getenv('MOSAIC_TEST') in ('direct','direct8')
    modes=('stock','bounded') if bounded else ('stock','direct','fused') if experiment else ('stock','hyperstream','slots')
    if os.getenv('MOSAIC_TEST')=='cache4':modes=('stock','bounded','parallel','packet4')
    if os.getenv('MOSAIC_TEST')=='pipeline':modes=('stock','parallel','pipeline','duplex')
    if os.getenv('MOSAIC_TEST')=='duplex4':modes=('stock','duplex','duplex4')
    route4=os.getenv('MOSAIC_MLX_ROUTE4')=='1'
    if route4:
        if os.getenv('MOSAIC_TEST')!='duplex4':raise ValueError("Route sharing requires duplex4")
        subprocess.run([sys.executable,str(here/'test_route_tiles.py'),'--metal'],check=True)
        report['route4']=True
        modes=('stock','duplex4')
    if os.getenv('MOSAIC_PAGE_BENCH')=='1':
        if os.getenv('MOSAIC_TEST')!='duplex4':raise ValueError('Use pages4')
        return page_matrix(folder,report)
    if os.getenv('MOSAIC_TEST')=='window':modes=('stock','window','window8')
    if os.getenv('MOSAIC_TEST')=='direct8':modes=('stock','direct','direct8')
    if stationary:
        modes=('stock','paired','stationary')
        if os.getenv('MOSAIC_TEST')=='stationary-ane':
            modes+=('stationary-draft','stationary-ane')
    for mode in modes:
        if mode=='fused' or (mode=='direct' and os.getenv('MOSAIC_TEST')=='direct8'):
            subprocess.run([sys.executable,str(here/'test_direct.py'),'--metal'],check=True)
        path=folder/(mode+'.jsonl')
        cmd=[sys.executable,__file__,'--worker',str(path)]
        env=dict(os.environ,MOSAIC_MLX={'slots':'metal','hyperstream':'stock','packet4':'parallel','duplex4':'duplex','window8':'window','direct8':'direct'}.get(mode,mode))
        if stationary:
            if mode.startswith('stationary'):
                env['MOSAIC_MLX']='stationary'
            env['MOSAIC_DRAFT_ANE']='1' if mode=='stationary-ane' else '0'
        if route4 and mode=='duplex4':
            control=folder/'control'
            control.mkdir()
            (control/'stock.jsonl').write_bytes((folder/'stock.jsonl').read_bytes())
            guarded([*cmd[:-1],str(control/path.name)],dict(env,MOSAIC_MLX_ROUTE4='0'),
                    control/'swap-mib.txt')
            report['unshared']=score(list(map(json.loads,(control/path.name).read_text().splitlines())),baseline)
        if stationary or bounded or os.getenv("MOSAIC_TEST")=="direct8":guarded(cmd,env,folder/(mode+'-swap-mib.txt'))
        else:subprocess.run(cmd,check=True,env=env)
        rows=list(map(json.loads,path.read_text().splitlines()))
        if mode=='duplex4' and route4:
            report['shared_packets']=sum(r['shared_packets'] for r in rows)
            report['saved_rows']=sum(r['saved_rows'] for r in rows)
            if not report['shared_packets']:raise RuntimeError('No repeated routes exercised')
        if mode=='stock':baseline=rows
        report[mode]=score(rows,baseline)
        (folder/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        print(mode,report[mode],flush=True)
    if stationary:
        if 'stationary-ane' in report:
            r=report['stationary-ane']
            if not r['coreml_draft_rows'] or r['coreml_failures']:
                raise SystemExit('Core ML draft execution was missing or failed. No placement or speed claim.')
        print('Matched prompts only. Core ML compute-unit preferences do not establish physical placement.')
        return
    if os.getenv('MOSAIC_TEST')=='direct8':
        if int(os.getenv('MOSAIC_DRAFT_VOCAB','0')) and not report['direct8']['reduced_draft_rows']:
            raise SystemExit('Reduced draft head was never used.')
        if os.getenv('MOSAIC_DRAFT_ANE')=='1' and not report['direct8']['coreml_draft_rows']:
            raise SystemExit('No Core ML draft projections used. Check prompt length and 64-row step.')
        if int(os.getenv('MOSAIC_PROMPT_TOKENS','0')) and report['direct8']['min_prefill_tps']<=800:
            raise SystemExit('Long comparison did not exceed 800 prompt tokens/s on every prompt.')
        if not report['direct8']['passed150'] or report['direct8']['tps']<=report['stock']['tps']:
            raise SystemExit('Direct8 missed parity, 150 tok/s or stock speed. Keep stock.')
        return
    if route4:
        result=report['duplex4']
        if result['passed100'] and result['tps']>max(report[k]['tps'] for k in ('stock','unshared')):
            print('Shared expert reads passed token parity, both controls and the 100 tok/s gate.')
            return
        raise SystemExit('Shared expert candidate did not clear every gate. Keep stock.')
    if experiment:
        for mode in modes[1:]:
            if report[mode]['passed100'] and report[mode]['tps']>report['stock']['tps']:
                print(mode,'cleared 100 tok/s and complete parity on this run')
                return
        raise SystemExit('No candidate cleared 100 tok/s, stock speed and parity. Keep stock.')
    print("HyperStream 200 tok/s gate",report["hyperstream"]["passed"],flush=True)
    if not report['hyperstream']['passed']:
        raise SystemExit('200 tok/s and parity gate unmet. Return results for diagnosis.')

if __name__=='__main__':
    if (platform.system(),platform.machine())!=('Darwin','arm64'):
        raise SystemExit('Run on Apple silicon with native arm64 Python')
    if len(sys.argv)==3 and sys.argv[1]=='--worker':
        run(Path(sys.argv[2]))
    else:
        os.environ.pop('Q8_ROWS',None)
        if os.getenv('MOSAIC_TEST')=='window':
            os.environ.pop('MOSAIC_DESKTOP',None)
        stationary=os.getenv('MOSAIC_TEST') in ('stationary','stationary-ane')
        if stationary:
            os.environ.pop('MOSAIC_DESKTOP',None)
            os.environ.setdefault('MOSAIC_SLOTS','8')
            subprocess.run([sys.executable,str(here/'test_stationary.py')],check=True)
        os.environ.update(EXPERT_LAYERS='40',MOSAIC_SLOTS=os.getenv('MOSAIC_SLOTS','64'))
        for test in ('test_rows.py','test_engine.py','test_verified.py','test_integration.py'):
            subprocess.run([sys.executable,str(here/test)],check=True)
        folder=Path('mosaic-mac-'+str(time.time_ns()))
        folder.mkdir()
        print(folder,flush=True)
        if os.getenv('MOSAIC_TEST')=='stationary-ane':
            # The six short prompts may never contain 64 committed prompt taps.
            os.environ.setdefault('MOSAIC_PROMPT_TOKENS','2048')
            for action in ('export','native'):
                subprocess.run([sys.executable,str(here/'ane_head.py'),action,str(folder/'heads')],check=True)
        if os.getenv('MOSAIC_TEST') in ('bounded','cache4','pipeline','duplex4','window'):
            os.environ['MOSAIC_SLOTS']=os.getenv('BOUNDED_SLOTS','16' if os.getenv('MOSAIC_TEST')=='window' else '32')
            if not (0 if os.getenv('MOSAIC_TEST')=='window' else 8)<=int(os.environ['MOSAIC_SLOTS'])<=48:raise ValueError('BOUNDED_SLOTS must be 8..48, or 0..48 for window')
            subprocess.run([sys.executable,str(here/'test_bounded.py')],check=True)
        if stationary or os.getenv('MOSAIC_TEST') in ('direct','direct8','bounded','cache4','pipeline','duplex4','window'):
            compare(folder)
            sys.exit(0)
        with (folder/'kernel.log').open('w') as log:
            probe=subprocess.run([sys.executable,str(here/'multicast.py')],stdout=log,stderr=subprocess.STDOUT)
        if probe.returncode:print('Experimental kernel probe failed. See kernel.log. Using native reductions.')
        compare(folder)
