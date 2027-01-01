"""Full-route image chat with the shipped expert bank. Use fast.sh vision."""
import ctypes as ct
import json
import os
from pathlib import Path
import time
import numpy as np

from live import HERE,F,OUT,SHIP,cool,decode,layout,ptr,tokenize,select_value_cache,save_scores

def requests(args):
    if args.requests:
        root=args.requests.resolve().parent
        rows=[json.loads(s) for s in args.requests.read_text().splitlines() if s.strip()]
    else:
        root=Path.cwd()
        rows=[dict(prompt=p,images=args.image or []) for p in args.prompt]
    if not rows: raise ValueError('empty request list')
    for row in rows:
        text=row['prompt']
        if not text.strip() or any(x in text for x in ('<|','<__media__>','\0')):
            raise ValueError('expected plain text')
        paths=[root/p for p in row.get('images',[])]
        for p in paths:
            with p.open('rb') as f:
                if not f.read(8).startswith((b'\x89PNG\r\n\x1a\n',b'\xff\xd8\xff')):
                    raise ValueError(f'expected a PNG or JPEG file at {p}')
        yield text,paths

def run_vision(args):
    jobs=list(requests(args))
    lib=ct.CDLL(str(HERE/os.getenv('BUDGET45_BUILD','build')/'vision.so'))
    select_value_cache(lib,args)
    offsets=layout()
    if lib.live_open(os.fsencode(SHIP),ptr(offsets),8192):
        raise RuntimeError('could not open model')
    try:
        template=np.fromstring((F/'trace93.txt').read_text(),sep=' ',dtype=np.int32)
        header=decode(lib,template[:16]).encode()
        footer=decode(lib,template[-7:]).encode()
        effort=args.reasoning or 'off'
        thinking=effort!='off'
        if thinking:
            if b'effort is set to off.' not in header or not footer.endswith(b'</think>'):
                raise ValueError('unexpected chat template')
            header=header.replace(b'set to off.',b'set to '+effort.encode()+b'.')
            footer=footer.removesuffix(b'</think>')
            end,=tokenize(lib,'</think>')
        if args.concise:
            instruction=(b'\nFollow the requested format exactly. Use plain text. '
                         b'If asked for only an answer, omit explanations and Markdown.')
            header=header.replace(b'<|im_end|>',instruction+b'<|im_end|>',1)
        lib.live_mapped_bytes.restype=ct.c_int64
        lib.live_swap_bytes.restype=ct.c_uint64
        if lib.live_projector(os.fsencode(args.mmproj)):
            raise RuntimeError('could not load projector and expert bank')
        for i,(text,paths) in enumerate(jobs):
            cool()
            pos=np.zeros(2,np.int32)
            files=(ct.c_char_p*len(paths))(*map(os.fsencode,paths))
            start=time.monotonic()
            first=lib.live_media(header,text.encode()+footer,files,len(paths),args.tokens,ptr(pos))
            if first<0: raise RuntimeError('media processing failed')
            if args.prefill_logits: save_scores(lib,i)
            ids=np.empty((40,8),np.int32)
            weights=np.empty_like(ids,np.float32)
            levels=np.empty_like(ids,np.uint8)
            stats=np.empty(5,np.float64)
            tokens=[first]
            begin=time.monotonic()
            while len(tokens)<args.tokens and not lib.live_eog(tokens[-1]):
                t=lib.live_step(tokens[-1],0,1,ptr(ids),ptr(weights),ptr(levels),ptr(stats))
                if t<0 or not np.all(levels==1): raise RuntimeError('incomplete native decode')
                tokens.append(t)
            stopped=bool(lib.live_eog(tokens[-1]))
            output=tokens[:-1] if stopped else tokens
            if thinking:
                output=output[output.index(end)+1:] if end in output else []
            content=decode(lib,output) if output else ''
            elapsed=time.monotonic()-begin
            row=dict(case=i,content=content,stop='eog' if stopped else 'limit',tokens=output,
                     reasoning=effort,concise=args.concise,steps=len(tokens)-1,
                     positions=int(pos[0]),image_rows=int(pos[1]),prefill_s=begin-start,
                     answer_s=elapsed,visible_tok_s=max(0,len(output)-int(not thinking))/elapsed,
                     mapped_weight_bytes=lib.live_mapped_bytes(),swap_bytes=lib.live_swap_bytes())
            print(i,content,flush=True)
            with (OUT/'outputs.jsonl').open('a') as f:
                print(json.dumps(row),file=f)
    finally:
        lib.live_projector(None)
        lib.live_close()
