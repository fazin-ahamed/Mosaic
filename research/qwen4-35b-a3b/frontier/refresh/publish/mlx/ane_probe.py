"""Offline Core ML placement experiment, never used for token decisions."""
import json,platform,time
from pathlib import Path
import numpy as np
import torch
from torch import nn

def unpack(parts):
    w,s,b=parts
    def bf16(a):return (a.astype(np.uint32)<<16).view(np.float32)
    codes=((w[...,None]>>np.arange(0,32,4,dtype=np.uint32))&15).reshape(*s.shape,64)
    return ((codes.astype(np.float32)*bf16(s)[...,None])+bf16(b)[...,None]).reshape(len(s),-1)

class Expert(nn.Module):
    def __init__(self,weights):
        super().__init__()
        for name,w in weights.items():
            layer=nn.Conv2d(w.shape[1],w.shape[0],1,bias=False)
            layer.weight=nn.Parameter(torch.from_numpy(w[:,:,None,None]),requires_grad=False)
            setattr(self,name,layer)
    def forward(self,x):
        return self.down_proj(self.up_proj(x)*torch.nn.functional.silu(self.gate_proj(x)))

def weights():
    from huggingface_hub import hf_hub_download
    from mlx_rows import REPO,REV
    path=hf_hub_download(REPO,'model-00001-of-00007.safetensors',revision=REV,local_files_only=True)
    with open(path,'rb') as f:
        n=int.from_bytes(f.read(8),'little')
        h=json.loads(f.read(n))
    result={}
    for proj in ('gate_proj','up_proj','down_proj'):
        parts=[]
        for field in ('weight','scales','biases'):
            t=h['model.layers.0.mlp.switch_mlp.'+proj+'.'+field]
            dtype={'U32':np.uint32,'BF16':np.uint16}[t['dtype']]
            parts.append(np.memmap(path,dtype,'r',8+n+t['data_offsets'][0],tuple(t['shape'][1:])))
        result[proj]=unpack(parts)
    return result

def probe(net):
    import coremltools as ct
    for n in (8,16,32,64,128):
        x=torch.randn(1,2048,1,n)
        ref=net(x).detach().numpy()
        traced=torch.jit.trace(net,x)
        for units in (ct.ComputeUnit.CPU_ONLY,ct.ComputeUnit.CPU_AND_NE,ct.ComputeUnit.CPU_AND_GPU):
            model=ct.convert(traced,inputs=[ct.TensorType(name='x',shape=tuple(x.shape))],
                    convert_to='mlprogram',compute_units=units,minimum_deployment_target=ct.target.macOS13)
            feed={'x':x.numpy()}
            y=next(iter(model.predict(feed).values()))
            times=[]
            for _ in range(20):
                start=time.perf_counter()
                model.predict(feed)
                times.append(1000*(time.perf_counter()-start))
            print(json.dumps(dict(rows=n,allowed=str(units),median_ms=float(np.median(times)),
                   p95_ms=float(np.percentile(times,95)),max_abs=float(np.abs(y-ref).max()))),flush=True)
            del model

if __name__=='__main__':
    if platform.system()!='Darwin':raise SystemExit('Run on macOS 13+ after downloading the MLX checkpoint')
    torch.manual_seed(7)
    probe(Expert(weights()).eval())
