"""Offline launcher and shader fixtures. No compiler, GPU, downloads or model required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import windows
from check128 import retrieved_key

assert retrieved_key(' 123456. Archive','123456')
assert not retrieved_key('1234567','123456')
from runtime.portable import binary,shader

with TemporaryDirectory() as tmp, patch.object(windows,'ROOT',Path(tmp)), patch.object(windows,'SIZES',[5,5]):
    for name in windows.FILES:
        (Path(tmp)/name).write_bytes(b'GGUF0')
    for backend in ('vulkan','hip','cuda'):
        server=binary(Path(tmp),backend)
        server.parent.mkdir(parents=True)
        server.touch()
        with patch('windows.subprocess.run') as run,patch('runtime.portable.launch_env',side_effect=lambda server,backend,env:env):
            windows.main(['serve','--backend',backend,'--ctx','131072','--compact'])
            cmd=run.call_args.args[0]
            env=run.call_args.kwargs['env']
            assert cmd[0]==str(server.resolve()) and cmd[cmd.index('--fit-ctx')+1]=='131072'
            assert '--no-repack' in cmd and '--spec-type' not in cmd
            assert env['MOSAIC_KV']=='edges' and env['MOSAIC_PLE']=='read'
            windows.main(['serve','--backend',backend,'--ngl','7','--draft','--q8','--ctx','131072'])
            cmd=run.call_args.args[0]
            assert cmd[-2:]==['-ngl','7'] and '--fit-target' not in cmd
            assert 'draft-mtp' in cmd and cmd[cmd.index('-ctk')+1]=='q8_0'
            assert 'MOSAIC_KV' not in run.call_args.kwargs['env']
            with patch.dict(windows.os.environ,MOSAIC_DRAFT_DEPTH='3'):
                windows.main(['serve','--backend',backend,'--draft'])
                cmd=run.call_args.args[0]
                assert cmd[cmd.index('--spec-draft-n-max')+1]=='3'
            windows.main(['serve','--backend',backend,'--window','--ctx','131072','--draft','--q8'])
            cmd=run.call_args.args[0]
            assert cmd[cmd.index('--moe-cache-mib')+1]=='384' and cmd[cmd.index('-ub')+1]=='512'
            assert run.call_args.kwargs['env']['MOSAIC_INDEX_PACKET']=='1' and 'draft-mtp' in cmd
            with patch.dict(windows.os.environ,MOSAIC_PROMPT_MAX='1024'):
                windows.main(['serve','--backend',backend,'--window','--ctx','131072'])
                cmd=run.call_args.args[0]
                assert cmd[cmd.index('-ub')+1]==cmd[cmd.index('-b')+1]=='1024'
                assert cmd[cmd.index('--fit-target')+1]=='1536'
            for compact in (False,True):
                windows.main(['serve','--backend',backend,'--desktop']+(['--compact'] if compact else []))
                cmd=run.call_args.args[0]
                assert cmd[cmd.index('--fit-target')+1]==('1024' if compact else '2048')
                assert cmd[cmd.index('-c')+1]==('4096' if compact else '8192')
                assert cmd[cmd.index('-ctk')+1]=='q8_0' and '--spec-type' not in cmd
                assert '--sleep-idle-seconds' in cmd and '--no-repack' in cmd
                assert run.call_args.kwargs['env']['MSC_SERIAL']=='1'
            windows.main(['serve','--server',str(server)])
            assert '--fit-target' not in run.call_args.args[0]
source='    init_iq_shmem(gl_WorkGroupSize);\nconst uvec2 grid_data = iq2xs_grid[qs & 511];'
out=shader(source)
assert '#ifdef MUL_MAT_ID' in out and 'IQ2XS_GRID_OFFSET / 8' in out
assert '#ifndef MUL_MAT_ID' in out and 'iq2xs_grid[qs & 511]' in out
try:shader(source+source)
except ValueError:pass
else:raise AssertionError('Ambiguous shader accepted')

source='    init_iq_shmem(gl_WorkGroupSize);\n    const uvec2 grid = iq2s_grid[qs];'
out=shader(source,'iq2_s')
assert 'grid = iq_grid[IQ2S_GRID_OFFSET / 8 + (qs)]' in out
assert '#ifndef MUL_MAT_ID' in out and out.count('iq2s_grid[qs]')==1

source="""    init_iq_shmem(gl_WorkGroupSize);
            const vec4 grid0 = vec4(unpack8(iq2xxs_grid[qs].x));
            const vec4 grid1 = vec4(unpack8(iq2xxs_grid[qs].y));"""
out=shader(source,'iq2_xxs')
assert out.count('IQ2XXS_GRID_OFFSET / 8')==1 and out.count('iq2xxs_grid[qs]')==1
assert 'unpack8(entry.x)' in out and 'unpack8(entry.y)' in out

import hashlib
with TemporaryDirectory() as tmp, patch.object(windows,'ROOT',Path(tmp)), patch.object(windows,'SIZES',[5,5]):
    root=Path(tmp)
    source=root/'original'
    source.mkdir()
    weights=[source/n.replace('MSC-Unified','RTX3060-MSC') for n in windows.FILES]
    for w in weights:w.write_bytes(b'GGUF0')
    digest=hashlib.sha256(b'GGUF0').hexdigest()
    (root/'SHA256SUMS').write_text(''.join(f'{digest}  {n}\n' for n in windows.FILES))
    with patch('windows.subprocess.run') as run,patch('runtime.portable.launch_env',side_effect=lambda server,backend,env:env):
        windows.main(['download','--reuse',str(source)])
        windows.main(['download'])
        run.assert_not_called()
        assert all(w.samefile(root/n) for w,n in zip(weights,windows.FILES))
        for backend in ('vulkan','hip','cuda'):
            server=binary(root,backend)
            server.parent.mkdir(parents=True)
            server.touch()
            with patch.dict(windows.os.environ,MOSAIC_LEAN='1'):
                windows.main(['serve','--window','--backend',backend,'--ctx','32768'])
            cmd=run.call_args.args[0]
            assert cmd[cmd.index('-ub')+1]=='512' and cmd[cmd.index('-c')+1]=='32768'
            assert cmd[cmd.index('--moe-cache-mib')+1]=='384' and '--no-repack' in cmd
            assert cmd[cmd.index('-ctk')+1]=='q8_0'
        weights[0].write_bytes(b'GGUF1')
        try:windows.main(['download','--reuse',str(source)])
        except SystemExit as e:assert 'mismatch' in str(e)
        else:raise AssertionError('modified shard accepted')

# These cases run without Windows, a toolchain, a GPU or any network access.
from runtime import win_cuda,portable
import os,subprocess

def rejected(action,kind):
    try:action()
    except kind:return
    raise AssertionError('Expected a failed preflight')

with TemporaryDirectory() as tmp:
    root=Path(tmp)
    for version in ('12.9','13.0'):
        for path in ('bin/nvcc.exe','include/cuda_runtime.h','lib/x64/cudart.lib','lib/x64/cublas.lib'):
            file=root/('v'+version)/path
            file.parent.mkdir(parents=True,exist_ok=True)
            file.touch()
    old,new=root/'v12.9',root/'v13.0'
    env=dict(CUDA_PATH=str(new),CUDA_PATH_V12_9=str(old),PATH='initial')
    def fake(cmd,env):
        legacy='v12.9' in cmd[0]
        if cmd[1]=='--version':return 'nvcc V12.9.86' if legacy else 'nvcc V13.0.1'
        return 'sm_61\nsm_86' if legacy else 'sm_86\nsm_120'
    with patch.object(win_cuda,'output',fake),patch.object(win_cuda.shutil,'which',return_value=None):
        assert win_cuda.select(env,13000,[61],True)==(old.resolve(),'12.9.86')
        assert win_cuda.select(env,13000,[86,120])==(new.resolve(),'13.0.1')
        assert win_cuda.select(env,12090,[86])==(old.resolve(),'12.9.86')
        rejected(lambda:win_cuda.select(env,13000,[61,86],True),RuntimeError)
        rejected(lambda:win_cuda.select(env,13000,[61,120]),RuntimeError)
        rejected(lambda:win_cuda.select(dict(env,MOSAIC_CUDA_PATH=str(new)),13000,[61]),RuntimeError)
        with patch.dict(os.environ,env,clear=True):
            active=win_cuda.runtime(env,'12.9.86')
            assert active['PATH'].split(os.pathsep)[0]==str(old/'bin') and env['PATH']=='initial'
            rejected(lambda:win_cuda.runtime(env,'12.8.90'),RuntimeError)
        (old/'lib/x64/cublas.lib').unlink()
        rejected(lambda:win_cuda.select(env,13000,[61]),RuntimeError)
    with patch.object(win_cuda.subprocess,'run') as run,patch.object(win_cuda,'output',return_value=''):
        rejected(lambda:win_cuda.probe(root,{'CUDACXX':'nvcc.exe'},{'architectures':'61'}),RuntimeError)
        assert '-gencode=arch=compute_61,code=sm_61' in run.call_args.args[0]
        run.side_effect=subprocess.TimeoutExpired('nvcc',180)
        rejected(lambda:win_cuda.probe(root,{'CUDACXX':'nvcc.exe'},{'architectures':'61'}),RuntimeError)
    with patch.object(portable.subprocess,'run') as run:
        for backend,device in [('cuda','CUDA0'),('hip','ROCm0'),('vulkan','Vulkan1')]:
            run.return_value=subprocess.CompletedProcess([],0,'Available devices:\n  '+device+': GPU')
            portable.check_device('server.exe',backend,{})
        for rc,output in [(0,'CUDA initialization failed\nCPU0: CPU'),(0,'Vulkan0: GPU'),(1,'CUDA0: GPU')]:
            run.return_value=subprocess.CompletedProcess([],rc,output)
            rejected(lambda:portable.check_device('server.exe','cuda',{}),RuntimeError)

with TemporaryDirectory() as tmp,patch.object(windows,'ROOT',Path(tmp)),patch.object(windows,'SIZES',[5,5]):
    root=Path(tmp)
    (root/'SHA256SUMS').write_text(''.join(f'{digest}  {n}\n' for n in windows.FILES))
    (root/windows.FILES[0]).write_bytes(b'GGUF0')
    def download(cmd,check):
        assert check and cmd[3:6]==[windows.FILES[1],'--revision',windows.MODEL_REVISION]
        (root/windows.FILES[1]).write_bytes(b'GGUF0')
    with patch('windows.shutil.which',return_value='hf'),patch('windows.subprocess.run',side_effect=download):
        windows.main(['download'])
print('Windows launcher, toolchain and device fixtures passed')
with TemporaryDirectory() as tmp,patch.object(windows,'ROOT',Path(tmp)):
    from types import SimpleNamespace
    root=Path(tmp)
    (root/'SHA256SUMS').write_text('')
    with patch('windows.shutil.disk_usage',return_value=SimpleNamespace(free=2<<30)),patch('windows.subprocess.run') as run:
        rejected(lambda:windows.main(['download']),SystemExit)
        run.assert_not_called()
    external=root/'server directory/llama-server.exe'
    external.parent.mkdir()
    external.touch()
    for name in windows.FILES:(root/name).write_bytes(b'GGUF0')
    with patch.object(windows,'SIZES',[5,5]),patch('windows.subprocess.run') as run:
        windows.main(['serve','--server',str(external)])
        args=run.call_args.args[0]
        assert args[0]==str(external.resolve()) and '--lazy-mode' not in args and '--load-mode' not in args
