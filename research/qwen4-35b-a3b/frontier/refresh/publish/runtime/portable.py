"""Build a separate pinned Unified server for Metal, Vulkan, HIP or CUDA."""
import hashlib
import json
import re
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
SHA='3bcddf4886b1ab89629fc4a1af6c57a9d00234d7a34675c689183155d607df4b'

def shader(src,quant='iq2_xs'):
    # Both halves of each IQ2_XXS selector share a single grid fetch.
    if quant=='iq2_xxs':
        pair="""            const vec4 grid0 = vec4(unpack8(iq2xxs_grid[qs].x));
            const vec4 grid1 = vec4(unpack8(iq2xxs_grid[qs].y));"""
        if src.count(pair)!=1:raise ValueError('Unknown IQ2_XXS shader')
        src=src.replace(pair,"""            const uvec2 entry = iq2xxs_grid[qs];
            const vec4 grid0 = vec4(unpack8(entry.x));
            const vec4 grid1 = vec4(unpack8(entry.y));""")
    table,idx,offset={
        'iq2_xxs':('iq2xxs_grid','qs','IQ2XXS_GRID_OFFSET'),
        'iq2_xs':('iq2xs_grid','qs & 511','IQ2XS_GRID_OFFSET'),
        'iq2_s':('iq2s_grid','qs','IQ2S_GRID_OFFSET'),
    }[quant]
    lookup=f'{table}[{idx}]'
    init='    init_iq_shmem(gl_WorkGroupSize);'
    if src.count(lookup)!=1 or src.count(init)!=1 or src.count(table+'[')!=1:
        raise ValueError(f'Unknown {quant} shader')
    line=next(line for line in src.splitlines() if lookup in line)
    direct=line.replace(lookup,f'iq_grid[{offset} / 8 + ({idx})]')
    return src.replace(line,f'#ifdef MUL_MAT_ID\n{direct}\n#else\n{line}\n#endif').replace(
        init,'#ifndef MUL_MAT_ID\n'+init+'\n#endif')

def binary(root,backend):
    return root/('build-unified-'+backend)/'bin'/('llama-server.exe' if os.name=='nt' else 'llama-server')

def check_device(server,backend,env):
    name={'cuda':'CUDA','hip':'(?:ROCm|HIP)','vulkan':'Vulkan','metal':'MTL','metal-direct':'MTL'}[backend]
    result=subprocess.run([str(server),'--list-devices'],env=env,stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,text=True,errors='replace',timeout=45)
    if result.returncode or not re.search(r'(?im)^\s*'+name+r'\d+\s*:',result.stdout):
        print(result.stdout[-1500:])
        raise RuntimeError('Server did not enumerate a '+backend+' device. Check driver and runtime DLLs.')
    print(result.stdout.strip())

def launch_env(server,backend,env):
    meta=server.parent.parent/'toolkit.json'
    if backend=='cuda' and meta.is_file():
        from . import win_cuda
        env=win_cuda.runtime(env,json.loads(meta.read_text(encoding='utf8'))['nvcc'])
    check_device(server,backend,env)
    return env

def doctor(root,backend):
    if os.name!='nt':raise SystemExit('Use the Windows doctor in native 64-bit Windows.')
    if backend=='cuda':
        from . import win_cuda
        win_cuda.setup()
    else:
        programs=['cmake','cl','glslc'] if backend=='vulkan' else ['cmake','ninja','clang','clang++','link','rc']
        missing=[x for x in programs if not shutil.which(x)]
        if missing:raise SystemExit('Missing build tools '+', '.join(missing))
    print('Tool discovery passed. No model loaded.')
    server=binary(root,backend)
    if server.is_file():launch_env(server,backend,os.environ.copy())

def build(root,backend,*,compile_only=False):
    metal=backend in ('metal','metal-direct')
    if metal and sys.platform!='darwin':raise ValueError('Metal requires macOS')
    if not metal and backend not in ('vulkan','hip','cuda'):raise ValueError('Select a GPU backend')
    if not shutil.which('cmake'):raise SystemExit('CMake required')
    jobs=int(os.getenv('JOBS','2'))
    if jobs<1:raise ValueError('JOBS must be positive')
    out=binary(root,backend)
    dest=out.parent.parent
    if dest.exists():raise SystemExit(f'Move existing {dest} aside before building')
    env=os.environ.copy()
    cuda_flags=[]
    if os.name=='nt':
        if len(str(root.resolve()))>104:raise SystemExit(r'Use a shorter local build path such as C:\MosaicWin.')
        if shutil.disk_usage(root).free<6<<30:raise SystemExit('Allow at least 6 GiB of free disk for the build.')
        if backend=='cuda':
            from . import win_cuda
            env,cuda_flags,info=win_cuda.setup(release=compile_only)
            if not compile_only:win_cuda.probe(root,env,info)
        else:doctor(root,backend)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work=Path(tmp)
        archive=work/'llama.tgz'
        with urlopen('https://codeload.github.com/ggml-org/llama.cpp/tar.gz/d317870',timeout=90) as r, archive.open('xb') as f:
            shutil.copyfileobj(r,f)
        h=hashlib.sha256()
        with archive.open('rb') as f:
            for part in iter(lambda:f.read(1<<20),b''):h.update(part)
        if h.hexdigest()!=SHA:raise SystemExit('llama.cpp archive hash mismatch')
        subprocess.run(['cmake','-E','tar','xf',str(archive)],cwd=work,check=True)
        src,=work.glob('llama.cpp-*')
        for step in ('install','row_reader','server_effort','demand','tier_kv','pool_rows','window'):
            subprocess.run([sys.executable,'-X','utf8',str(HERE/(step+'.py')),str(src)],check=True)
        if backend=='metal-direct':
            from . import metal as kernels
            kernels.install(src)
        if not metal:
            subprocess.run([sys.executable,'-X','utf8',str(HERE/'index_packet.py'),str(src),backend],check=True)
        if backend=='vulkan':
            for quant in ('iq2_xxs','iq2_xs','iq2_s'):
                path=src/f'ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_{quant}.comp'
                path.write_text(shader(path.read_text(encoding='utf8'),quant),encoding='utf8')
        flags=['-DGGML_'+('METAL' if metal else backend.upper())+'=ON','-DCMAKE_BUILD_TYPE=Release','-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON','-DLLAMA_BUILD_TESTS=OFF',
               '-DLLAMA_OPENSSL=OFF','-DLLAMA_USE_PREBUILT_UI=OFF']
        if metal:
            flags+=['-DGGML_METAL_EMBED_LIBRARY=ON','-DBUILD_SHARED_LIBS=OFF','-DLLAMA_BUILD_APP=OFF']
        if os.name=='nt':
            flags+=cuda_flags+['-DLLAMA_BUILD_APP=OFF','-DLLAMA_BUILD_EXAMPLES=OFF','-DLLAMA_BUILD_SERVER=ON',
                              '-DLLAMA_BUILD_TOOLS=ON','-DGGML_CCACHE=OFF']
        if backend=='hip' and os.name=='nt':
            flags+=['-G','Ninja','-DCMAKE_C_COMPILER=clang','-DCMAKE_CXX_COMPILER=clang++']
        subprocess.run(['cmake','-S',str(src),'-B',str(work/'build'),*flags],env=env,check=True)
        subprocess.run(['cmake','--build',str(work/'build'),'--target','llama-server',
                        '--config','Release','--parallel',str(jobs)],env=env,check=True)
        folder=work/'build'/'bin'
        if (folder/'Release'/out.name).is_file():folder=folder/'Release'
        if not (folder/out.name).is_file():raise SystemExit('Server missing from build output')
        if not compile_only and (os.name=='nt' or metal):check_device(folder/out.name,backend,env)
        shutil.copyfile(src/'LICENSE',folder/'llama.cpp-LICENSE.txt')
        # A failed compiler, missing DLL or failed enumeration leaves no half-install.
        pending=work/'ready'
        pending.mkdir()
        if cuda_flags:(pending/'toolkit.json').write_text(json.dumps(info),encoding='utf8')
        folder.rename(pending/'bin')
        pending.rename(dest)
    print(out)
