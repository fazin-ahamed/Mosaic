"""Process-local Windows CUDA discovery shared by Unified and Bluefire."""
import ctypes
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

class CompatibilityError(RuntimeError):
    """Safe to record in a diagnostic report. Never include paths or command output."""

def output(args, env):
    try:
        p=subprocess.run(args,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                         text=True,errors='replace',timeout=20)
    except (OSError,subprocess.SubprocessError):
        return ''
    return p.stdout if not p.returncode else ''

def devices():
    # Read the driver, not the toolkit version printed in the nvidia-smi banner.
    if os.name!='nt' or struct.calcsize('P')!=8:
        raise CompatibilityError('Use native 64-bit Windows Python.')
    try:
        lib=ctypes.WinDLL('nvcuda.dll',winmode=0x800)
        def call(fn,*args):
            if fn(*args):raise CompatibilityError('CUDA driver initialization failed. Check the driver and visible devices.')
        def value(fn,*args):
            v=ctypes.c_int()
            call(fn,ctypes.byref(v),*args)
            return v.value
        call(lib.cuInit,0)
        version=value(lib.cuDriverGetVersion)
        cards=[]
        for i in range(value(lib.cuDeviceGetCount)):
            dev=value(lib.cuDeviceGet,i)
            cards.append(10*value(lib.cuDeviceGetAttribute,75,dev)+value(lib.cuDeviceGetAttribute,76,dev))
    except (OSError,AttributeError) as e:
        raise CompatibilityError('64-bit NVIDIA driver API unavailable. Check nvcuda.dll and the installed driver.') from e
    if not cards:raise CompatibilityError('No CUDA device visible to this process.')
    return version,cards

def candidates(env):
    override=env.get('MOSAIC_CUDA_PATH')
    if override:
        yield Path(override)
        return
    current=shutil.which('nvcc.exe',path=env.get('PATH',''))
    if current:yield Path(current).parent.parent
    for k in ['CUDA_PATH',*sorted((k for k in env if k.startswith('CUDA_PATH_V')),reverse=True)]:
        if env.get(k):yield Path(env[k])
    default=Path(env.get('ProgramFiles',r'C:\Program Files'))/'NVIDIA GPU Computing Toolkit'/'CUDA'
    yield from sorted(default.glob('v*.*'),reverse=True)

def select(env,driver,cards,bluefire=False):
    if bluefire and cards!=[61]:
        raise CompatibilityError('Bluefire requires one visible sm_61 device. Use the Unified server for other GPUs.')
    seen=set()
    for path in candidates(env):
        root=path.resolve()
        if root in seen:continue
        seen.add(root)
        exe=root/'bin/nvcc.exe'
        if not all((root/f).is_file() for f in ('bin/nvcc.exe','include/cuda_runtime.h','lib/x64/cudart.lib','lib/x64/cublas.lib')):
            continue
        version=re.search(r'\bV(\d+)\.(\d+)\.(\d+)',output([str(exe),'--version'],env))
        if not version:continue
        major,minor,_=map(int,version.groups())
        if major<12 or major>driver//1000 or (major>=13 and min(cards)<75):continue
        if bluefire and (major,minor) not in ((12,8),(12,9)):continue
        supported={int(s) for s in re.findall(r'\bsm_(\d+)\b',output([str(exe),'--list-gpu-code'],env))}
        if set(cards)<=supported:return root,version[0][1:]
    arch=', '.join('sm_'+str(c) for c in sorted(set(cards)))
    need='CUDA 12.8 or 12.9' if bluefire or min(cards)<75 else 'a CUDA 12+ toolkit that supports the GPU and driver'
    raise CompatibilityError(f'No complete toolkit for {arch}. Use {need} with nvcc and cuBLAS. Check MOSAIC_CUDA_PATH.')

def environment(root,env):
    # CUDA 13 also uses bin/x64. Do not edit the user's persistent PATH.
    bins=[root/'bin',root/'bin/x64']
    return dict(env,CUDA_PATH=str(root),CUDACXX=str(bins[0]/'nvcc.exe'),
                PATH=os.pathsep.join([*(str(p) for p in bins if p.is_dir()),env.get('PATH','')]))

def host_tools(env):
    def find(name):return shutil.which(name,path=env.get('PATH',''))
    cm=re.search(r'cmake version (\d+)\.(\d+)',output(['cmake','--version'],env))
    if not cm or tuple(map(int,cm.groups()))<(3,24) or not find('ninja.exe'):
        raise CompatibilityError('Put CMake 3.24+ and Ninja on PATH. The VS C++ CMake tools component includes both.')
    if (env.get('VSCMD_ARG_TGT_ARCH','').lower()!='x64' or not find('cl.exe') or
            not find('link.exe') or not find('rc.exe') or not env.get('INCLUDE') or not env.get('LIB')):
        raise CompatibilityError('Use the x64 Native Tools Command Prompt for VS 2022 with MSVC and a Windows SDK.')

def setup(bluefire=False, *, release=False):
    # The Windows release runner has no driver. Include native Pascal and
    # Ampere code plus PTX for cards between and beyond the two targets.
    driver,cards=(12090,[61,86]) if release else devices()
    root,version=select(os.environ,driver,cards,bluefire)
    env=environment(root,os.environ)
    host_tools(env)
    arches=';'.join(str(c) for c in sorted(set(cards)))
    flags=['-G','Ninja','-DCMAKE_C_COMPILER=cl','-DCMAKE_CXX_COMPILER=cl',
           '-DCMAKE_CUDA_COMPILER='+Path(env['CUDACXX']).as_posix(),'-DCUDAToolkit_ROOT='+root.as_posix(),
           '-DCMAKE_CUDA_ARCHITECTURES='+arches,'-DGGML_CUDA_CCCL_VERSION=']
    info=dict(nvcc=version,architectures=arches,driver_api=driver)
    if release:
        if not version.startswith('12.9.'):
            raise CompatibilityError('The Windows release requires CUDA 12.9.')
        info.pop('driver_api')
        flags.extend(['-DGGML_CUDA_NO_VMM=ON','-DGGML_NATIVE=OFF'])
    print('CUDA toolkit',version,'| GPU targets',arches,'| driver API',driver)
    return env,flags,info

def runtime(env,version):
    # Restore the same CUDA runtime in a new shell without persisting private paths.
    for root in candidates(os.environ):
        exe=root/'bin/nvcc.exe'
        if exe.is_file() and re.search(r'\bV'+re.escape(version)+r'\b',output([str(exe),'--version'],os.environ)):
            return environment(root.resolve(),env)
    raise CompatibilityError('CUDA toolkit '+version+' from the build is missing. Set MOSAIC_CUDA_PATH or rebuild.')

def probe(work,env,info):
    """Verify compiler, host linker, DLL search and a real device result before the long build."""
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        path=Path(tmp)
        (path/'test.cu').write_text(r'''#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
__global__ void check(int *p) { *p = 6*7; }
int main() {
    int n=0;
    if (cudaGetDeviceCount(&n)!=cudaSuccess || !n) return 1;
    for (int i=0;i<n;++i) {
        int *p=nullptr, value=0;
        if (cudaSetDevice(i)!=cudaSuccess || cudaMalloc(&p,sizeof(int))!=cudaSuccess) return 2;
        check<<<1,1>>>(p);
        if (cudaGetLastError()!=cudaSuccess || cudaMemcpy(&value,p,sizeof(int),cudaMemcpyDeviceToHost)!=cudaSuccess ||
            cudaFree(p)!=cudaSuccess || value!=42) return 3;
        cublasHandle_t h;
        if (cublasCreate(&h)!=CUBLAS_STATUS_SUCCESS || cublasDestroy(h)!=CUBLAS_STATUS_SUCCESS) return 4;
    }
    puts("Mosaic CUDA OK");
}
''',encoding='ascii')
        code=['-gencode=arch=compute_'+a+',code=sm_'+a for a in info['architectures'].split(';')]
        try:
            subprocess.run([env['CUDACXX'],'-std=c++17','--cudart','shared',*code,'test.cu','cublas.lib','-o','test.exe'],
                           cwd=tmp,env=env,check=True,timeout=180)
        except (OSError,subprocess.SubprocessError) as e:
            raise CompatibilityError('CUDA compile or link failed. Check the MSVC toolset, Windows SDK and nvcc diagnostics.') from e
        if 'Mosaic CUDA OK' not in output([str(path.resolve()/'test.exe')],env):
            raise CompatibilityError('CUDA execution probe failed. Check NVIDIA driver, cudart and cuBLAS DLLs and GPU headroom.')
        print('CUDA kernel and cuBLAS checks passed.')
