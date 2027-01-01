"""Native Windows and Linux launcher for Unified and stock servers. Python 3.10+."""
import argparse,hashlib,os,shutil,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    if sys.version_info<(3,10) or sys.maxsize<2**32:raise SystemExit('Use 64-bit Python 3.10 or newer.')
    sys.path.insert(0,str(ROOT))
MODEL_REVISION='b9bd5fef9a1667c58448169b46bd7bd8fb2e10e1'
NAME='Qwen4-35B-A3B-MSC-Unified'
FILES=[f'{NAME}-{n:05d}-of-00002.gguf' for n in (1,2)]
SIZES=[11687780448,21760487616]

def check(folder,verify,names=FILES,source=None):
    if verify:
        hashes={name:digest for digest,name in (line.split() for line in (ROOT/'SHA256SUMS').read_text().splitlines() if line.strip())}
    for name,size in zip(FILES,SIZES):
        if name not in names:continue
        p=source or folder/name
        if not p.is_file() or p.stat().st_size!=size:raise SystemExit(f'Missing or incomplete {p}. Run mosaic.cmd download')
        with p.open('rb') as f:
            if f.read(4)!=b'GGUF':raise SystemExit(f'Invalid GGUF {name}')
            if verify:
                f.seek(0)
                h=hashlib.sha256()
                for block in iter(lambda:f.read(8<<20),b''):h.update(block)
                if h.hexdigest()!=hashes.get(name):raise SystemExit(f'SHA256 mismatch for {name}')
                print('Verified',name)

def reuse(folder,source):
    # Only link immutable, verified shards. Never hand shared files to a downloader.
    source=source.resolve(strict=True)
    folder.mkdir(parents=True,exist_ok=True)
    if not source.is_dir():raise SystemExit('MOSAIC_REUSE must name a checkpoint directory')
    missing=[]
    for i,name in enumerate(FILES):
        dst=folder/name
        if dst.is_symlink() or dst.exists():
            check(folder,True,[name])
            continue
        variants=[name,name.replace('MSC-Unified','RTX3060-MSC')]
        if i==1:variants.append(name.replace('MSC-Unified','M4-Air-MSC'))
        src=next((source/n for n in variants if (source/n).is_file()),None)
        if src is None:
            missing.append(name)
            continue
        src=src.resolve(strict=True)
        check(folder,True,[name],src)
        try:os.link(src,dst)
        except OSError as e:
            raise SystemExit('Hard link failed. Use --dir with the existing Unified folder, or reuse on the same volume.') from e
        print('Reused',src)
    return missing

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['download','verify','plan','serve','build','doctor'],nargs='?',default='plan')
    p.add_argument('--dir',type=Path,default=ROOT)
    p.add_argument('--reuse',type=Path,default=os.getenv('MOSAIC_REUSE'),help='Download only missing shards after hard-linking verified local weights')
    p.add_argument('--server',type=Path)
    p.add_argument('--ctx',type=int)
    p.add_argument('--desktop',action='store_true',default=os.getenv('MOSAIC_DESKTOP')=='1',
                   help='Keep GPU headroom, use two CPU threads and unload after two idle minutes')
    p.add_argument('--port',type=int,default=8080)
    p.add_argument('--ngl',type=int)
    p.add_argument('--backend',choices=['vulkan','hip','cuda'],help='Use a pinned Mosaic build')
    p.add_argument('--compact',action='store_true',help='Smaller batches, demand loading and no repack')
    p.add_argument('--draft',action='store_true',help='Enable verified MTP proposals on a pinned build')
    p.add_argument('--q8',action='store_true',help='Keep all KV layers Q8 at 128K')
    p.add_argument('--window',action='store_true',default=os.getenv('MOSAIC_WINDOW')=='1',
                   help='Experimental wide prompt groups and native bounded expert cache')
    a=p.parse_args(argv)
    lean=os.getenv('MOSAIC_LEAN')=='1' and a.action in ('plan','serve')
    if lean and not a.backend:p.error("MOSAIC_LEAN requires a pinned --backend")
    if a.ctx is None:a.ctx=4096 if a.desktop and a.compact else 8192
    if a.window and a.action in ('plan','serve') and (not a.backend or a.ngl is not None):
        p.error('Window requires a pinned --backend and automatic placement')
    if a.desktop and a.action in ('plan','serve'):
        if not a.backend or a.ngl is not None or a.draft:
            p.error('Desktop mode requires a pinned --backend, automatic placement and drafting off')
        a.q8=True
    if a.server and a.backend:p.error('Choose --server or --backend')
    if (a.compact or a.draft or a.q8 or a.action=='build') and not a.backend:
        p.error('Select --backend vulkan, hip or cuda for Unified options')
    if not 512<=a.ctx<=131072 or not 1<=a.port<=65535 or (a.ngl is not None and not 0<=a.ngl<=99):
        p.error('Use ctx 512..131072, port 1..65535 and ngl 0..99')
    if a.backend:
        if not (Path(__file__).resolve().parent/'runtime/portable.py').is_file():
            raise SystemExit('Download runtime/* from the same Unified revision as windows.py.')
        from runtime.portable import binary,build,doctor,launch_env
        if a.action=='doctor':return doctor(ROOT,a.backend)
        if a.action=='build':return build(ROOT,a.backend)
    elif a.action=='doctor':p.error('Choose --backend cuda, hip or vulkan')
    folder=a.dir.resolve()
    if a.action=='download':
        folder.mkdir(parents=True,exist_ok=True)
        missing=reuse(folder,a.reuse or folder)
        needed=sum(size for name,size in zip(FILES,SIZES) if name in missing)
        if missing:
            print('Missing GGUF bytes',needed)
            # A partial download may already occupy space in the hf cache.
            cache=folder/'.cache/huggingface/download'
            resumed=sum(min(size,max((f.stat().st_size for f in cache.glob(name+'.*.incomplete')
                                      if f.is_file() and not f.is_symlink()),default=0))
                        for name,size in zip(FILES,SIZES) if name in missing)
            if shutil.disk_usage(folder).free<needed-resumed+(1<<30):
                raise SystemExit('Insufficient space for missing shards plus 1 GiB reserve. Use --dir on a larger disk.')
        if not missing:return
        hf=shutil.which('hf')
        if not hf:raise SystemExit('Install the Hugging Face CLI with py -m pip install huggingface_hub')
        subprocess.run([hf,'download','fazinahamed/'+NAME,*missing,'--revision',MODEL_REVISION,'--local-dir',str(folder)],check=True)
        return check(folder,True,missing)
    if a.action=='verify':return check(folder,True)
    name='llama-server.exe' if os.name=='nt' or (ROOT/'llama-server.exe').is_file() else 'llama-server'
    server=binary(ROOT,a.backend) if a.backend else a.server or ROOT/name
    if not a.backend and not a.server and not server.is_file():server=Path(shutil.which(name) or server)
    cmd=[str(server.resolve()),'-m',str(folder/FILES[0]),'--host','127.0.0.1','--port',str(a.port),
         '-np','1','-c',str(a.ctx),'-fa','on','--jinja']
    env=os.environ.copy()
    if a.backend:
        for var in ('MOSAIC_KV','QWEN4_MTP_IDS','QWEN4_MTP_VOCAB','MOSAIC_INDEX_PACKET','MOSAIC_WIDE_MOE','MSC_SERIAL'):env.pop(var,None)
        env.update(MOSAIC_PLE='read',MSC_DEMAND='1')
        edges=a.ctx>=131072 and not a.q8
        if edges:env['MOSAIC_KV']='edges'
        reserve='2048' if lean else '640' if a.compact else '1024'
        batch,group=(128,32) if a.compact or a.desktop else (256,128)
        if a.window:
            ceiling=env.get('MOSAIC_PROMPT_MAX','512')
            if ceiling not in ('256','512','1024'):p.error('MOSAIC_PROMPT_MAX must be 256, 512 or 1024')
            bank,group=(96,32) if a.compact else (256,128) if a.desktop else (384,int(ceiling))
            batch=max(512,group)
            if group>512:reserve=str(int(reserve)+512)
            env.update(MOSAIC_WIDE_MOE='1',MOSAIC_INDEX_PACKET='1')
            cmd+=['--moe-cache-mib',str(bank),'--moe-cache-cpu-share','0']
            if not a.desktop:cmd+=['--poll','0','--poll-batch','0']
        if a.desktop:
            reserve='1024' if a.compact and not lean else '2048'
            a.compact=True
            env.update(MOSAIC_DESKTOP='1',MSC_SERIAL='1')
            cmd+=['-t','2','-tb','2','--poll','0','--poll-batch','0','--sleep-idle-seconds','120']
        kv='q4_0' if edges else 'q8_0'
        cmd+=['--lazy-mode','on','--alias',NAME,'--load-mode','mmap','--cache-ram','0','--ctx-checkpoints','0',
              '--no-warmup','--no-context-shift','--timeout','86400','-ctk',kv,'-ctv',kv,
              '-b',str(batch),'-ub',str(group)]
        if a.compact or lean:cmd+=['--no-repack']
        if os.name!='nt':
            env['LD_LIBRARY_PATH']=str(server.parent)+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
        if a.ngl is None:cmd+=['--fit','on','--fit-ctx',str(a.ctx),'--fit-target',reserve]
        else:cmd+=['--fit','off']
        if a.draft:
            depth=env.get('MOSAIC_DRAFT_DEPTH','2')
            if depth not in ('1','2','3'):p.error('Use MOSAIC_DRAFT_DEPTH=1, 2 or 3')
            env['QWEN4_MTP_VOCAB']='65536'
            cmd+=['--spec-type','draft-mtp','--spec-draft-n-max',depth,'--spec-draft-p-min','0','-ctkd','q8_0','-ctvd','q8_0']
        print(f"{a.backend} | KV {env.get('MOSAIC_KV','q8')} | MTP {a.draft} | demand rows | automatic placement is an estimate")
    if a.ngl is not None:cmd+=['-ngl',str(a.ngl)]
    print(subprocess.list2cmdline(cmd),flush=True)
    if a.action=='plan':return
    if not server.is_file():raise SystemExit(f'Missing {server}. Build this backend or supply --server for stock.')
    if a.backend and os.name=='nt':env=launch_env(server,a.backend,env)
    check(folder,False)
    if a.desktop or a.window:
        if os.name=='nt':
            return subprocess.run(cmd,env=env,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS).returncode
        cmd=['nice','-n','5',*cmd]
    return subprocess.run(cmd,env=env).returncode

if __name__=='__main__':
    try:raise SystemExit(main())
    except (OSError,RuntimeError,subprocess.SubprocessError,ValueError) as e:
        raise SystemExit(f'Mosaic stopped. {e}') from e
