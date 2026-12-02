"""Resume a frozen Llama v1.2 run from its last sealed process."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile, ZIP_DEFLATED

PROJECT = Path('/home/uraz/sm120-autotune')
DOWNLOADS = Path('/mnt/c/Users/uraz/Downloads')

def check(ok, message):
    if not ok:
        raise RuntimeError(message)

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def write_once(path, value):
    data = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if path.exists():
        check(path.read_text() == data, f'Existing record differs: {path}')
        return
    with path.open('x') as stream:
        stream.write(data)

def gpu_state():
    line = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True).strip()
    name, free, util = [field.strip() for field in line.split(',')]
    check('5090' in name, f'Unexpected GPU: {line}')
    apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                    '--format=csv,noheader'],text=True).strip()
    return int(free), int(util), apps

def wait_idle():
    while True:
        free, util, apps = gpu_state()
        if free >= 29000 and util <= 10 and not apps:
            return
        print(f'Waiting for idle GPU: free={free} MiB, utilization={util}%, compute PIDs={apps or "none"}. Checking again in 15 s.', flush=True)
        time.sleep(15)

def run_directory(explicit):
    if explicit:
        return explicit.resolve(strict=True)
    candidates = [p for p in sorted((PROJECT/'runs').glob('llama-family-pilot-*'))
                  if (p/'freeze.json').is_file() and (p/'preflight/prompt-parity.json').is_file()
                  and not (DOWNLOADS/f'SM120-LlamaPilot-{p.name}.zip.sha256').exists()]
    check(len(candidates)==1, 'Specify a run directory as the argument. Candidates: '+str(candidates))
    return candidates[0]

def verify_files(root, hashes):
    for name, expected in hashes.items():
        check(sha(root/name)==expected, f'Frozen file changed: {name}')

def evidence(target, panel, arm, seq, items, validate_records):
    check(read(target/'exit.json')['returncode']==0, f'Worker exit: {target}')
    count = validate_records(target/'records.jsonl', items, seq, 'matrix')
    check(read(target/'complete.json')['rows']==count, f'Completion count: {target}')
    log=(target/'worker.log').read_text(errors='replace')
    quant='quantization=modelopt_fp4' if arm=='NVFP4' else 'quantization=None'
    check(all(x in log for x in [quant,'FULL_AND_PIECEWISE','enable_prefix_caching=True']),
          f'Effective deployment gate: {target}')
    if panel=='smoke':
        check(read(target/'optional-standard.json')['status']=='supported',f'Indexing smoke: {target}')
    return dict(rows=count, records_sha256=sha(target/'records.jsonl'), worker_log_sha256=sha(target/'worker.log'))

def dispatch(root, plan, items, hashes, validate_records):
    jobs=[('smoke',a,'ABBA') for a in ['BF16','NVFP4']]
    jobs += [('primary',a,s) for a,s in plan['primary_schedule']]
    pending=[]
    for j,(panel,arm,seq) in enumerate(jobs):
        target=root/panel/f'{j if panel=="smoke" else j-2:02d}-{arm}'
        if target.exists():
            check(not pending, f'Acquisition order gap at {target}')
            check((target/'seal.json').is_file(), f'Unsealed attempt requires inspection: {target}')
            observed=evidence(target,panel,arm,seq,items[panel],validate_records)
            check(observed==read(target/'seal.json'), f'Accepted seal mismatch: {target}')
            print('Verified accepted', panel, target.name, observed['rows'], flush=True)
        else:
            pending.append((panel,arm,seq,target))
    for panel,arm,seq,target in pending:
        time.sleep(60)
        wait_idle()
        verify_files(root, hashes)
        target.mkdir()
        cache=target/'cache'
        cache.mkdir()
        env=os.environ.copy()
        for key in ['XDG_CACHE_HOME','VLLM_CACHE_ROOT','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','FLASHINFER_WORKSPACE_BASE']:
            child=cache/key
            child.mkdir()
            env[key]=str(child)
        with (target/'worker.log').open('x') as log:
            rc=subprocess.run([sys.executable,'-B',str(root/'code/worker.py'),arm,panel,seq,'matrix',str(target)],
                              stdout=log,stderr=subprocess.STDOUT,env=env).returncode
        write_once(target/'exit.json',dict(returncode=rc))
        seal=evidence(target,panel,arm,seq,items[panel],validate_records)
        write_once(target/'seal.json',seal)
        print('Accepted',panel,target.name,seal['rows'],flush=True)
        shutil.rmtree(cache)

def package(root):
    dest=DOWNLOADS/f'SM120-LlamaPilot-{root.name}.zip'
    files={p.relative_to(root).as_posix():p for p in root.rglob('*') if p.is_file()
           and not {'cache','__pycache__'}.intersection(p.relative_to(root).parts) and p.name!='.resume.lock'}
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
            candidate=Path(staging)/dest.name
            with ZipFile(candidate,'x',ZIP_DEFLATED) as z:
                for n,p in sorted(files.items()):
                    z.write(p,n)
            candidate.rename(dest)
    with ZipFile(dest) as z:
        check(set(z.namelist())==set(files) and z.testzip() is None,'Windows ZIP inventory or CRC mismatch')
        for n,p in files.items():
            check(hashlib.sha256(z.read(n)).hexdigest()==sha(p),f'Windows ZIP content mismatch: {n}')
    receipt=dest.with_suffix('.zip.sha256')
    value=f'{sha(dest)}  {dest.name}\n'
    if receipt.exists():
        check(receipt.read_text()==value,'Existing SHA-256 receipt differs')
    else:
        receipt.write_text(value)
    print(dest,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path,nargs='?')
    root=run_directory(parser.parse_args().run)
    check(root.parent.resolve()==(PROJECT/'runs').resolve() and root.name.startswith('llama-family-pilot-'),'Wrong run root')
    with (root/'.resume.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hashes=read(root/'freeze.json')
        verify_files(root,hashes)
        check(not sys.flags.optimize and not os.environ.get('PYTHONOPTIMIZE'),'Assertions required')
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='0')
        sys.path.insert(0,str(root/'code'))
        import pilot
        from common import validate_records
        archive_name='SM120-Step5-20261201T115800889144Z-COMPLETE.zip'
        archive=Path(os.environ.get('STEP5_ARCHIVE',PROJECT/'handoff'/archive_name))
        if not archive.is_file():
            archive=DOWNLOADS/archive_name
        _, original_plan=pilot.prepare(archive)
        plan=read(root/'plan.json')
        check(plan==json.loads(json.dumps(original_plan)),'Schedule or question list differs')
        manifest=read(root/'preflight/environment.json')
        import torch
        versions={k:importlib.metadata.version(k) for k in manifest['versions']}
        pilot.verify_versions(archive,versions,str(torch.__version__),torch.version.cuda)
        for model in manifest['models'].values():
            verify_files(Path(model['path']),model['files'])
        items={p:read(root/'inputs'/f'{p}-inputs.json') for p in ('smoke','primary')}
        check(read(root/'preflight/prompt-parity.json')['status']=='PASS','Prompt parity')
        resume_source=root/'recovery'/'resume_v1.py'
        resume_source.parent.mkdir(exist_ok=True)
        if resume_source.exists():
            check(sha(resume_source)==sha(Path(__file__)),'Recovery program changed')
        else:
            shutil.copyfile(__file__,resume_source)
        print('Resuming',root,flush=True)
        dispatch(root,plan,items,hashes,validate_records)
        results=pilot.summary(root,plan,archive)
        if (root/'results.json').exists():
            check(read(root/'results.json')==results,'Summary mismatch')
        else:
            write_once(root/'results.json',results)
        print(json.dumps(results,indent=2),flush=True)
        package(root)

if __name__=='__main__':
    main()
