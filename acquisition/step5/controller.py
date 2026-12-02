from common import *
from prepare_step5 import prepare
import fcntl,os,sys,time,datetime,shutil,re
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def check_gpu():
    gpu=telemetry(); fields=gpu.split(', ')
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True).strip()
    assert not apps and int(fields[4])>=29000 and int(fields[6])<=10,(gpu,apps)
    assert fields[:4]==read(R/'preflight/environment.json')['gpu'].split(', ')[:4]
    return gpu
def cooldown():
    ends=[read(p)['ended_utc'] for base in ['smoke','starts'] for p in (R/base).glob('*/attempt-*/end.json')]
    if ends:
        elapsed=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(max(ends))).total_seconds()
        if elapsed<60:time.sleep(60-elapsed)
def run(spec,panel,b_api):
    base=R/('starts' if panel=='primary' else 'smoke')
    d=base/spec['id'];d.mkdir(exist_ok=True)
    inputs=read(R/'inputs'/f'{panel}-inputs.json');seq=spec['routes'];arm=spec['precision']
    if (d/'accepted.json').exists():return verify_seal(d,inputs,seq,b_api)
    # Resume a complete successful attempt not yet sealed, rather than repeating it.
    for a in sorted(d.glob('attempt-*')):
        if (a/'end.json').exists() and read(a/'end.json')['returncode']==0 and (a/'complete.json').exists():
            return seal_attempt(d,a,spec,panel,b_api,inputs)
    if any(not (a/'end.json').exists() for a in d.glob('attempt-*')):
        # A prior interruption has unknown last exit time. Allow a full cooldown now.
        time.sleep(60)
    cooldown();gpu=check_gpu()
    a=d/f'attempt-{len(list(d.glob("attempt-*")))+1:02d}';a.mkdir();cache=a/'cache';cache.mkdir()
    env={k:v for k,v in os.environ.items() if not k.startswith(('VLLM_','FLASHINFER_','TRITON_','TORCHINDUCTOR_'))}
    env.update(CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',XDG_CACHE_HOME=str(cache/'xdg'),VLLM_CACHE_ROOT=str(cache/'vllm'),TRITON_CACHE_DIR=str(cache/'triton'),TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),CUDA_CACHE_PATH=str(cache/'cuda'),FLASHINFER_WORKSPACE_DIR=str(cache/'flashinfer'))
    assert not list(cache.iterdir())
    cmd=[str(ROOT/'.venv/bin/python'),'-B',str(R/'code/worker.py'),arm,panel,seq,b_api,str(a)]
    launch={'spec':spec,'settings':SETTINGS,'started_utc':utc(),'gpu':gpu,'cache_initially_empty':True,'cache_root':str(cache),'command':cmd,'controller_pid':os.getpid(),'input_sha256':sha(R/'inputs'/f'{panel}-inputs.json'),'plan_sha256':sha(R/'inputs/step5-plan.json'),'environment_sha256':sha(R/'preflight/environment.json'),'b_api':b_api}
    put(a/'launch.json',launch);t=time.monotonic()
    print('LAUNCH',spec['id'],utc(),flush=True)
    with (a/'worker.log').open('x') as log:
        p=subprocess.Popen(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT);put(a/'pid.json',{'pid':p.pid});rc=p.wait()
    put(a/'end.json',{'returncode':rc,'seconds':time.monotonic()-t,'ended_utc':utc(),'gpu':telemetry()})
    if rc:raise RuntimeError(f'Technical failure retained: {a}')
    return seal_attempt(d,a,spec,panel,b_api,inputs)
def seal_attempt(d,a,spec,panel,b_api,inputs):
    arm=spec['precision'];seq=spec['routes']
    assert read(a/'end.json')['returncode']==0
    runtime=read(a/'runtime.json');complete=read(a/'complete.json')
    assert runtime['pid']==read(a/'pid.json')['pid'] and runtime['checkpoint']==read(R/'preflight/environment.json')['models'][arm]['revision'] and runtime['llm_settings']==SETTINGS
    assert validate_records(a/'records.jsonl',inputs,seq,b_api)==complete['rows']
    launch=read(a/'launch.json')
    assert launch['spec']==spec and launch['b_api']==b_api and launch['settings']==SETTINGS
    assert launch['plan_sha256']==sha(R/'inputs/step5-plan.json') and launch['input_sha256']==sha(R/'inputs'/f'{panel}-inputs.json')
    assert launch['gpu'].split(', ')[:4]==runtime['gpu'].split(', ')[:4]==read(R/'preflight/environment.json')['gpu'].split(', ')[:4]
    log=(a/'worker.log').read_text()
    assert f'MainProcess pid={runtime["pid"]}' in log
    assert 'Using V2 Model Runner' in log and 'enforce_eager=False' in log and 'Graph capturing finished' in log
    assert read(R/'preflight/environment.json')['models'][arm]['path'] in log
    assert 'kv_cache_dtype=' in log
    assert len(set(re.findall(r'EngineCore pid=(\d+)',log)))==1
    # Retain attempt files; hardlink complete raw records atomically on success.
    target=d/'records.jsonl'
    if target.exists():assert sha(target)==sha(a/'records.jsonl')
    else:os.link(a/'records.jsonl',target)
    hashes={str(x.relative_to(d)):sha(x) for x in a.iterdir() if x.is_file()}
    seal={'attempt':a.name,'records_sha256':sha(target),'hashes':hashes,'rows':complete['rows'],'routes':seq,'b_api':b_api,'spec':spec}
    tmp=d/'accepted.tmp'
    if tmp.exists():assert read(tmp)==seal
    else:put(tmp,seal)
    os.replace(tmp,d/'accepted.json')
    print('ACCEPT',spec['id'],complete,flush=True)
    return verify_seal(d,inputs,seq,b_api)
def main():
    prepare(ARCHIVE,R/'inputs')
    subprocess.run([str(ROOT/'.venv/bin/python'),'-B',str(R/'code/preflight.py')],check=True)
    mode=sys.argv[1];plan=read(R/'inputs/step5-plan.json')
    if mode=='smoke':
        api=sys.argv[2] if len(sys.argv)>2 else 'matrix'
        for arm in ['BF16','NVFP4']:run(dict(id=f'{arm}-{api}',precision=arm,routes='ABBA'), 'smoke',api)
    else:
        freeze=read(R/'freeze.json')
        assert all(sha(R/n)==h for n,h in freeze['hashes'].items())
        for spec in plan['order']:run(spec,'primary',freeze['b_api'])
if __name__=='__main__':
    with (R/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
