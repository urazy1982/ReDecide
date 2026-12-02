from common import *
from runtime_audit import extract,validate
import fcntl,time,sys,traceback
def cooldown():
 ends=[read(p)['ended_utc'] for p in (R/'acquisition').glob('*/*/attempt-*/end.json')]
 if ends:
  elapsed=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(max(ends))).total_seconds()
  if elapsed<60:time.sleep(60-elapsed)
def idle_gpu():
 expected=read(R/'preflight/environment.json')['gpu'];start=time.monotonic()
 while True:
  g=telemetry();assert g['uuid']==expected['uuid'] and g['driver_version']==expected['driver_version']
  apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True).strip()
  if not apps and float(g['memory.free'])>=29000 and float(g['utilization.gpu'])<=10:return g
  print('GPU not idle; no launch',g,apps,flush=True)
  if time.monotonic()-start>=1800:raise RuntimeError('GLOBAL_BLOCK: GPU unavailable for 30 minutes')
  time.sleep(20)
def panel_for(spec):
 if spec['kind']=='reference':return read(R/'reference-subset.json')['items']
 return read(R/'inputs'/('smoke-inputs.json' if spec['kind']=='smoke' else 'primary-inputs.json'))
def seal_attempt(d,a,spec,panel):
 runtime=read(a/'runtime.json');complete=read(a/'complete.json');launch=read(a/'launch.json')
 model=read(R/'preflight/environment.json')['models']['BF16' if spec['kind']=='reference' else 'NVFP4']
 assert runtime['pid']==read(a/'pid.json')['pid'] and runtime['checkpoint']==model['revision'] and runtime['model_files']==model['files']
 assert launch['spec']==spec and launch['gpu']['uuid']==runtime['gpu']['uuid']
 if spec['kind']=='reference':
  assert runtime['attn_implementation']=='eager' and runtime['dtype_counts'].keys()=={'torch.bfloat16'} and not runtime['training']
  rows=check_reference(a/'records.jsonl',panel)
 else:
  assert runtime['requested']=={**SETTINGS,**ARMS[spec['arm']]}
  log=(a/'worker.log').read_text(); assert f'MainProcess pid={runtime["pid"]}' in log and model['path'] in log
  audit=extract(log)
  if not (a/'effective-runtime.json').exists():put(a/'effective-runtime.json',audit)
  else:assert read(a/'effective-runtime.json')==audit
  validate(audit,spec['arm'])
  rows=check_rows(a/'records.jsonl',panel,spec['routes'])
  assert rows==len(panel)*4
 assert rows==complete['rows']
 hashes={str(p.relative_to(d)):sha(p) for p in a.iterdir() if p.is_file()}
 s={'spec':spec,'attempt':a.name,'rows':rows,'records_sha256':sha(a/'records.jsonl'),'hashes':hashes}
 tmp=d/'accepted.tmp'
 if tmp.exists():assert read(tmp)==s
 else:put(tmp,s)
 os.replace(tmp,d/'accepted.json')
 return verify_seal(d,panel,spec)
def run(spec):
 d=R/'acquisition'/spec['kind']/spec['id'];d.mkdir(parents=True,exist_ok=True);panel=panel_for(spec)
 if (d/'accepted.json').exists():return verify_seal(d,panel,spec)
 # Recover successful unsealed attempt; failures are retained and never accepted.
 for a in sorted(d.glob('attempt-*')):
  if (a/'failure.json').exists():continue
  if (a/'end.json').exists() and read(a/'end.json')['returncode']==0 and (a/'complete.json').exists():
   try:return seal_attempt(d,a,spec,panel)
   except Exception:put(a/'failure.json',{'gate':'runtime_or_records','traceback':traceback.format_exc()})
 attempts=list(d.glob('attempt-*'))
 if len(attempts)>=2:return None
 if any(not (a/'end.json').exists() for a in attempts):time.sleep(60)
 cooldown();g=idle_gpu();a=d/f'attempt-{len(attempts)+1:02d}';a.mkdir()
 cache=a/'cache';cache.mkdir();assert not list(cache.iterdir())
 env={k:v for k,v in os.environ.items() if not k.startswith(('VLLM_','FLASHINFER_','TRITON_','TORCHINDUCTOR_'))}
 env.update(CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',XDG_CACHE_HOME=str(cache/'xdg'),VLLM_CACHE_ROOT=str(cache/'vllm'),TRITON_CACHE_DIR=str(cache/'triton'),TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),CUDA_CACHE_PATH=str(cache/'cuda'),FLASHINFER_WORKSPACE_DIR=str(cache/'flashinfer'))
 put(a/'spec.json',spec)
 worker='reference.py' if spec['kind']=='reference' else 'worker.py'
 cmd=[str(ROOT/'.venv/bin/python'),'-B',str(R/'source'/worker),str(a/'spec.json'),str(a)]
 put(a/'launch.json',{'spec':spec,'command':cmd,'controller_pid':os.getpid(),'started_utc':utc(),'gpu':g,'cache_initially_empty':True,'cache_directories':{k:env[k] for k in ['XDG_CACHE_HOME','VLLM_CACHE_ROOT','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','CUDA_CACHE_PATH','FLASHINFER_WORKSPACE_DIR']},'offline':True,'environment_sha256':sha(R/'preflight/environment.json'),'panel_sha256':sha(R/'reference-subset.json' if spec['kind']=='reference' else R/'inputs'/('smoke-inputs.json' if spec['kind']=='smoke' else 'primary-inputs.json')),'freeze_sha256':sha(R/'freeze.json') if (R/'freeze.json').exists() else None})
 print('LAUNCH',spec,utc(),flush=True);t=time.monotonic()
 with (a/'worker.log').open('x') as log:
  p=subprocess.Popen(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT);put(a/'pid.json',{'pid':p.pid});rc=p.wait()
 put(a/'end.json',{'returncode':rc,'seconds':time.monotonic()-t,'ended_utc':utc(),'gpu':telemetry()})
 if rc:
  gate='shutdown' if (a/'complete.json').exists() else 'initialization_or_inference'
  put(a/'failure.json',{'gate':gate,'returncode':rc,'log_tail':(a/'worker.log').read_text().splitlines()[-25:]})
  print('TECHNICAL FAILURE',a,gate,rc,flush=True);return None
 try:
  s=seal_attempt(d,a,spec,panel)
 except Exception:
  put(a/'failure.json',{'gate':'runtime_or_records','traceback':traceback.format_exc()});print('TECHNICAL GATE FAILURE',a,flush=True);return None
 print('ACCEPT',spec['id'],s['rows'],flush=True);return s
def failures(arm,kind):
 result={}
 for p in (R/'acquisition'/kind).glob('*/attempt-*/failure.json'):
  if read(p.parent/'spec.json')['arm']==arm:
   k=read(p)['gate'];result[k]=result.get(k,0)+1
 return result
def terminal(arm,kind):return any(v>=2 for v in failures(arm,kind).values())
def main():
 mode=sys.argv[1]
 if mode=='smoke':
  out={}
  for arm in ARMS:
   spec={'id':'smoke-'+arm,'kind':'smoke','arm':arm,'routes':'ABBA'}
   s=run(spec)
   if s is None and not terminal(arm,'smoke'):s=run(spec)
   d=R/'acquisition/smoke'/spec['id']
   out[arm]={'status':'FEASIBLE' if s else 'NOT_FEASIBLE','requested':{**SETTINGS,**ARMS[arm]},'accepted_seal_sha256':sha(d/'accepted.json') if s else None,'failures':failures(arm,'smoke'),'effective':read(d/s['attempt']/'effective-runtime.json') if s else None}
  put(R/'preflight/feasibility.json',out)
  print('FEASIBILITY',[(a,x['status']) for a,x in out.items()],flush=True)
 else:
  f=read(R/'freeze.json');assert all(sha(R/n)==h for n,h in f['hashes'].items())
  plan=read(R/'primary-plan.json')
  for spec in plan['order']+plan['reference_order']:
   arm=spec['arm'];kind=spec['kind'];status=R/'acquisition'/kind/f'{arm}-stopped.json'
   if status.exists():continue
   if terminal(arm,kind):
    put(status,{'reason':'same technical gate failed twice','failures':failures(arm,kind)});continue
   s=run(spec)
   if s is None and not terminal(arm,kind):s=run(spec)
   if s is None:
    put(status,{'reason':'technical retry limit reached','failures':failures(arm,kind),'pending_id':spec['id']})
  print('ACQUISITION FINISHED',flush=True)
if __name__=='__main__':
 with (R/'controller.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
