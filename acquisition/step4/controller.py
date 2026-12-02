"""Fresh process per ordinary start, fixed order after technical smoke, no outcome inspection."""
import sys, os, json, subprocess, time, hashlib, random, datetime, pathlib, fcntl
R=pathlib.Path(__file__).resolve().parents[1]; root=R.parents[1]; py=root/'.venv/bin/python'; work=R/'acquisition'; work.mkdir(exist_ok=True)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')
def telemetry():
 return subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,compute_cap,memory.free,memory.total,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip()
def check_gpu():
 line=telemetry(); print(line,flush=True); fields=line.split(', ')
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True).strip()
 if apps or int(fields[4])<29000 or int(fields[6])>10:raise SystemExit('GPU occupied or insufficient memory; no new worker launched: '+line+' '+apps)
def run(s,arm,panel):
 d=work/s;d.mkdir(exist_ok=True);done=d/'accepted.json'
 if done.exists():
  data=json.loads(done.read_text()); assert all(sha(d/data['attempt']/n)==h for n,h in data['hashes'].items());return data
 check_gpu(); a=d/f'attempt-{len(list(d.glob("attempt-*")))+1:02d}';a.mkdir();cache=a/'cache';cache.mkdir()
 env={k:v for k,v in os.environ.items() if not k.startswith(('VLLM_','FLASHINFER_','TRITON_','TORCHINDUCTOR_'))};env.update(CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',XDG_CACHE_HOME=str(cache/'xdg'),VLLM_CACHE_ROOT=str(cache/'vllm'),TRITON_CACHE_DIR=str(cache/'triton'),TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),CUDA_CACHE_PATH=str(cache/'cuda'),FLASHINFER_WORKSPACE_DIR=str(cache/'flashinfer'))
 write(a/'launch.json',{'arm':arm,'panel':panel,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'gpu':telemetry(),'cache_root':str(cache),'pid_controller':os.getpid()})
 t=time.monotonic()
 with (a/'worker.log').open('x') as log:rc=subprocess.call([str(py),'-B',str(R/'code/worker.py'),arm,panel,str(a)],env=env,stdout=log,stderr=subprocess.STDOUT,cwd=root)
 write(a/'end.json',{'returncode':rc,'seconds':time.monotonic()-t,'ended_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'gpu':telemetry()})
 if rc or not (a/'complete.json').exists():raise SystemExit(f'Technical failure, retained {a}; inspect log before retry')
 c=json.loads((a/'complete.json').read_text()); expected=32 if panel=='smoke' else 1024;assert c['rows']==expected
 # Only verify presence and count, not choices or accuracy, before plan is frozen.
 assert sum(1 for _ in (a/'responses.jsonl').open())==expected
 data={'attempt':a.name,'hashes':{p.name:sha(p) for p in a.iterdir() if p.is_file()},'timing':c};write(done,data);return data
def main():
 mode=sys.argv[1] if len(sys.argv)>1 else 'smoke'
 manifest=json.loads((R/'preflight/panel-manifest.json').read_text());assert all(sha(R/n)==h for n,h in manifest['file_hashes'].items())
 if mode=='smoke':
  for arm in ('BF16','NVFP4'):
   run('smoke-'+arm,arm,'smoke');time.sleep(60)
  print('Both technical smoke runs complete; freeze plan before primary',flush=True);return
 plan=json.loads((R/'primary-plan.json').read_text());assert all(sha(R/n)==h for n,h in plan['frozen_hashes'].items());assert len(plan['order'])==40 and plan['order'].count('BF16')==plan['order'].count('NVFP4')==20
 for i,arm in enumerate(plan['order']):
  key=f'primary-{i:02d}-{arm}';already=(work/key/'accepted.json').exists()
  if not already and i:
   prev=work/f'primary-{i-1:02d}-{plan["order"][i-1]}'
   last=json.loads((prev/'accepted.json').read_text());end=json.loads((prev/last['attempt']/'end.json').read_text())
   elapsed=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(end['ended_utc'])).total_seconds()
   if elapsed<plan['cooldown_seconds']:time.sleep(plan['cooldown_seconds']-elapsed)
  run(key,arm,'primary')
  if not already:time.sleep(plan['cooldown_seconds'])
if __name__=='__main__':
 with (work/'controller.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  main()
