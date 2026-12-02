from pathlib import Path
from collections import Counter
from datetime import datetime
import hashlib,json,statistics
R=Path(__file__).resolve().parents[1];root=R.parents[1];J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
plan=J(R/'primary-plan.json');assert all(sha(R/n)==h for n,h in plan['frozen_hashes'].items());assert sha(R/'primary-plan.json')==(R/'primary-plan.sha256').read_text().split()[0]
starts=[];failures=[];work=R/'acquisition';expected={f'primary-{i:02d}-{a}' for i,a in enumerate(plan['order'])};assert {p.name for p in work.glob('primary-*') if p.is_dir()}==expected
for i,arm in enumerate(plan['order']):
 d=work/f'primary-{i:02d}-{arm}';seal=J(d/'accepted.json');a=d/seal['attempt'];assert all(sha(a/n)==h for n,h in seal['hashes'].items());start=J(a/'launch.json');end=J(a/'end.json');runtime=J(a/'runtime.json');complete=J(a/'complete.json');assert start['arm']==arm and start['panel']=='primary' and end['returncode']==0 and complete['rows']==1024
 assert runtime['llm_settings']=={'max_model_len':1024,'max_num_seqs':32,'dtype':'bfloat16','gpu_memory_utilization':0.85,'seed':0,'generation_config':'vllm'}
 assert '621.40' in start['gpu'] and '621.40' in end['gpu'];assert runtime['checkpoint']==J(R/'preflight/panel-manifest.json')['models'][arm]['revision']
 starts.append({'start':d.name,'arm':arm,'pid':runtime['pid'],'launch':start['started_utc'],'end':end['ended_utc'],'runtime_seconds':end['seconds'],'startup_seconds':runtime['startup_seconds'],'inference_seconds':complete['inference_seconds'],'result_sha256':seal['hashes']['responses.jsonl']})
 for attempt in d.glob('attempt-*'):
  if attempt!=a: failures.append({'start':d.name,'attempt':attempt.name,'end':J(attempt/'end.json') if (attempt/'end.json').exists() else None})
assert Counter(x['arm'] for x in starts)=={'BF16':20,'NVFP4':20}
assert len(set(x['pid'] for x in starts))==40
for x,y in zip(starts,starts[1:]):assert datetime.fromisoformat(y['launch'])>=datetime.fromisoformat(x['end'])
gaps=[(datetime.fromisoformat(y['launch'])-datetime.fromisoformat(x['end'])).total_seconds() for x,y in zip(starts,starts[1:])];assert min(gaps)>=59.99
elapsed=(datetime.fromisoformat(starts[-1]['end'])-datetime.fromisoformat(starts[0]['launch'])).total_seconds()
# Historical sealed archives are still their original hashes in both locations.
for line in (R/'audit/source-archives.sha256').read_text().splitlines():
 h,n=line.split('  ',1);assert sha(Path(n))==h,n
analysis=J(R/'analysis.json');assert all(analysis[f'primary-{arm}']['completed']==20 and analysis[f'primary-{arm}']['counts']['items']==194560 for arm in ['BF16','NVFP4'])
summary={'primary_completed':40,'primary_failures':failures,'starts':starts,'total_items':40960,'elapsed_seconds':elapsed,'cooldown_seconds':{'min':min(gaps),'mean':statistics.mean(gaps),'max':max(gaps)},'runtime_seconds':{arm:{'mean':statistics.mean(x['runtime_seconds'] for x in starts if x['arm']==arm),'min':min(x['runtime_seconds'] for x in starts if x['arm']==arm),'max':max(x['runtime_seconds'] for x in starts if x['arm']==arm)} for arm in ['BF16','NVFP4']},'validation':'All frozen files, plan hash, 40 distinct PIDs and accepted seals, 40960 rows, exact order, cooldown, settings, driver and checkpoint identities, historical source ZIPs reverified.'}
(R/'final-validation.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='starts'},indent=2))
