import hashlib,json,math,subprocess,datetime,os
from pathlib import Path
R=Path(__file__).resolve().parents[1]; ROOT=R.parents[1]
A5=ROOT/'handoff/SM120-Step5-20261201T115800889144Z-COMPLETE.zip'
A4=ROOT/'handoff/SM120-Step4-Observational-20261201T071855045097Z-COMPLETE.zip'
H5='41bc566a278c79cd7f34a4a03faebdc5e88351f0102bfca26f385c74e4039b47'
H4='0f6fee10442eff1d0a6f3b2ad9f81c5292d5f12e97ac7e9190a7bd253c7b2602'
SETTINGS=dict(max_model_len=1024,max_num_seqs=32,dtype='bfloat16',gpu_memory_utilization=.85,seed=0,generation_config='vllm')
ARMS={'A0':{},'A1':{'kv_cache_dtype':'bfloat16'},'A2':{'kv_cache_dtype':'bfloat16','attention_backend':'FLASH_ATTN'}}
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def hbytes(x):return hashlib.sha256(x).hexdigest()
def tokenhash(ids):return hbytes(json.dumps(ids,separators=(',',':')).encode())
def read(p):return json.loads(p.read_text())
def put(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def telemetry():
 q='name,uuid,compute_cap,driver_version,memory.free,memory.total,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu'
 l=subprocess.check_output(['nvidia-smi','--query-gpu='+q,'--format=csv,noheader,nounits'],text=True).strip().split(', ')
 assert len(l)==11
 return dict(zip(q.split(','),l))
def check_rows(path,panel,seq):
 rows=[json.loads(l) for l in path.read_text().splitlines()]
 assert len(rows)==len(panel)*len(seq)
 for i,route in enumerate(seq):
  for r,p in zip(rows[i*len(panel):(i+1)*len(panel)],panel,strict=True):
   assert (r['pass_index'],r['route'],r['id'],r['input_sha256'],r['option_ids'])==(i,route,p['id'],p['input_sha256'],p['option_ids'])
   ids=p['ids'];o=p['option_ids'];assert tokenhash(ids)==p['input_sha256']
   assert len(r['option_logprobs'])==len(o) and all(math.isfinite(v) for v in r['option_logprobs'])
   if route=='A':
    assert r['api']=='logprob_token_ids' and r['realized_input_sha256']==tokenhash(ids) and isinstance(r['greedy_token_id'],int)
    assert r['scored_position']==len(ids)
   else:
    assert r['api']=='prompt_logprob_token_ids' and r['realized_input_sha256']==tokenhash(ids+[o[0]])
    assert r['appended_token_id']==o[0] and r['matrix_shape']==[1,len(o)] and r['prompt_logprob_start']==len(ids)-1 and r['scored_position']==len(ids)
 return len(rows)
def check_reference(path,panel):
 rows=[json.loads(l) for l in path.read_text().splitlines()];assert len(rows)==len(panel)
 for r,p in zip(rows,panel,strict=True):
  assert (r['id'],r['input_sha256'],r['option_ids'])==(p['id'],p['input_sha256'],p['option_ids'])
  v=r['option_logprobs'];assert len(v)==len(p['option_ids']) and all(math.isfinite(x) for x in v)
  assert r['realized_input_sha256']==tokenhash(p['ids']) and r['scored_position']==len(p['ids']) and r['technical_valid']
  assert r['argmax_index']==max(range(len(v)),key=v.__getitem__) and r['highest_score']==max(v) and abs(r['margin']-(sorted(v)[-1]-sorted(v)[-2]))<1e-8
 return len(rows)
def verify_seal(d, panel, spec):
 s=read(d/'accepted.json');a=d/s['attempt'];assert s['spec']==spec
 assert set(s['hashes'])=={str(p.relative_to(d)) for p in a.iterdir() if p.is_file()}
 assert all(sha(d/n)==h for n,h in s['hashes'].items())
 assert sha(a/'records.jsonl')==s['records_sha256']
 assert (check_reference(a/'records.jsonl',panel) if spec['kind']=='reference' else check_rows(a/'records.jsonl',panel,spec['routes']))==s['rows']
 assert read(a/'end.json')['returncode']==0
 return s
