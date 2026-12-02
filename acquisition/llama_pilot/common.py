import hashlib,json,math,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1]
ROOT=R.parents[1]
ARCHIVE=ROOT/'handoff/SM120-Step4-Observational-20261201T071855045097Z-COMPLETE.zip'
SETTINGS=dict(max_model_len=1024,max_num_seqs=32,dtype='bfloat16',gpu_memory_utilization=.85,seed=0,generation_config='vllm')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def tokenhash(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
def read(p):return json.loads(p.read_text())
def put(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def telemetry():
    return subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,compute_cap,memory.free,memory.total,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip()
def validate_row(r,item,i,route,b_api):
    assert (r['pass_index'],r['route'],r['id'],r['input_sha256'],r['option_ids'])==(i,route,item['id'],item['input_sha256'],item['option_ids'])
    assert len(r['option_logprobs'])==len(item['option_ids']) and all(math.isfinite(v) for v in r['option_logprobs'])
    ids=item['ids']; opts=item['option_ids']
    if route=='A':
        assert r['realized_input_sha256']==tokenhash(ids) and isinstance(r['greedy_token_id'],int)
        assert r['api']=='logprob_token_ids'
    elif b_api=='matrix':
        assert r['api']=='prompt_logprob_token_ids' and r['realized_input_sha256']==tokenhash(ids+[opts[0]])
        assert r['appended_token_id']==opts[0] and r['matrix_shape']==[1,len(opts)] and r['prompt_logprob_start']==len(ids)-1 and r['scored_position']==len(ids)
    else:
        assert r['api']=='prompt_logprobs=1' and r['realized_input_sha256']==[tokenhash(ids+[t]) for t in opts]
        assert r['appended_token_ids']==opts and r['scored_position']==len(ids) and r['prompt_logprobs_lengths']==[len(ids)+1]*len(opts)
def validate_records(path,panel,seq,b_api):
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    assert len(rows)==len(panel)*len(seq)
    for i,route in enumerate(seq):
        for r,item in zip(rows[i*len(panel):(i+1)*len(panel)],panel,strict=True):validate_row(r,item,i,route,b_api)
    return len(rows)
def verify_seal(d,panel,seq,b_api):
    seal=read(d/'accepted.json')
    assert sha(d/'records.jsonl')==seal['records_sha256']
    assert all(sha(d/n)==h for n,h in seal['hashes'].items())
    assert validate_records(d/'records.jsonl',panel,seq,b_api)==seal['rows']
    assert seal['routes']==seq and seal['b_api']==b_api
    return seal
