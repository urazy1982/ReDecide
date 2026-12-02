"""Ordinary public offline vLLM inference; no runtime internals or instrumentation."""
import json, math, sys, time, os
from pathlib import Path
from vllm import LLM, SamplingParams
def main():
    R=Path(__file__).resolve().parents[1]; arm, panel, attempt=sys.argv[1:]; out=Path(attempt)
    manifest=json.loads((R/'preflight/panel-manifest.json').read_text()); rows=json.loads((R/f'{panel}-inputs.json').read_text()); model=manifest['models'][arm]['path']
    settings=dict(max_model_len=1024,max_num_seqs=32,dtype='bfloat16',gpu_memory_utilization=0.85,seed=0,generation_config='vllm')
    t=time.monotonic(); llm=LLM(model=model,**settings); startup=time.monotonic()-t
    (out/'runtime.json').write_text(json.dumps({'startup_seconds':startup,'llm_settings':settings,'checkpoint':manifest['models'][arm]['revision'],'pid':os.getpid()},indent=2))
    t=time.monotonic()
    with (out/'responses.jsonl').open('x') as f:
     for start in range(0,len(rows),32):
      batch=rows[start:start+32]
      params=[SamplingParams(temperature=0,top_p=1,max_tokens=1,logprob_token_ids=r['option_ids']) for r in batch]
      tb=time.monotonic(); result=llm.generate([{'prompt_token_ids':r['ids']} for r in batch],params,use_tqdm=False); seconds=time.monotonic()-tb
      assert len(result)==len(batch)
      for r,o in zip(batch,result):
       assert list(o.prompt_token_ids)==r['ids']; c=o.outputs[0]; assert len(c.token_ids)==1 and len(c.logprobs)==1
       lp=c.logprobs[0]; scores=[lp[i].logprob for i in r['option_ids']];assert all(math.isfinite(x) for x in scores)
       a=chr(65+max(range(len(scores)),key=scores.__getitem__))
       record={'id':r['id'],'input_sha256':r['input_sha256'],'request_id':o.request_id,'sampled_token_ids':list(c.token_ids),'sampled_text':c.text,'sampled_logprob':lp[c.token_ids[0]].logprob,'option_ids':r['option_ids'],'option_logprobs':scores,'answer':a,'valid':True,'finish_reason':c.finish_reason,'batch':start//32,'batch_seconds':seconds}
       f.write(json.dumps(record,allow_nan=False)+'\n')
      f.flush()
    (out/'complete.json').write_text(json.dumps({'rows':len(rows),'inference_seconds':time.monotonic()-t,'startup_seconds':startup},indent=2))
if __name__ == "__main__":
    main()
