"""Public vLLM scoring, historical routes A/B, no gold access."""
from common import *
import os,sys,time
from vllm import LLM,SamplingParams
def main():
 spec=read(Path(sys.argv[1]));out=Path(sys.argv[2]);arm=spec['arm']
 panel=read(R/'inputs'/('smoke-inputs.json' if spec['kind']=='smoke' else 'primary-inputs.json'))
 model=read(R/'preflight/environment.json')['models']['NVFP4'];settings={**SETTINGS,**ARMS[arm]}
 t=time.monotonic();llm=LLM(model=model['path'],**settings);startup=time.monotonic()-t
 put(out/'runtime.json',{'pid':os.getpid(),'checkpoint':model['revision'],'model_files':model['files'],'requested':settings,'startup_seconds':startup,'gpu':telemetry()})
 timings=[]
 with (out/'records.jsonl').open('x') as f:
  for i,route in enumerate(spec['routes']):
   pt=time.monotonic()
   for j in range(0,len(panel),32):
    batch=panel[j:j+32];bt=time.monotonic()
    ids=[p['ids'] if route=='A' else p['ids']+[p['option_ids'][0]] for p in batch]
    params=[SamplingParams(temperature=0,top_p=1,max_tokens=1,**({'logprob_token_ids':p['option_ids']} if route=='A' else {'prompt_logprob_token_ids':[p['option_ids']],'prompt_logprob_start':len(p['ids'])-1})) for p in batch]
    outputs=llm.generate([{'prompt_token_ids':q} for q in ids],params,use_tqdm=False)
    for p,q,o in zip(batch,ids,outputs,strict=True):
     assert list(o.prompt_token_ids)==q and o.finished and len(o.outputs)==1
     c=o.outputs[0];assert len(c.token_ids)==1
     row=dict(id=p['id'],pass_index=i,route=route,input_sha256=p['input_sha256'],realized_input_sha256=tokenhash(q),option_ids=p['option_ids'],scored_position=len(p['ids']),request_id=o.request_id,num_cached_tokens=o.num_cached_tokens,finish_reason=c.finish_reason,batch=j//32,batch_seconds=time.monotonic()-bt)
     if route=='A':
      assert len(c.logprobs)==1
      row.update(api='logprob_token_ids',greedy_token_id=c.token_ids[0],option_logprobs=[c.logprobs[0][k].logprob for k in p['option_ids']])
     else:
      mat=o.prompt_token_id_logprobs;assert mat is not None and list(mat.shape)==[1,len(p['option_ids'])]
      row.update(api='prompt_logprob_token_ids',appended_token_id=q[-1],matrix_shape=list(mat.shape),prompt_logprob_start=len(p['ids'])-1,option_logprobs=mat[0].tolist(),post_append_generated_token_id=c.token_ids[0])
     assert all(math.isfinite(x) for x in row['option_logprobs'])
     f.write(json.dumps(row,allow_nan=False)+'\n')
    f.flush()
   timings.append({'pass_index':i,'route':route,'seconds':time.monotonic()-pt,'gpu':telemetry()})
   print('PASS COMPLETE',i,route,timings[-1]['seconds'],flush=True)
 put(out/'complete.json',{'rows':len(panel)*len(spec['routes']),'startup_seconds':startup,'passes':timings})
if __name__=='__main__':main()
