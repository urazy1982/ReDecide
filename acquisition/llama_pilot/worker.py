"""Public offline LLM generate calls only; no gold, no answer scoring."""
from common import *
import os,sys,time,inspect,traceback
from vllm import LLM,SamplingParams,RequestOutput
def output_check(o,ids):
    assert list(o.prompt_token_ids)==ids and o.finished and len(o.outputs)==1
    assert len(o.outputs[0].token_ids)==1
def individual(llm,batch):
    requests=[(r,t) for r in batch for t in r['option_ids']]
    result=[]
    for j in range(0,len(requests),32):
        group=requests[j:j+32]
        outputs=llm.generate([{'prompt_token_ids':r['ids']+[t]} for r,t in group],SamplingParams(temperature=0,top_p=1,max_tokens=1,prompt_logprobs=1),use_tqdm=False)
        assert len(outputs)==len(group)
        for (r,t),o in zip(group,outputs,strict=True):
            ids=r['ids']+[t];output_check(o,ids)
            lp=o.prompt_logprobs; assert len(lp)==len(ids) and lp[0] is None and t in lp[len(r['ids'])]
            v=lp[len(r['ids'])][t].logprob;assert math.isfinite(v)
            result.append({'id':r['id'],'token_id':t,'score':v,'realized_input_sha256':tokenhash(ids),'prompt_logprobs_length':len(lp),'scored_position':len(ids)-1,'num_cached_tokens':o.num_cached_tokens})
    return result
def main():
    arm,panel,seq,b_api,out=sys.argv[1:];out=Path(out)
    rows=read(R/'inputs'/f'{panel}-inputs.json')
    manifest=read(R/'preflight/environment.json');model=manifest['models'][arm]
    t=time.monotonic();llm=LLM(model=model['path'],**SETTINGS); startup=time.monotonic()-t
    put(out/'runtime.json',{'pid':os.getpid(),'checkpoint':model['revision'],'model_files':model['files'],'llm_settings':SETTINGS,'startup_seconds':startup,'gpu':telemetry(),'sampling_params_signature':str(inspect.signature(SamplingParams)),'request_output_signature':str(inspect.signature(RequestOutput))})
    timings=[]
    with (out/'records.jsonl').open('x') as f:
        for i,route in enumerate(seq):
            pt=time.monotonic()
            for j in range(0,len(rows),32):
                batch=rows[j:j+32];bt=time.monotonic();records=[]
                if route=='B' and b_api=='individual':
                    got=individual(llm,batch)
                    k=0
                    for r in batch:
                        n=len(r['option_ids']);g=got[k:k+n];k+=n
                        assert [x['token_id'] for x in g]==r['option_ids']
                        records.append(dict(api='prompt_logprobs=1',option_logprobs=[x['score'] for x in g],realized_input_sha256=[x['realized_input_sha256'] for x in g],appended_token_ids=r['option_ids'],scored_position=len(r['ids']),prompt_logprobs_lengths=[x['prompt_logprobs_length'] for x in g],num_cached_tokens=[x['num_cached_tokens'] for x in g]))
                else:
                    ids=[r['ids'] if route=='A' else r['ids']+[r['option_ids'][0]] for r in batch]
                    params=[SamplingParams(temperature=0,top_p=1,max_tokens=1,**({'logprob_token_ids':r['option_ids']} if route=='A' else {'prompt_logprob_token_ids':[r['option_ids']],'prompt_logprob_start':len(r['ids'])-1})) for r in batch]
                    outputs=llm.generate([{'prompt_token_ids':p} for p in ids],params,use_tqdm=False)
                    for r,p,o in zip(batch,ids,outputs,strict=True):
                        output_check(o,p);c=o.outputs[0]
                        rec=dict(realized_input_sha256=tokenhash(p),request_id=o.request_id,num_cached_tokens=o.num_cached_tokens,finish_reason=c.finish_reason)
                        if route=='A':
                            assert len(c.logprobs)==1
                            lp=c.logprobs[0]
                            rec.update(api='logprob_token_ids',greedy_token_id=c.token_ids[0],option_logprobs=[lp[t].logprob for t in r['option_ids']])
                        else:
                            mat=o.prompt_token_id_logprobs
                            assert mat is not None and list(mat.shape)==[1,len(r['option_ids'])]
                            rec.update(api='prompt_logprob_token_ids',appended_token_id=p[-1],matrix_shape=list(mat.shape),prompt_logprob_start=len(r['ids'])-1,scored_position=len(r['ids']),option_logprobs=mat[0].tolist(),post_append_generated_token_id=c.token_ids[0])
                        records.append(rec)
                for r,rec in zip(batch,records,strict=True):
                    rec.update(pass_index=i,route=route,id=r['id'],input_sha256=r['input_sha256'],option_ids=r['option_ids'],batch=j//32,batch_seconds=time.monotonic()-bt)
                    validate_row(rec,r,i,route,b_api)
                    f.write(json.dumps(rec,allow_nan=False)+'\n')
                f.flush()
            timings.append({'pass_index':i,'route':route,'seconds':time.monotonic()-pt,'gpu':telemetry()})
            print('PASS COMPLETE',i,route,timings[-1]['seconds'],flush=True)
    if panel=='smoke':
        try:put(out/'optional-standard.json',{'status':'supported','items':individual(llm,rows[:4])})
        except Exception:put(out/'optional-standard.json',{'status':'failed','traceback':traceback.format_exc()})
    put(out/'complete.json',{'rows':len(rows)*len(seq),'startup_seconds':startup,'passes':timings})
if __name__=='__main__':main()
