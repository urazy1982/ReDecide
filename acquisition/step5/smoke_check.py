from common import *
import sys
api=sys.argv[1] if len(sys.argv)>1 else 'matrix'
panel=read(R/'inputs/smoke-inputs.json')
res={}
for arm in ['BF16','NVFP4']:
    d=R/'smoke'/f'{arm}-{api}';s=verify_seal(d,panel,'ABBA',api);a=d/s['attempt']
    rows=[json.loads(l) for l in (d/'records.jsonl').read_text().splitlines()]
    std=read(a/'optional-standard.json')
    o=res[arm]={'validated_score_vectors':len(rows),'optional_status':std['status'],'optional_checks':[],'cached_tokens_by_pass':{str(i):[r['num_cached_tokens'] for r in rows if r['pass_index']==i] for i in range(4)}}
    if std['status']=='supported':
        for item in panel[:4]:
            x=[r for r in std['items'] if r['id']==item['id']]
            assert [r['token_id'] for r in x]==item['option_ids']
            for r,t in zip(x,item['option_ids'],strict=True):
                assert r['realized_input_sha256']==tokenhash(item['ids']+[t]) and r['scored_position']==len(item['ids']) and r['prompt_logprobs_length']==len(item['ids'])+1 and math.isfinite(r['score'])
            b=next(r for r in rows if r['route']=='B' and r['id']==item['id'])
            score=[r['score'] for r in x];diff=[u-v for u,v in zip(b['option_logprobs'],score,strict=True)]
            o['optional_checks'].append({'id':item['id'],'position':len(item['ids']),'option_ids':item['option_ids'],'matrix_shape':b.get('matrix_shape'),'individual_prompt_logprobs_lengths':[r['prompt_logprobs_length'] for r in x],'matrix_minus_individual':diff,'max_abs':max(map(abs,diff))})
print(json.dumps(res,indent=2))
