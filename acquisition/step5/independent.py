"""Independent numerical recomputation from raw scores; CPU only, after acquisition."""
from common import *
import numpy as np
from collections import Counter
from itertools import combinations
from zipfile import ZipFile
import re,datetime
def decode(rows,gold):
    vectors=[np.asarray(r['option_logprobs'],dtype=np.float64) for r in rows]
    ans=np.array([np.argmax(v) for v in vectors]);correct=ans==gold
    return dict(ans=ans,correct=correct,ties=int(sum(np.sum(v==v.max())>1 for v in vectors)),norm=[v-v.max() for v in vectors],tokens=np.array([r.get('greedy_token_id',-1) for r in rows]),cached=[r.get('num_cached_tokens') for r in rows])
def counts(a,b,token=False):
    z={'n':len(a['ans']),'answer_diff':int(np.count_nonzero(a['ans']!=b['ans'])),'correctness_diff':int(np.count_nonzero(a['correct']!=b['correct']))}
    if token:z['token_diff']=int(np.count_nonzero(a['tokens']!=b['tokens']))
    return z
def sum_counts(cs):
    c=Counter()
    for x in cs:c.update(x)
    return dict(c)
def pairs(xs,token=False):
    return sum_counts(counts(a,b,token) for a,b in combinations(xs,2))
def norm_diff(pairs_):
    d=[np.abs(x-y) for a,b in pairs_ for x,y in zip(a['norm'],b['norm'],strict=True)]
    if not d:return None
    v=np.concatenate(d)
    return {'options':len(v),'mean_abs':float(v.mean()),'median_abs':float(np.median(v)),'p95_abs':float(np.quantile(v,.95)),'max_abs':float(v.max())}
def summary(xs,token):
    if not xs:return {'starts':0,'restart_pairs':{}}
    c=pairs(xs,token)
    return {'starts':len(xs),'restart_pairs':c,'per_start_correct':[int(x['correct'].sum()) for x in xs],'accuracy':float(np.mean([x['correct'] for x in xs])),'items_with_any_disagreement':int(np.count_nonzero(np.ptp(np.stack([x['ans'] for x in xs]),axis=0))),'ties':sum(x['ties'] for x in xs)}
def main():
    plan=read(R/'inputs/step5-plan.json');freeze=read(R/'freeze.json') if (R/'freeze.json').exists() else None
    assert all(sha(R/'inputs'/n)==h for n,h in plan['hashes'].items())
    if freeze:assert all(sha(R/n)==h for n,h in freeze['hashes'].items())
    panel=read(R/'inputs/primary-inputs.json');goldrows=read(R/'inputs/primary-gold.json')
    assert [x['id'] for x in panel]==[g['id'] for g in goldrows]
    assert all(tokenhash(x['ids'])==x['input_sha256'] for x in panel)
    gold=np.array([ord(x['gold'])-65 for x in goldrows]);N=len(gold)
    groups={a:[] for a in ['BF16','NVFP4']};runtime={};raw_grid=0
    for spec in plan['order']:
        d=R/'starts'/spec['id']
        if not (d/'accepted.json').exists():continue
        assert freeze is not None
        seal=verify_seal(d,panel,spec['routes'],freeze['b_api']);assert seal['spec']==spec
        a=d/seal['attempt'];launch=read(a/'launch.json');run=read(a/'runtime.json');end=read(a/'end.json')
        assert launch['plan_sha256']==sha(R/'inputs/step5-plan.json') and launch['input_sha256']==sha(R/'inputs/primary-inputs.json')
        assert launch['spec']==spec and launch['settings']==run['llm_settings']==SETTINGS and run['pid']==read(a/'pid.json')['pid'] and end['returncode']==0
        assert launch['environment_sha256']==sha(R/'preflight/environment.json')
        assert set(seal['hashes'])=={str(p.relative_to(d)) for p in a.iterdir() if p.is_file()}
        assert launch['gpu'].split(', ')[:4]==run['gpu'].split(', ')[:4]==read(R/'preflight/environment.json')['gpu'].split(', ')[:4]
        assert run['model_files']==read(R/'preflight/environment.json')['models'][spec['precision']]['files']
        log=(a/'worker.log').read_text()
        runtime[spec['id']]={'pid':run['pid'],'engine_pids':sorted(set(re.findall(r'EngineCore pid=(\d+)',log))),'ordinary_runtime_lines':[l for l in log.splitlines() if any(t in l for t in ['Initializing a V1 LLM engine','Using V2 Model Runner','kv_cache_dtype','Chunked prefill','prefix cach','Graph capturing finished'])]}
        rows=[json.loads(l) for l in (d/'records.jsonl').open()];raw_grid+=len(rows)
        passes={'A':[],'B':[]}
        for i,route in enumerate(spec['routes']):passes[route].append(decode(rows[i*N:(i+1)*N],gold))
        groups[spec['precision']].append((spec,passes))
    # Independently verify chronological fixed-order acceptance and every completed launch cooldown.
    actual_ids=[p.name for p in (R/'starts').glob('*') if (p/'accepted.json').exists()]
    planned=[x['id'] for x in plan['order']]
    assert set(actual_ids)==set(planned[:len(actual_ids)])
    events=[]
    for base in ['smoke','starts']:
        for a in (R/base).glob('*/attempt-*'):
            if not (a/'launch.json').exists():continue
            l=read(a/'launch.json');e=read(a/'end.json') if (a/'end.json').exists() else None
            events.append((l['started_utc'],e['ended_utc'] if e else None,str(a.relative_to(R))))
    events.sort()
    cooldowns=[]
    for prev,nxt in zip(events,events[1:]):
        if prev[1] is not None:
            seconds=(datetime.datetime.fromisoformat(nxt[0])-datetime.datetime.fromisoformat(prev[1])).total_seconds()
            assert seconds>=60, (prev,nxt,seconds)
            cooldowns.append({'previous':prev[2],'next':nxt[2],'seconds':seconds})
    result={'cooldowns':cooldowns,'plan_sha256' :sha(R/'inputs/step5-plan.json'),'accepted_grid_rows':raw_grid,'planned_rows':163840,'arms':{},'runtime':runtime}
    # Every resample weights shared item IDs identically in all arms/routes; no pairwise-binomial inference.
    item_rates={}
    for arm,starts in groups.items():
        out=result['arms'][arm]={'accepted_starts':len(starts),'planned_starts':20}
        for route in 'AB':
            token=route=='A';xs=[p[route][0] for _,p in starts]
            inner=[(p[route][0],p[route][1]) for _,p in starts]
            y=out[route]=summary(xs,token)
            y['within_start_repeats']=sum_counts(counts(a,b,token) for a,b in inner)
            y['repeat_accuracy']=float(np.mean([b['correct'] for _,b in inner])) if inner else None
            y['repeat_ties']=sum(b['ties'] for _,b in inner)
            y['within_norm_difference']=norm_diff(inner)
            y['pair_counts']=[{'left':starts[i][0]['id'],'right':starts[j][0]['id'],**counts(xs[i],xs[j],token)} for i,j in combinations(range(len(xs)),2)]
            y['leave_one_start_out']={s['id']:pairs(xs[:i]+xs[i+1:],token) for i,(s,_) in enumerate(starts)}
            y['leave_one_out_rate_range']={k:[min(vals),max(vals)] if vals else None for k in ['answer_diff','correctness_diff'] for vals in [[c[k]/c['n'] for c in y['leave_one_start_out'].values() if c.get('n')]]}
            y['early_late']={k:summary(v,token) for k,v in [('early',xs[:10]),('late',xs[10:])]}
            y['sequence_strata']={}
            for seq in ['ABBA','BAAB']:
                ss=[p[route] for s,p in starts if s['routes']==seq]
                y['sequence_strata'][seq]={'first':summary([p[0] for p in ss],token),'within':sum_counts(counts(*p,token) for p in ss),'repeat_correct':[int(p[1]['correct'].sum()) for p in ss]}
            if len(xs)>1:
                item_rates[(arm,route)]=np.stack([np.mean([a[k]!=b[k] for a,b in combinations(xs,2)],axis=0) for k in ['ans','correct']])
            if xs:
                y['greedy_token_counts']=dict(Counter(str(t) for x in xs for t in x['tokens'])) if token else None
                y['first_pass_num_cached_tokens_counts']=dict(Counter(str(v) for x in xs for v in x['cached']))
                y['repeat_pass_num_cached_tokens_counts']=dict(Counter(str(v) for _,x in inner for v in x['cached']))
        matched=[(p['A'][0],p['B'][0]) for _,p in starts]
        out['matched_first_A_vs_first_B']=sum_counts(counts(a,b) for a,b in matched)
        out['matched_normalized_score_difference']=norm_diff(matched)
    rng=np.random.default_rng(2026120105);indices=rng.integers(0,N,(2000,N))
    boot={k:a[:,indices].mean(axis=2) for k,a in item_rates.items()}
    result['shared_item_cluster_sensitivity']={'method':'2000 same-item resamples, fixed observed starts; descriptive sensitivity, not independent-pair CI','rate_order':['answer','correctness'],'rates':{f'{a}-{r}':np.quantile(v,[.025,.5,.975],axis=1).tolist() for (a,r),v in boot.items()},'NVFP4_minus_BF16':{r:np.quantile(boot['NVFP4',r]-boot['BF16',r],[.025,.5,.975],axis=1).tolist() for r in 'AB' if ('NVFP4',r) in boot and ('BF16',r) in boot}}
    assert sha(ARCHIVE)==plan['source_archive_sha256']
    with ZipFile(ARCHIVE) as z:
        old={a:[] for a in groups}
        for name in sorted(z.namelist()):
            if not re.fullmatch(r'acquisition/primary-\d\d-(BF16|NVFP4)/attempt-\d+/responses.jsonl',name):continue
            base=name.split('/attempt-')[0];s=json.loads(z.read(base+'/accepted.json'))
            if name!=base+'/'+s['attempt']+'/responses.jsonl':continue
            assert hashlib.sha256(z.read(name)).hexdigest()==s['hashes']['responses.jsonl']
            rows=[json.loads(l) for l in z.read(name).splitlines()]
            assert len(rows)==N
            for r,x in zip(rows,panel,strict=True):
                assert (r['id'],r['input_sha256'],r['option_ids'])==(x['id'],x['input_sha256'],x['option_ids'])
                assert len(r['option_logprobs'])==len(x['option_ids']) and all(math.isfinite(v) for v in r['option_logprobs'])
                r['greedy_token_id']=r['sampled_token_ids'][0]
            old[base.split('-')[-1]].append(decode(rows,gold))
        for arm,xs in old.items():
            assert len(xs)==20,(arm,len(xs))
            new=[p['A'][0] for _,p in groups[arm]]
            result['arms'][arm]['historical_step4_A']={'historical':summary(xs,True),'new_vs_historical':sum_counts(counts(a,b,True) for a in new for b in xs),'new_vs_historical_norm_difference':norm_diff((a,b) for a in new for b in xs)}
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
