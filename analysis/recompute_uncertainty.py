"""Read existing SM120 Step 4/5 public API score records; no model execution."""
import argparse, collections, hashlib, itertools, json, math, pathlib, zipfile
import numpy as np
from scipy.stats import t

def sha(b): return hashlib.sha256(b).hexdigest()
def token_hash(ids): return sha(json.dumps(ids,separators=(',', ':')).encode())
def read(z,p): return json.loads(z.read(p))
def load(path, step):
    z=zipfile.ZipFile(path)
    assert z.testzip() is None
    pre='inputs/' if step==5 else ''
    items=read(z,pre+'primary-inputs.json')
    gold=read(z,pre+'primary-gold.json')
    assert [r['id'] for r in items]==[r['id'] for r in gold]
    g=np.array([ord(r['gold'])-65 for r in gold])
    out=collections.defaultdict(list)
    seals=rows=0
    if step==5:
        f=read(z,'freeze.json')
        assert all(sha(z.read(p))==v for p,v in f['hashes'].items())
        specs=read(z,'inputs/step5-plan.json')['order']
        dirs=['starts/'+s['id'] for s in specs]
    else:
        dirs=sorted(n.rsplit('/',1)[0] for n in z.namelist() if n.startswith('acquisition/primary-') and n.endswith('/accepted.json'))
        specs=[{'id':d.split('/')[-1],'precision':d.rsplit('-',1)[-1],'routes':'A'} for d in dirs]
    for d,s in zip(dirs,specs):
        a=read(z,d+'/accepted.json')
        attempt=d+'/'+a['attempt']
        if step==5:
            assert a['spec']==s
            for p,v in a['hashes'].items():
                assert sha(z.read(d+'/'+p))==v
                seals+=1
            raw=z.read(d+'/records.jsonl')
            assert sha(raw)==a['records_sha256'] and raw==z.read(attempt+'/records.jsonl')
        else:
            for p,v in a['hashes'].items():
                assert sha(z.read(attempt+'/'+p))==v
                seals+=1
            raw=z.read(attempt+'/responses.jsonl')
        records=[json.loads(l) for l in raw.splitlines()]
        assert len(records)==len(items)*len(s['routes'])
        rowsets=collections.defaultdict(list)
        for k,route in enumerate(s['routes']):
            score=[]
            for r,item in zip(records[k*len(items):(k+1)*len(items)],items):
                assert (r['id'],r['input_sha256'],r['option_ids'])==(item['id'],item['input_sha256'],item['option_ids'])
                assert len(r['option_logprobs'])==len(item['option_ids']) and all(math.isfinite(x) for x in r['option_logprobs'])
                if step==5:
                    assert r['pass_index']==k and r['route']==route
                    assert r['realized_input_sha256']==token_hash(item['ids']+([item['option_ids'][0]] if route=='B' else []))
                    if route=='B': assert r['matrix_shape']==[1,len(item['option_ids'])] and r['scored_position']==len(item['ids']) and r['prompt_logprob_start']==len(item['ids'])-1
                score.append(np.argmax(r['option_logprobs']))
                rows+=1
            rowsets[route].append(score)
        for r,v in rowsets.items(): out[s['precision'],r].append(v)
    return {k:np.array(v) for k,v in out.items()},g,{'archive_sha256':sha(pathlib.Path(path).read_bytes()),'rows':rows,'sealed_file_hashes':seals},z.read(pre+'primary-inputs.json'),z.read(pre+'primary-gold.json')

def restart(a):
    n=len(a); return sum(np.mean(a[i]!=a[j]) for i,j in itertools.combinations(range(n),2))/math.comb(n,2)

def pseudo(a,func):
    n=len(a); estimate=func(a)
    return n*estimate-(n-1)*np.array([func(np.delete(a,i,axis=0)) for i in range(n)])

def summarize(p):
    n=len(p); m=p.mean(); se=p.std(ddof=1)/np.sqrt(n); d=t.ppf(.975,n-1)*se
    return {'estimate_pct':float(100*m),'se_pp':float(100*se),'ci95_pct':[float(100*(m-d)),float(100*(m+d))],'n_starts':n}
def contrast(a,b):
    # Between-arm comparison: independent process clusters, fixed shared item panel.
    v=a.var(ddof=1)/len(a); w=b.var(ddof=1)/len(b)
    se=np.sqrt(v+w); df=(v+w)**2/(v*v/(len(a)-1)+w*w/(len(b)-1))
    d=t.ppf(.975,df)*se; m=a.mean()-b.mean()
    return {'estimate_pp':float(100*m),'ci95_pp':[float(100*(m-d)),float(100*(m+d))],'df':float(df)}

def main():
    p=argparse.ArgumentParser(); p.add_argument('step4');p.add_argument('step5');p.add_argument('output');args=p.parse_args()
    report={}; datasets=[]
    for step,path in [(4,args.step4),(5,args.step5)]:
        data,g,audit,inputs,gold=load(path,step);datasets.append((inputs,gold)); result={'audit':audit,'groups':{},'contrasts':{}}
        ps={}
        for (arm,r),a in data.items():
            n,k,m=a.shape
            assert n==20 and m==1024 and k==(1 if step==4 else 2)
            c=a==g; group={}
            for name,x in [('choice',a),('correctness',c)]:
                first=x[:,0]
                ps[arm,r,name,'restart']=pseudo(first,restart)
                group['restart_'+name]=summarize(ps[arm,r,name,'restart'])
                group['restart_'+name]['count']=int(round(restart(first)*math.comb(n,2)*m))
                group['restart_'+name]['denominator']=math.comb(n,2)*m
                if k==2:
                    ps[arm,r,name,'within']=np.mean(x[:,0]!=x[:,1],axis=1)
                    group['within_'+name]=summarize(ps[arm,r,name,'within'])
                    group['within_'+name]['count']=int(np.sum(x[:,0]!=x[:,1]));group['within_'+name]['denominator']=n*m
            group['accuracy']=summarize(c[:,0].mean(axis=1))
            result['groups'][arm+'_'+r]=group
        for r in ('A','B') if step==5 else ('A',):
            for name in ('choice','correctness'):
                for endpoint in ('restart','within') if step==5 else ('restart',):
                    result['contrasts'][r+'_'+endpoint+'_'+name+'_NVFP4_minus_BF16']=contrast(ps['NVFP4',r,name,endpoint],ps['BF16',r,name,endpoint])
        if step==5:
            for arm in ('BF16','NVFP4'):
                for name in ('choice','correctness'):
                    for endpoint in ('restart','within'):
                        result['contrasts'][arm+'_'+endpoint+'_'+name+'_A_minus_B']=summarize(ps[arm,'A',name,endpoint]-ps[arm,'B',name,endpoint])
        report['step'+str(step)]=result
    assert datasets[0]==datasets[1]
    report['step4_step5_frozen_inputs_and_gold_byte_identical']=True
    report['method']='Fixed-panel conditional approximate 95% t intervals. Restart U-statistic uses delete-one-process jackknife pseudovalues (20 fresh starts per arm). Within and accuracy use per-process means. Between arms Welch, between routes paired process contrasts. No independent-binomial interval; assumes sufficiently exchangeable starts; no population-item or different-device inference; descriptive post-acquisition analysis; no multiplicity adjustment.'
    pathlib.Path(args.output).write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
