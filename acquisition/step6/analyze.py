"""CPU only. Reads sealed raw records after acquisition; gold loaded here only."""
from common import *
from statistics6 import *
from zipfile import ZipFile
from itertools import combinations
from collections import Counter
import time
def counts_mat(v):
 n=len(v);m=np.zeros((n,n),dtype=np.int64)
 for i,j in combinations(range(n),2):m[i,j]=m[j,i]=np.count_nonzero(v[i]!=v[j])
 return m
def score(rows,gold=None):
 vals=[np.array(r['option_logprobs'],dtype=np.float64) for r in rows]
 ans=np.array([np.argmax(v) for v in vals]);return {'ans':ans,'correct':ans==gold if gold is not None else None,'scores':vals,'tokens':np.array([r.get('greedy_token_id',-1) for r in rows])}
def process_mean_count(values,N):
 out=mean_summary([i/N for i in values]);out.update(numerator=int(sum(values)),denominator=len(values)*N);return out
def summarize(starts,N):
 result={}
 for route in 'AB':
  first=[p[route][0] for _,p in starts];repeat=[p[route][1] for _,p in starts]
  out=result[route]={}
  for key,name in [('ans','choice'),('correct','correctness')]+([('tokens','token')] if route=='A' else []):
   vals=[a[key] for a in first];out['restart_'+name]=jackknife(counts_mat(vals),N)
   out['within_'+name]=process_mean_count([int(np.count_nonzero(a[key]!=b[key])) for a,b in zip(first,repeat)],N)
  acc=[int(a['correct'].sum()) for a in first];out['accuracy']=process_mean_count(acc,N);out['accuracy_count_range']=[min(acc),max(acc)] if acc else None
  out['items_any_choice_disagreement']=int(np.count_nonzero(np.ptp(np.stack([a['ans'] for a in first]),axis=0))) if first else None
  out['pair_counts']=[{'left':starts[i][0]['id'],'right':starts[j][0]['id'],'choice_diff':int(np.count_nonzero(first[i]['ans']!=first[j]['ans'])),'correctness_diff':int(np.count_nonzero(first[i]['correct']!=first[j]['correct'])),'token_diff':int(np.count_nonzero(first[i]['tokens']!=first[j]['tokens'])) if route=='A' else None} for i,j in combinations(range(len(first)),2)]
 result['cross_route']={key:process_mean_count([int(np.count_nonzero(p['A'][0][field]!=p['B'][0][field])) for _,p in starts],N) for field,key in [('ans','choice'),('correct','correctness')]}
 result['paired_A_minus_B']={}
 for k in ['restart_choice','restart_correctness','within_choice','within_correctness','accuracy']:
  a=result['A'][k]['process_values'];b=result['B'][k]['process_values'];result['paired_A_minus_B'][k]=mean_summary(np.array(a)-np.array(b)) if a and b else None
 result['sequence_strata']={}
 for seq in ['ABBA','BAAB']:
  g=[(s,p) for s,p in starts if s['routes']==seq]
  result['sequence_strata'][seq]={r:{'starts':len(g),'restart_choice':jackknife(counts_mat([p[r][0]['ans'] for _,p in g]),N),'within_choice':process_mean_count([int(np.count_nonzero(p[r][0]['ans']!=p[r][1]['ans'])) for _,p in g],N)} for r in 'AB'}
 return result
def vec_summary(v):
 if not v:return None
 a=np.concatenate([np.ravel(x) for x in v])
 return {'n':int(len(a)),'mean':float(a.mean()),'median':float(np.median(a)),'p95':float(np.quantile(a,.95)),'max':float(a.max())}
def reference_analysis(plan,subset):
 out={};hist={a:[] for a in ['BF16','NVFP4']}
 ids={p['id']:p for p in subset}
 with ZipFile(A5) as z:
  historical=json.loads(z.read('inputs/step5-plan.json'))
  for s in historical['order']:
   base='starts/'+s['id']+'/';seal=json.loads(z.read(base+'accepted.json'));raw=z.read(base+'records.jsonl');assert hbytes(raw)==seal['records_sha256']
   first=s['routes'].index('A');rows=[json.loads(l) for l in raw.splitlines()][first*1024:(first+1)*1024]
   m={r['id']:r for r in rows}
   for p in subset:
    r=m[p['id']];assert (r['input_sha256'],r['option_ids'])==(p['input_sha256'],p['option_ids'])
   hist[s['precision']].append([m[p['id']] for p in subset])
 for arm in ['BF16','NVFP4']:
  refs=[]
  for s in plan['reference_order']:
   if s['arm']!=arm:continue
   d=R/'acquisition/reference'/s['id']
   if not (d/'accepted.json').exists():continue
   seal=verify_seal(d,subset,s);refs.append([json.loads(l) for l in (d/seal['attempt']/'records.jsonl').read_text().splitlines()])
  x=out[arm]={'reference_repeats':len(refs),'planned_repeats':3 if arm=='BF16' else 0,'status':'NVFP4_REFERENCE_NOT_FEASIBLE' if arm=='NVFP4' else ('COMPLETE' if len(refs)==3 else 'INCOMPLETE'),'strata':{}}
  if not refs:continue
  h=[score(z) for z in hist[arm]];ref=[score(z) for z in refs];modal=[]
  for i,p in enumerate(subset):
   co=Counter(int(z['ans'][i]) for z in h);modal.append(min(co,key=lambda k:(-co[k],k)))
  for group in ['all','high','low']:
   ix=[i for i,p in enumerate(subset) if group=='all' or p['stratum']==group];n=len(ix)
   raw=[];rel=[];agree=0;den=0
   for a in ref:
    for b in h:
     for i in ix:
      v=a['scores'][i];w=b['scores'][i];raw.append(np.abs(v-w));rel.append(np.abs((v-v.max())-(w-w.max())));agree+=int(a['ans'][i]==b['ans'][i]);den+=1
   repeat_diff=sum(int(a['ans'][i]!=b['ans'][i]) for a,b in combinations(ref,2) for i in ix)
   spread=[np.ptp(np.stack([a['scores'][i] for a in ref]),axis=0) for i in ix]
   normspread=[np.ptp(np.stack([a['scores'][i]-a['scores'][i].max() for a in ref]),axis=0) for i in ix]
   modal_agree=sum(int(a['ans'][i]==modal[i]) for a in ref for i in ix)
   x['strata'][group]={'items':n,'historical_starts':len(h),'reference_repeats':len(ref),'verified_option_id_alignment':True,'absolute_logprob_diff':vec_summary(raw),'relative_max_normalized_diff':vec_summary(rel),'choice_agreement':{'numerator':agree,'denominator':den},'modal_choice_agreement':{'numerator':modal_agree,'denominator':len(ref)*n},'reference_repeat_choice_disagreement':{'numerator':repeat_diff,'denominator':len(ref)*(len(ref)-1)//2*n},'reference_repeated_absolute_score_spread':vec_summary(spread),'reference_repeated_relative_score_spread':vec_summary(normspread)}
 return out
def main():
 t=time.monotonic();f=read(R/'freeze.json');assert all(sha(R/n)==h for n,h in f['hashes'].items())
 plan=read(R/'primary-plan.json');panel=read(R/'inputs/primary-inputs.json');gold=read(R/'inputs/primary-gold.json');assert [p['id'] for p in panel]==[g['id'] for g in gold]
 N=len(panel);target=np.array([ord(g['gold'])-65 for g in gold]);groups={a:[] for a in plan['feasible_arms']}
 for s in plan['order']:
  d=R/'acquisition/primary'/s['id']
  if not (d/'accepted.json').exists():continue
  seal=verify_seal(d,panel,s);rows=[json.loads(l) for l in (d/seal['attempt']/'records.jsonl').read_text().splitlines()]
  p={'A':[],'B':[]}
  for i,r in enumerate(s['routes']):p[r].append(score(rows[i*N:(i+1)*N],target))
  groups[s['arm']].append((s,p))
 result={'arms':{},'contrasts':{},'reference':reference_analysis(plan,read(R/'reference-subset.json')['items']),'historical_step5':{},'method':'Conditional process-level t intervals; jackknife pseudovalues for pair U-statistics; Welch independent-arm contrasts; paired process-level route summaries. No pooling. Unbounded intervals may exceed [0,1]. Fixed panel; exchangeability assumptions, n=10.'}
 for arm,starts in groups.items():
  result['arms'][arm]={'accepted_starts':len(starts),'planned_starts':10,**summarize(starts,N)}
 for (a,x),(b,y) in combinations(result['arms'].items(),2):
  if x['accepted_starts']!=10 or y['accepted_starts']!=10:continue
  result['contrasts'][b+' minus '+a]={r:{k:welch(y[r][k]['process_values'],x[r][k]['process_values']) for k in ['restart_choice','restart_correctness','within_choice','within_correctness','accuracy']} for r in 'AB'}
 with ZipFile(A5) as z:
  old=json.loads(z.read('bundled-analysis.json'))
  result['historical_step5']=old['NVFP4']
 put(R/'analysis/results.json',result)
 put(R/'analysis/timing.json',{'analysis_seconds':time.monotonic()-t,'completed_utc':utc()})
if __name__=='__main__':main()
