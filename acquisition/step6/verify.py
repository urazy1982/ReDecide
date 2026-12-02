"""Independent post-acquisition audit from raw JSONL, no acquisition imports or GPU."""
from common import *
from itertools import combinations
from collections import Counter
from zipfile import ZipFile
from preflight import historical
from runtime_audit import extract,validate
import sys
import time
def main():
 t=time.monotonic();f=read(R/'freeze.json');assert all(sha(R/n)==v for n,v in f['hashes'].items())
 assert historical()==read(R/'preflight/environment.json')['historical_archives']
 assert sha(A5)==H5 and sha(A4)==H4
 subprocess.run([sys.executable,'-B',str(R/'source/select_reference.py')],check=True)
 with ZipFile(A5) as z:
  old=json.loads(z.read('freeze.json'))
  for n in ['inputs/primary-inputs.json','inputs/primary-gold.json']:assert hbytes(z.read(n))==sha(R/n)==old['hashes'][n]
 panel=read(R/'inputs/primary-inputs.json');gold=read(R/'inputs/primary-gold.json');targets=[ord(g['gold'])-65 for g in gold]
 assert [p['id'] for p in panel]==[g['id'] for g in gold] and len({p['id'] for p in panel})==1024
 plan=read(R/'primary-plan.json');sub=read(R/'reference-subset.json')['items'];assert len({p['id'] for p in sub})==64
 by={p['id']:p for p in panel}
 assert all(all(x[k]==by[x['id']][k] for k in ['input_sha256','ids','option_ids']) for x in sub)
 assert Counter(p['stratum'] for p in sub)=={'high':32,'low':32}
 specs={s['id']:s for s in plan['order']+plan['reference_order']+[{'id':'smoke-'+a,'kind':'smoke','arm':a,'routes':'ABBA'} for a in ARMS]}
 starts={a:[] for a in plan['feasible_arms']};accepted=[];attempts=[];pids=[];reference_answers=[]
 for kind in ['smoke','primary','reference']:
  for d in sorted((R/'acquisition'/kind).glob('*')):
   if not d.is_dir():continue
   spec=specs[d.name];assert spec['kind']==kind
   for a in sorted(d.glob('attempt-*')):
    l=read(a/'launch.json');end=read(a/'end.json') if (a/'end.json').exists() else None
    assert l['spec']==spec and l['cache_initially_empty'] and l['environment_sha256']==sha(R/'preflight/environment.json')
    if kind!='smoke':assert l['freeze_sha256']==sha(R/'freeze.json')
    attempts.append({'path':str(a.relative_to(R)),'spec':spec,'started':l['started_utc'],'ended':end['ended_utc'] if end else None,'seconds':end['seconds'] if end else None,'rc':end['returncode'] if end else None,'failure':read(a/'failure.json')['gate'] if (a/'failure.json').exists() else None})
   if not (d/'accepted.json').exists():continue
   seal=read(d/'accepted.json');assert seal['spec']==spec
   a=d/seal['attempt'];assert not (a/'failure.json').exists() and read(a/'end.json')['returncode']==0
   assert set(seal['hashes'])=={str(p.relative_to(d)) for p in a.iterdir() if p.is_file()}
   for n,h in seal['hashes'].items():assert sha(d/n)==h
   raw=a/'records.jsonl';assert sha(raw)==seal['records_sha256']
   runtime=read(a/'runtime.json');assert runtime['pid']==read(a/'pid.json')['pid'];pids.append(runtime['pid'])
   if kind=='primary':
    audit=extract((a/'worker.log').read_text());assert audit==read(a/'effective-runtime.json');validate(audit,spec['arm'])
   elif kind=='reference':
    assert runtime['attn_implementation']=='eager' and runtime['dtype_counts'].keys()=={'torch.bfloat16'} and not runtime['training']
   rows=[json.loads(l) for l in raw.read_text().splitlines()]
   expected=sub if kind=='reference' else (panel if kind=='primary' else read(R/'inputs/smoke-inputs.json'))
   seq=spec.get('routes','R');assert len(rows)==len(expected)*len(seq)==seal['rows']
   passes={'A':[],'B':[]};N=len(expected)
   for i,route in enumerate(seq):
    vals=[];tokens=[]
    for row,p in zip(rows[i*N:(i+1)*N],expected,strict=True):
     assert row['id']==p['id'] and row['input_sha256']==p['input_sha256']==tokenhash(p['ids']) and row['option_ids']==p['option_ids']
     v=row['option_logprobs'];assert len(v)==len(p['option_ids']) and all(math.isfinite(x) for x in v)
     answer=sorted(range(len(v)),key=lambda k:(-v[k],k))[0];vals.append(answer)
     assert row['scored_position']==len(p['ids'])
     if kind=='reference':
      assert row['argmax_index']==answer and row['realized_input_sha256']==tokenhash(p['ids']) and row['pid']==runtime['pid']
      assert row['technical_valid'] and row['highest_score']==max(v)
     else:
      assert row['pass_index']==i and row['route']==route
      if route=='A':
       assert row['realized_input_sha256']==tokenhash(p['ids']) and row['api']=='logprob_token_ids';tokens.append(row['greedy_token_id'])
      else:
       assert row['realized_input_sha256']==tokenhash(p['ids']+[p['option_ids'][0]]) and row['appended_token_id']==p['option_ids'][0] and row['matrix_shape']==[1,len(v)] and row['prompt_logprob_start']==len(p['ids'])-1 and row['api']=='prompt_logprob_token_ids'
    if kind=='primary':passes[route].append((vals,[a==b for a,b in zip(vals,targets)],tokens))
    elif kind=='reference':reference_answers.append(vals)
   if kind=='primary':starts[spec['arm']].append((spec,passes))
   accepted.append({'spec':spec,'rows':len(rows),'pid':runtime['pid'],'seal_sha256':sha(d/'accepted.json')})
 # Independent combinatorial counts: each item's n choose 2 minus within-choice counts.
 res=read(R/'analysis/results.json');counts={}
 def diff(x,y):return sum(a!=b for a,b in zip(x,y,strict=True))
 for arm,ss in starts.items():
  n=len(ss);out=counts[arm]={'accepted':n};assert n==res['arms'][arm]['accepted_starts']
  for route in 'AB':
   q=out[route]={};first=[p[route][0] for _,p in ss];repeat=[p[route][1] for _,p in ss]
   for j,name in [(0,'choice'),(1,'correctness')]+([(2,'token')] if route=='A' else []):
    total=0
    for i in range(1024):
     c=Counter(v[j][i] for v in first);total+=n*(n-1)//2-sum(v*(v-1)//2 for v in c.values())
    inner=sum(diff(a[j],b[j]) for a,b in zip(first,repeat))
    for k,x,den in [('restart_'+name,total,n*(n-1)//2*1024),('within_'+name,inner,n*1024)]:
     q[k]={'numerator':x,'denominator':den};r=res['arms'][arm][route][k];assert (x,den)==(r['numerator'],r['denominator'])
   acc=sum(sum(x[1]) for x in first);assert acc==res['arms'][arm][route]['accuracy']['numerator']
  for j,k in [(0,'choice'),(1,'correctness')]:
   d=sum(diff(p['A'][0][j],p['B'][0][j]) for _,p in ss);assert d==res['arms'][arm]['cross_route'][k]['numerator']
  # Plan assignment is the preassigned randomized schedule; no duplicate starts.
  assert len({s['id'] for s,_ in ss})==len(ss)
 # Independently recompute reference agreement counts using historical raw scores.
 if reference_answers:
  ids=[p['id'] for p in sub];hist=[]
  with ZipFile(A5) as z:
   oldplan=json.loads(z.read('inputs/step5-plan.json'))
   for s in oldplan['order']:
    if s['precision']!='BF16':continue
    raw=z.read('starts/'+s['id']+'/records.jsonl');first=s['routes'].index('A')
    rows=[json.loads(l) for l in raw.splitlines()][first*1024:(first+1)*1024]
    m={r['id']:sorted(range(len(r['option_logprobs'])),key=lambda k:(-r['option_logprobs'][k],k))[0] for r in rows}
    hist.append([m[i] for i in ids])
  for g in ['all','high','low']:
   ix=[i for i,p in enumerate(sub) if g=='all' or p['stratum']==g]
   modal=[]
   for i in ix:
    c=Counter(h[i] for h in hist);modal.append(min(c,key=lambda k:(-c[k],k)))
   x=res['reference']['BF16']['strata'][g]
   a=sum(r[i]==h[i] for r in reference_answers for h in hist for i in ix)
   b=sum(r[i]==m for r in reference_answers for i,m in zip(ix,modal))
   c=sum(r[i]!=s[i] for r,s in combinations(reference_answers,2) for i in ix)
   assert a==x['choice_agreement']['numerator'] and b==x['modal_choice_agreement']['numerator'] and c==x['reference_repeat_choice_disagreement']['numerator']
 attempts.sort(key=lambda x:x['started'])
 cooldowns=[]
 for a,b in zip(attempts,attempts[1:]):
  if a['ended']:
   seconds=(datetime.datetime.fromisoformat(b['started'])-datetime.datetime.fromisoformat(a['ended'])).total_seconds();assert seconds>=60
   cooldowns.append(seconds)
 # Verify realized primary launch order matches the frozen sequence after removing stopped arms/retries.
 ordmap={s['id']:i for i,s in enumerate(plan['order']+plan['reference_order'])}
 seq=[ordmap[x['spec']['id']] for x in attempts if x['spec']['kind']!='smoke'];assert seq==sorted(seq)
 out={'status':'PASS','step0':'NOT PASS','historical_archives_unchanged':True,'frozen_hashes_verified':len(f['hashes']),'accepted':accepted,'attempts':attempts,'independent_counts':counts,'accepted_primary_rows':sum(x['rows'] for x in accepted if x['spec']['kind']=='primary'),'accepted_reference_rows':sum(x['rows'] for x in accepted if x['spec']['kind']=='reference'),'accepted_smoke_rows':sum(x['rows'] for x in accepted if x['spec']['kind']=='smoke'),'minimum_cooldown_seconds':min(cooldowns) if cooldowns else None,'acquisition_process_seconds':sum(a['seconds'] or 0 for a in attempts),'acquisition_wall_seconds':(datetime.datetime.fromisoformat(max(a['ended'] for a in attempts if a['ended']))-datetime.datetime.fromisoformat(min(a['started'] for a in attempts))).total_seconds() if attempts else 0,'verification_seconds':time.monotonic()-t}
 put(R/'verification/final-verification.json',out)
 print(json.dumps({k:v for k,v in out.items() if k not in ['accepted','attempts','independent_counts']},indent=2))
if __name__=='__main__':main()
