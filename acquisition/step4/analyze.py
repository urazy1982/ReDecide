"""Post-acquisition analysis of accepted ordinary processes only."""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations,product
import json,hashlib,math,statistics
R=Path(__file__).resolve().parents[1]; J=lambda p:json.loads(p.read_text()); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
work=R/'acquisition'; result={};arms={}; scored=R/'scored';scored.mkdir(exist_ok=True)
for workload in ('smoke','primary'):
 gold=J(R/f'{workload}-gold.json');inputs=J(R/f'{workload}-inputs.json');ids=[g['id'] for g in gold]; rows={g['id']:g for g in gold};assert ids==[r['id'] for r in inputs];
 for arm in ('BF16','NVFP4'):
  starts={}; timing={}
  for d in sorted(work.glob(f'{workload}-*{arm}')):
   if not (d/'accepted.json').exists():continue
   seal=J(d/'accepted.json');a=d/seal['attempt'];assert all(sha(a/n)==h for n,h in seal['hashes'].items());rs=[json.loads(l) for l in (a/'responses.jsonl').read_text().splitlines()];assert [r['id'] for r in rs]==ids
   for r,g,i in zip(rs,gold,inputs):
    assert r['input_sha256']==i['input_sha256'] and r['option_ids']==i['option_ids'];lp=r['option_logprobs'];assert len(lp)==len(i['option_ids']) and all(math.isfinite(x) for x in lp);ans=chr(65+max(range(len(lp)),key=lp.__getitem__));assert r['answer']==ans and r['valid'];r['gold']=g['gold'];r['correct']=ans==g['gold']
   starts[d.name]={r['id']:r for r in rs};timing[d.name]=J(a/'end.json');(scored/(d.name+'.json')).write_text(json.dumps(rs,indent=2))
  arms[workload,arm]=starts
  def pair(a,b,items):
   c=Counter({'items':0,'answer_diff':0,'joint_valid':0,'validity_diff':0,'both_invalid':0,'correctness_diff':0,'wrong_to_wrong':0,'correct_to_wrong':0,'wrong_to_correct':0,'token_diff':0})
   for i in items:
    x,y=a[i],b[i];c['items']+=1;c['answer_diff']+=x['answer']!=y['answer'];c['joint_valid']+=x['valid'] and y['valid'];c['validity_diff']+=x['valid']!=y['valid'];c['both_invalid']+=not x['valid'] and not y['valid'];c['correctness_diff']+=x['correct']!=y['correct'];c['wrong_to_wrong']+=x['valid'] and y['valid'] and not x['correct'] and not y['correct'] and x['answer']!=y['answer'];c['correct_to_wrong']+=x['correct'] and not y['correct'];c['wrong_to_correct']+=not x['correct'] and y['correct'];c['token_diff']+=x['sampled_token_ids']!=y['sampled_token_ids']
   return dict(c)
  pairs=[{'a':a,'b':b,**pair(starts[a],starts[b],ids)} for a,b in combinations(starts,2)]
  def rate(pp):return sum(p['answer_diff'] for p in pp)/sum(p['items'] for p in pp) if pp else None
  def totals(pp):return {k:sum(p[k] for p in pp) for k in ['items','answer_diff','joint_valid','validity_diff','both_invalid','correctness_diff','wrong_to_wrong','correct_to_wrong','wrong_to_correct','token_diff']}
  keys=list(starts);half=len(keys)//2;early=set(keys[:half]);late=set(keys[half:]);blocks={'early':rate([p for p in pairs if p['a'] in early and p['b'] in early]),'late':rate([p for p in pairs if p['a'] in late and p['b'] in late]),'between':rate([p for p in pairs if p['a'] in early and p['b'] in late])}
  # Treat category as shared question cluster: leave it out for all starts simultaneously.
  cats=sorted({g['category'] for g in gold}); sensitivity={}
  for cat in cats:
   pp=[pair(starts[a],starts[b],[i for i in ids if rows[i]['category']!=cat]) for a,b in combinations(starts,2)];sensitivity[cat]=rate(pp)
  summary={'planned':1 if workload=='smoke' else 20,'completed':len(starts),'per_start':{k:{'correct':sum(r['correct'] for r in v.values()),'valid':sum(r['valid'] for r in v.values()),'denominator':len(v),'accuracy':sum(r['correct'] for r in v.values())/len(v),'timing':timing[k]} for k,v in starts.items()},'pairs':pairs,'counts':totals(pairs),'mean_fixed_panel_disagreement':rate(pairs),'leave_one_start_out':{k:rate([p for p in pairs if k not in [p['a'],p['b']]]) for k in keys},'time_blocks':blocks,'leave_one_shared_category_out':sensitivity}
  result[workload+'-'+arm]=summary
  print(workload,arm,'completed',len(starts),'counts',summary['counts'])
 # Cross-build fixed panel comparisons: no pooling with historical endpoint or architectural extrapolation.
 a,b=arms[workload,'BF16'],arms[workload,'NVFP4'];cross=[pair(x,y,ids) for x,y in product(a.values(),b.values())];result[workload+'-cross_build']={'start_pairs':len(cross),'counts':totals(cross),'mean_descriptive_answer_disagreement':rate(cross)}
(R/'analysis.json').write_text(json.dumps(result,indent=2))
