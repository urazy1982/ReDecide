"""Independent combinatorial reconciliation of endpoint counts; read-only raw evidence."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import math,statistics,json
R=Path(__file__).resolve().parents[1];J=lambda p:json.loads(p.read_text());analysis=J(R/'analysis.json');gold={g['id']:g for g in J(R/'primary-gold.json')};res={}; choose2=lambda n:n*(n-1)//2
for arm in ('BF16','NVFP4'):
 byitem=defaultdict(list);tokens=Counter();checks=Counter();starts=[]
 for d in sorted((R/'acquisition').glob('primary-*'+arm)):
  seal=J(d/'accepted.json');rows=[json.loads(l) for l in (d/seal['attempt']/'responses.jsonl').read_text().splitlines()];assert len(rows)==1024
  starts.append(d.name)
  for r in rows:
   i=r['id'];lp=r['option_logprobs'];idx=max(range(len(lp)),key=lambda j:lp[j]);a=chr(65+idx);correct=a==gold[i]['gold'];assert a==r['answer'];t=tuple(r['sampled_token_ids']);tokens[t]+=1;checks['rows']+=1
   assert r['sampled_logprob']+1e-6>=max(lp),r['id'];checks['greedy_score_order_consistent']+=1
   if t[0] in r['option_ids']:
    checks['sampled_token_in_valid_options']+=1;j=r['option_ids'].index(t[0]);assert abs(lp[j]-r['sampled_logprob'])<=1e-6 and lp[j]+1e-6>=max(lp)
   byitem[i].append((a,t,correct,tuple(lp)))
 assert len(byitem)==1024 and all(len(xs)==20 for xs in byitem.values());counts=Counter(); item_details={};bycategory=Counter()
 for i,xs in byitem.items():
  n=len(xs);ac=Counter(x[0] for x in xs);tc=Counter(x[1] for x in xs);cc=Counter(x[2] for x in xs);sc=Counter(x[3] for x in xs)
  ad=choose2(n)-sum(choose2(v) for v in ac.values());td=choose2(n)-sum(choose2(v) for v in tc.values());cd=cc[True]*cc[False];wrong=ad-cd;sd=choose2(n)-sum(choose2(v) for v in sc.values())
  counts.update({'items':choose2(n),'answer_diff':ad,'token_diff':td,'correctness_diff':cd,'wrong_to_wrong':wrong,'score_vector_diff':sd,'items_with_answer_diff':ad>0,'items_with_token_diff':td>0,'items_with_correctness_diff':cd>0})
  if ad or td:item_details[i]={'category':gold[i]['category'],'gold':gold[i]['gold'],'answers':dict(ac),'answer_pair_diff':ad,'token_pair_diff':td,'correctness_pair_diff':cd};bycategory[gold[i]['category']]+=ad
 for k in ('items','answer_diff','token_diff','correctness_diff','wrong_to_wrong'):assert counts[k]==analysis['primary-'+arm]['counts'][k],(arm,k)
 res[arm]={'combinatorial_pair_counts':dict(counts),'sampled_token_counts':{str(k[0]):v for k,v in tokens.items()},'greedy_consistency':dict(checks),'disagreeing_items':item_details,'answer_diff_by_category':dict(bycategory)}
 print(arm,dict(counts),dict(checks),res[arm]['sampled_token_counts'])
(R/'independent-endpoint-audit.json').write_text(json.dumps(res,indent=2))
