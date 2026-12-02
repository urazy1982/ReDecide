"""Outcome-selected diagnostic subset; no gold read, deterministic ties."""
from common import *
from zipfile import ZipFile
from collections import Counter
from itertools import combinations
def main():
 assert sha(A5)==H5
 panel=read(R/'inputs/primary-inputs.json');by={p['id']:[] for p in panel}
 with ZipFile(A5) as z:
  plan=json.loads(z.read('inputs/step5-plan.json'))
  for s in plan['order']:
   if s['precision']!='NVFP4':continue
   base='starts/'+s['id']+'/';seal=json.loads(z.read(base+'accepted.json'));raw=z.read(base+'records.jsonl')
   assert hbytes(raw)==seal['records_sha256']
   first=s['routes'].index('A')
   rows=[json.loads(l) for l in raw.splitlines()][first*len(panel):(first+1)*len(panel)]
   for r,p in zip(rows,panel,strict=True):
    assert (r['id'],r['input_sha256'],r['option_ids'],r['route'],r['pass_index'])==(p['id'],p['input_sha256'],p['option_ids'],'A',first)
    v=r['option_logprobs'];assert all(math.isfinite(x) for x in v);by[p['id']].append(max(range(len(v)),key=v.__getitem__))
 stats=[]
 for p in panel:
  a=by[p['id']];assert len(a)==20
  dif=sum(i!=j for i,j in combinations(a,2));stats.append({'id':p['id'],'pair_disagreements':dif,'pairs':190,'rate':dif/190,'choice_counts':{str(k):v for k,v in Counter(a).items()}})
 # Highest counts, ascending string ID tie-break; lowest among remaining, ascending ID tie-break.
 high=sorted(stats,key=lambda x:(-x['pair_disagreements'],x['id']))[:32];highids={x['id'] for x in high}
 low=sorted((x for x in stats if x['id'] not in highids),key=lambda x:(x['pair_disagreements'],x['id']))[:32]
 assert len(high)==len(low)==32 and not highids&{x['id'] for x in low}
 pby={p['id']:p for p in panel};items=[{**pby[s['id']],'stratum':group,'selection':s} for group,ls in [('high',high),('low',low)] for s in ls]
 obj={'source_archive_sha256':H5,'method':'First Route A per NVFP4 Step5 start; unordered pair choice-disagreement count; high descending count then ascending lexicographic ID, low ascending count then ascending ID after excluding high; no gold used. Outcome-selected, not representative.','items':items,'all_item_statistics':stats}
 p=R/'reference-subset.json'
 if p.exists():assert read(p)==obj
 else:put(p,obj)
 print('Frozen 64 diagnostic IDs, 32 high + 32 low (disjoint)',flush=True)
if __name__=='__main__':main()
