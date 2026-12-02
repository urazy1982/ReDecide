from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import hashlib, json, re, sys
archive=Path(sys.argv[1]) if len(sys.argv)>1 else next(Path('upload').glob('SM120-Step3*.zip'))
with archive.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()=='82277f6c4b32f687b35c78c51e2ebf04d1add8fe93b0d66ef87ad178954c4a61'
z=ZipFile(archive)
j=lambda p:json.loads(z.read(p))
m=dict((n,h) for h,n in (x.split('  ',1) for x in z.read('SHA256SUMS').decode().splitlines()))
assert set(m)==set(z.namelist())-{'SHA256SUMS'}
for n,h in m.items():
 with z.open(n) as f: assert hashlib.file_digest(f,'sha256').hexdigest()==h,n
sealed=[n for n in m if n.endswith('/complete.json')]
assert len(sealed)==19
for n in sealed:
 for f,h in j(n)['files'].items():assert m[n.rsplit('/',1)[0]+'/'+f]==h
freeze=j('freeze.json');assert all(m[n]==h for n,h in freeze['files'].items())
design=j('inputs/design.json');original=j('inputs/observed.json');panel=j('inputs/group-panel.json')['prefill'];keys=set(design['group_executed_keys'])
semantic=lambda c:{k:v for k,v in c.items() if k.startswith('(')}
bg=semantic(j('inputs/pilot-34-NVFP4-cache.json'))
def trace(rows):return [(x['step'],x['total'],[(r['item'],r['position'],r['count'],r['prompt_length']) for r in x['requests']]) for x in rows]
ref_trace=trace(original['pilot-34-NVFP4']['scheduler'])
allrows={}
for n in sorted(sealed):
 s=n.split('/')[1];root='starts/'+s+'/'
 c=semantic(j(root+'initial-cache.json'))
 assert c==semantic(j(root+'post-cache.json')) and len(c)==36
 assert trace(j(root+'scheduler.json'))==ref_trace
 d=j(root+'dispatch.json');assert set(r['key'] for r in d)==keys
 assert all(r['hit'] and not r['tuning'] and str(c[r['key']][1])==str(r['selected'])==str(r['executed']) for r in d)
 assert sum(r['count'] for r in d)==576
 rows=j(root+'result.json')['outputs']['prefill']
 assert [(r['id'],r['input_ids']) for r in rows]==[(p['id'],p['ids']) for p in panel]
 for row,p in zip(rows,panel):
  a=chr(65+max(range(len(row['option_logits'])),key=row['option_logits'].__getitem__))
  assert row['answer']==a and row['correct']==(a==p['gold'])
 if s.startswith('R0'):
  orig=s.split('-')[-1]
  assert c==semantic(j(f'inputs/pilot-{orig}-NVFP4-cache.json'))
  for r,q in zip(rows,original[f'pilot-{orig}-NVFP4']['rows']):assert all(r[k]==q[k] for k in ['id','option_logits','token_ids','answer'])
 elif s.startswith('R1'):
  arm=s.split('-')[2];assert c==semantic(j(f'inputs/cache-34-{arm}.json'))
  assert all(c[k]==bg[k] for k in bg if k not in design['keys'].values())
 allrows[s]=rows
for arm in 'ABCD':
 rows=[allrows[f'R1-34-{arm}-{i}'] for i in (1,2,3)]
 sig=lambda rr:[(r['answer'],r['option_logits'],r['full_logits_sha256']) for r in rr]
 assert all(sig(r)==sig(rows[0]) for r in rows)
 x=rows[0][-1];print(arm,x['answer'],x['option_logits'][4]-x['option_logits'][6],x['token_ids'])
 print('controls match',sig(rows[0])[:3]==sig(allrows['R1-34-A-1'])[:3])
a,b=[j(f'starts/R2-34-{x}/aligned-numerics.json') for x in 'AB']
assert len(a)==len(b)==576
assert all((x['call_ordinal'],x['step'],x['key'],x['ordinal'])==(y['call_ordinal'],y['step'],y['key'],y['ordinal']) for x,y in zip(a,b))
first=next((x,y) for x,y in zip(a,b) if x['output_sha256']!=y['output_sha256'])
x,y=first;print('first',x['call_ordinal'],x['step'],x['ordinal'],x['inputs']==y['inputs'],x['output_sha256'],y['output_sha256'])
c=j('starts/R2-confirm-34-A/aligned-numerics.json');r=next(v for v in c if v['call_ordinal']==x['call_ordinal']);print('confirmation',r.keys(),r.get('operand_replay'))
print('first input mismatch',next((x['call_ordinal'] for x,y in zip(a,b) if x['inputs']!=y['inputs']),None))
print('logit hashes on numeric runs',[(s,allrows[s][-1]['full_logits_sha256']) for s in allrows if s.startswith('R2')])
print('sealed & frozen',len(sealed),len(freeze['files']))
