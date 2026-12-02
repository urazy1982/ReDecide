from zipfile import ZipFile
from pathlib import Path
from collections import Counter
from itertools import combinations
from decimal import Decimal
import json,hashlib,re,math,statistics
from transformers import AutoTokenizer
R=Path(__file__).resolve().parents[1]; root=R.parents[1]; z=ZipFile(root/'handoff/SM120-Step2-20261127T165133Z-COMPLETE.zip');j=lambda n:json.loads(z.read(n))
sha=lambda b:hashlib.sha256(b).hexdigest(); local=root/'runs/step2-20261127'; pre=j('preflight.json'); nv=root/'.step0-cache/model'/pre['nvfp4']['revision'];tok=AutoTokenizer.from_pretrained(nv,local_files_only=True)
panel=j('pilot-panel.json');gold={k:{x['id']:x['gold'] for x in v} for k,v in panel.items()}
for p in panel['generation']:assert Decimal(p['source_gold'].replace(',',''))==Decimal(p['gold'])
def parse(text,stop):
 line,sep,rest=text.lstrip(' \t\r\n').partition('\n');m=re.fullmatch(r'FINAL:[ \t]*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)[ \t]*',line.rstrip('\r'),flags=re.ASCII)
 if not m or not (sep or stop):return None
 n=Decimal(m[1].replace(',',''));return '0' if n==0 else format(n.normalize(),'f')
def comparison(a,b,ids):
 c=Counter()
 for i in ids:
  x,y=a[i],b[i];c['items']+=1;c['answer_diff']+=x['answer']!=y['answer'];c['token_diff']+=x['tokens']!=y['tokens'];c['truncated_token_diff']+=x['truncated']!=y['truncated'];c['correctness_diff']+=x['correct']!=y['correct'];c['joint_valid']+=x['valid'] and y['valid'];c['both_invalid']+=not x['valid'] and not y['valid'];c['validity_diff']+=x['valid']!=y['valid'];c['joint_valid_answer_diff']+=x['valid'] and y['valid'] and x['answer']!=y['answer'];c['wrong_to_wrong']+=x['valid'] and y['valid'] and not x['correct'] and not y['correct'] and x['answer']!=y['answer'];c['correct_to_wrong']+=x['correct'] and not y['correct'];c['wrong_to_correct']+=not x['correct'] and y['correct']
 return dict(c)
def aggregate(starts,ids):
 pairs=[]
 for a,b in combinations(starts,2):pairs.append({'a':a,'b':b,**comparison(starts[a],starts[b],ids)})
 def counts(pp):return dict(sum((Counter({k:v for k,v in p.items() if k not in ['a','b']}) for p in pp),Counter()))
 def rate(pp):return sum(p['answer_diff'] for p in pp)/sum(p['items'] for p in pp) if pp else None
 keys=list(starts); h=len(keys)//2;sets=[set(keys[:h]),set(keys[h:])]
 clusters={k:rate([p for p in pairs if p['a'] in s and p['b'] in s]) for k,s in zip(['early','late'],sets)};clusters['between']=rate([p for p in pairs if p['a'] in sets[0] and p['b'] in sets[1]])
 return {'per_start':{s:{'correct':sum(r['correct'] for r in rr.values()),'valid':sum(r['valid'] for r in rr.values()),'items':len(rr)} for s,rr in starts.items()},'totals':counts(pairs),'pairs':pairs,'mean_fixed_panel_answer_disagreement':rate(pairs),'leave_one_start_out':{s:rate([p for p in pairs if s not in [p['a'],p['b']]]) for s in keys},'time_blocks':clusters}
result={}; byarm={a:{k:{} for k in panel} for a in ['BF16','NVFP4']}; hashes={}
for idx,arm in enumerate(j('start-order.json')['order']):
 s=f'pilot-{idx:02d}-{arm}';n=f'starts/{s}/result.json';raw=j(n)['outputs']; seal=j(f'starts/{s}/complete.json'); hashes[n]={'archived':sha(z.read(n)),'local':sha((local/n).read_bytes())};assert hashes[n]['archived']==hashes[n]['local']; recorded=j('scored/'+s+'.json')
 for k,rs in raw.items():
  assert [r['id'] for r in rs]==[r['id'] for r in panel[k]]
  scores={}
  for r,p,q in zip(rs,panel[k],recorded[k]):
   i=r['id'];assert r['input_ids']==p['ids']; tokens=r['token_ids'];trunc=tokens
   if k=='prefill':
    lp=r['option_logits'];assert len(lp)==len(p['option_ids']) and all(math.isfinite(v) for v in lp);ans=chr(65+max(range(len(lp)),key=lambda i:lp[i]))
   else:
    stop=next((i for i,x in enumerate(tokens) if x in r['stops']),len(tokens));trunc=tokens[:stop];assert trunc==r['truncated_ids'];text=tok.decode(trunc,skip_special_tokens=False);assert text==r['text'];ans=parse(text,stop<len(tokens))
   x={'id':i,'answer':ans,'valid':ans is not None,'correct':ans==gold[k][i]};assert x==q,(s,k,i,x,q)
   scores[i]={**x,'tokens':tokens,'truncated':trunc}
  byarm[arm][k][s]=scores
for arm,work in byarm.items():
 for k,starts in work.items():
  metrics=aggregate(starts,gold[k]); metrics['disagreeing_ids']={i:dict(Counter(str(starts[s][i]['answer']) for s in starts)) for i in gold[k] if len({starts[s][i]['answer'] for s in starts})>1};result[arm+'-'+k]=metrics
  print(arm,k,metrics['totals'],'correct',list(Counter(v['correct'] for v in metrics['per_start'].values()).items()))
(R/'audit/step2-recomputed.json').write_text(json.dumps(result,indent=2));(R/'audit/step2-result-hashes.json').write_text(json.dumps(hashes,indent=2))
