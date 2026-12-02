from pathlib import Path
from collections import Counter, defaultdict
from transformers import AutoTokenizer
import hashlib,json,math
R=Path(__file__).resolve().parents[1]; root=R.parents[1]
models={'BF16':root/'runs/step2-20261127/local-model/b968826d9c46dd6066d109eabc6255188de91218','NVFP4':root/'.step0-cache/model/ccd10a893cbca613259517c3efe08e151ddf2b8e'}
sha=lambda b:hashlib.sha256(b).hexdigest()
def write(n,x): (R/n).write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
toks={k:AutoTokenizer.from_pretrained(v,local_files_only=True) for k,v in models.items()}
rows=json.loads((R/'preflight/source-items.json').read_text()); excluded=set(json.loads((R/'preflight/excluded-ids.json').read_text())); pool=defaultdict(list); rejects=Counter()
for r in rows:
 i=str(r['question_id']); opts=r['options']; cat=r['category']; gold=r['answer']
 if i in excluded: rejects['prior_id']+=1;continue
 if not cat or not r['question'] or not 2<=len(opts)<=10 or any(not isinstance(o,str) or not o.strip() for o in opts) or not isinstance(gold,str) or gold!=chr(65+r['answer_index']) or r['answer_index']>=len(opts):rejects['malformed']+=1;continue
 letters=[chr(65+j) for j in range(len(opts))]
 msg=[{'role':'user','content':'Choose the correct answer. Respond with only the letter of one valid option.\n\n'+r['question']+'\n'+'\n'.join(f'{a}. {o}' for a,o in zip(letters,opts))}]
 inputs={}; valid=True
 for arm,t in toks.items():
  prompt=t.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)+'Answer:'
  ids=t.encode(prompt,add_special_tokens=False); choices=[]
  if len(ids)>=1024:valid=False;rejects['context']+=1;break
  for a in letters:
   ext=t.encode(prompt+' '+a,add_special_tokens=False)
   if ext[:-1]!=ids or len(ext)!=len(ids)+1 or t.decode([ext[-1]])!=' '+a:valid=False;break
   choices.append(ext[-1])
  if not valid:rejects['choice_boundary']+=1;break
  inputs[arm]={'prompt':prompt,'ids':ids,'option_ids':choices,'input_sha256':sha(json.dumps(ids,separators=(',',':')).encode())}
 if not valid:continue
 if inputs['BF16']!=inputs['NVFP4']:rejects['native_template_mismatch']+=1;continue
 pool[cat].append({'id':i,'category':cat,'src':r['src'],'gold':gold,'options_count':len(opts),'question_sha256':sha(r['question'].encode()),'input':inputs['BF16']})
def select(n, label):
 total=sum(map(len,pool.values())); q={c:n*len(v)/total for c,v in pool.items()};k={c:math.floor(v) for c,v in q.items()}
 for c in sorted(q,key=lambda c:(-(q[c]-k[c]),c))[:n-sum(k.values())]:k[c]+=1
 rank=lambda x:sha(f'SM120-Step4-20261130|{label}|{x["id"]}'.encode())
 out=[]
 for c,v in pool.items():
  v.sort(key=rank);out.extend(v[:k[c]]);del v[:k[c]]
 return sorted(out,key=rank)
smoke=select(32,'smoke');panel=select(1024,'primary');assert len({x['id'] for x in smoke+panel})==1056 and not excluded.intersection(x['id'] for x in smoke+panel)
for label,rs in [('smoke',smoke),('primary',panel)]:
 write(f'{label}-gold.json',[{k:v for k,v in x.items() if k!='input'} for x in rs]);write(f'{label}-inputs.json',[{'id':x['id'],**x['input']} for x in rs]);print(label,len(rs),dict(Counter(x['category'] for x in rs)),max(len(x['input']['ids']) for x in rs))
write('preflight/panel-manifest.json',{'revision':'b189ec765aa7ed75c8acfea42df31fdae71f97be','seed':'SM120-Step4-20261130','algorithm':'smoke first, proportional largest remainder by category, lexical category ties, SHA256(seed|label|question_id) rank within categories then globally','rejections':dict(rejects),'remaining_category':{c:len(v) for c,v in pool.items()},'models':{k:{'path':str(v),'revision':v.name,'tokenizer_files':{f.name:sha(f.read_bytes()) for f in v.iterdir() if f.is_file() and ('token' in f.name or f.name in ['vocab.json','merges.txt','chat_template.jinja'])}} for k,v in models.items()},'input_policy':'native templates enable_thinking=False + Answer: suffix; exact contextual space-letter continuation; matched IDs required; 1024 context','file_hashes':{n:sha((R/n).read_bytes()) for n in ['primary-inputs.json','primary-gold.json','smoke-inputs.json','smoke-gold.json','preflight/excluded-ids.json']}})
