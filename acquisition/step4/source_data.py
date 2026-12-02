from zipfile import ZipFile
from pathlib import Path
import json, hashlib, io
import pyarrow.parquet as pq
R=Path(__file__).resolve().parents[1]
z=ZipFile('handoff/SM120-Step2-20261127T165133Z-COMPLETE.zip')
assert hashlib.file_digest(open(z.filename,'rb'),'sha256').hexdigest()=='b03640c7d1eaf6696e594d7f62b15c02d943f0c0aa4a3052e4311903212eac1a'
manifest=dict((n,h) for h,n in (l.split('  ',1) for l in z.read('SHA256SUMS').decode().splitlines()))
assert set(manifest)==set(z.namelist())-{'SHA256SUMS'}
for n,h in manifest.items(): assert hashlib.sha256(z.read(n)).hexdigest()==h,n
j=lambda n:json.loads(z.read(n))
for n in [n for n in manifest if n.endswith('/complete.json')]:
 for f,h in j(n)['files'].items(): assert manifest[n.rsplit('/',1)[0]+'/'+f]==h
for n,h in j('freeze.json')['files'].items(): assert manifest[n]==h
name=next(n for n in manifest if 'MMLU-Pro' in n and n.endswith('.parquet'))
rows=pq.read_table(io.BytesIO(z.read(name))).to_pylist()
source={str(r['question_id']):r for r in rows};assert len(source)==len(rows)
excluded=set()
for n in ['initial-smoke-panel.json','initial-pilot-panel.json','pilot-panel.json','smoke-panel.json','diagnostic-panel.json','diagnostic-reserve.json']:
 for p in j(n)['prefill']:
  s=source[p['id']];assert s['answer']==p['gold'] and s['question']==p['question'] and s['options']==p['options'];excluded.add(p['id'])
z3=ZipFile('handoff/SM120-Step3-20261130T185443776010Z-COMPLETE.zip')
for n in ['inputs/group-panel.json','inputs/prefix-panel.json']:
 p=json.loads(z3.read(n));excluded.update(x['id'] for x in p['prefill'])
# Export only needed fields, from public frozen dataset; no private model data.
(R/'preflight/source-items.json').write_text(json.dumps([{k:r[k] for k in ['question_id','question','options','answer','answer_index','category','src']} for r in rows],ensure_ascii=False))
(R/'preflight/excluded-ids.json').write_text(json.dumps(sorted(excluded)))
print('Step2 archive members verified',len(manifest),'source rows',len(rows),'excluded IDs',len(excluded),'source SHA',manifest[name])
gname=next(n for n in manifest if 'gsm8k' in n and n.endswith('.parquet'))
grows=pq.read_table(io.BytesIO(z.read(gname))).to_pylist()
for n in ['initial-smoke-panel.json','initial-pilot-panel.json','pilot-panel.json','smoke-panel.json']:
 for p in j(n)['generation']:
  s=grows[p['row_index']];assert s['answer'].rpartition('####')[2].strip()==p['source_gold'] and s['question']==p['question']
print('GSM8K source rows',len(grows),'SHA',manifest[gname],'historical panel source answers and questions verified')
