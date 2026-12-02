from pathlib import Path
from zipfile import ZipFile
import json,hashlib,importlib.metadata as md,platform
R=Path(__file__).resolve().parents[1];root=R.parents[1];z=ZipFile(root/'handoff/SM120-Step2-20261127T165133Z-COMPLETE.zip');j=lambda n:json.loads(z.read(n)); sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
pre=j('preflight.json');dn=j('input/downloads.json')['Qwen/Qwen3-8B']; nv=pre['nvfp4'];models={'BF16':(Path(dn['root']),dn['revision'],{n:x['sha256'] for n,x in dn['files'].items()}),'NVFP4':(root/'.step0-cache/model'/nv['revision'],nv['revision'],nv['files'])}
result={'versions':{n:md.version(n) for n in ['torch','vllm','transformers','flashinfer-python','triton','tokenizers','compressed-tensors']},'python':platform.python_version(),'platform':platform.platform(),'models':{},'historical_versions':pre['versions'],'historical_gpu':pre['gpu'],'step0_decision_sha256':pre['step0_decision_sha256'],'step1_decision_sha256':pre['step1_decision_sha256'],'source_lineage':pre['source_lineage']}
for arm,(path,rev,files) in models.items():
 actual={}
 for n,h in files.items():
  a=sha(path/n);assert a==h,(arm,n,a,h);actual[n]=a
 result['models'][arm]={'revision':rev,'files':actual};print(arm,rev,len(actual),'files verified',flush=True)
(R/'preflight/model-verification.json').write_text(json.dumps(result,indent=2))
