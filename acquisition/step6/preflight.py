from common import *
from zipfile import ZipFile
import importlib.metadata as md, platform,sys,shutil
def archive(p,expected):
 assert sha(p)==expected
 with ZipFile(p) as z:
  m={n:h for h,n in (l.split('  ',1) for l in z.read('SHA256SUMS').decode().splitlines())}
  assert len(z.namelist())==len(set(z.namelist())) and set(m)==set(z.namelist())-{'SHA256SUMS'}
  for n,h in m.items():assert hbytes(z.read(n))==h,(p,n)
 return len(m)
def historical():
 result={}
 for p in sorted((ROOT/'handoff').glob('SM120-Step[0-5]-*.zip')):
  h=sha(p);r=p.with_suffix('.zip.sha256')
  if r.exists():assert r.read_text().split()[0]==h,(p,r)
  w=Path('/mnt/c/Users/uraz/Downloads')/p.name
  if w.exists():assert sha(w)==h,(p,w)
  result[p.name]={'sha256':h,'bytes':p.stat().st_size,'windows_verified':w.exists()}
 assert result[A5.name]['sha256']==H5 and result[A4.name]['sha256']==H4
 return result
def main():
 old=historical();print('Historical archive identities verified:',len(old),flush=True)
 print('Step5 members',archive(A5,H5),'Step4 members',archive(A4,H4),flush=True)
 with ZipFile(A5) as z:
  f=json.loads(z.read('freeze.json')); env=json.loads(z.read('preflight/environment.json'))
  for n in ['inputs/primary-inputs.json','inputs/primary-gold.json','inputs/smoke-inputs.json','inputs/preflight/panel-manifest.json','inputs/preflight/model-verification.json']:
   b=z.read(n);assert hbytes(b)==f['hashes'][n]
   dest=R/n;dest.parent.mkdir(parents=True,exist_ok=True)
   if dest.exists():assert dest.read_bytes()==b
   else:dest.write_bytes(b)
  for n,out in [('freeze.json','step5-freeze.json'),('preflight/environment.json','step5-environment.json')]:
   p=R/'preflight'/out;b=z.read(n)
   if p.exists():assert p.read_bytes()==b
   else:p.write_bytes(b)
 models=env['models']
 for arm,m in models.items():
  for n,h in m['files'].items():assert sha(Path(m['path'])/n)==h,(arm,n)
  print(arm,'verified',len(m['files']),'files',flush=True)
 versions={n:md.version(n) for n in env['versions']}
 packages=sorted([d.metadata['Name'],d.version] for d in md.distributions())
 # Hash the installed distribution manifests and relevant API implementation files, read-only.
 sources={}
 selections={'vllm':['vllm/entrypoints/llm.py','vllm/sampling_params.py','vllm/config/cache.py','vllm/config/attention.py','vllm/engine/arg_utils.py','vllm/outputs.py'],'transformers':['transformers/modeling_utils.py','transformers/models/qwen3/modeling_qwen3.py','transformers/quantizers/auto.py','transformers/utils/quantization_config.py'],'torch':['torch/version.py','torch/nn/functional.py'],'flashinfer-python':['flashinfer/__init__.py']}
 for name,files in selections.items():
  d=md.distribution(name)
  sources[name]={str(f):sha(Path(d.locate_file(f))) for f in files if Path(d.locate_file(f)).is_file()}
  for f in d.files or []:
   if str(f).endswith('.dist-info/RECORD'):sources[name][str(f)]=sha(Path(d.locate_file(f)))
 import torch
 gpu=telemetry(); current={'versions':versions,'all_packages':packages,'python':sys.version,'platform':platform.platform(),'uname':platform.uname()._asdict(),'wsl':Path('/proc/version').read_text(),'torch_version':torch.__version__,'cuda_runtime_build':torch.version.cuda,'gpu':gpu,'nvidia_smi':subprocess.check_output(['nvidia-smi'],text=True),'models':models,'installed_source_hashes':sources,'historical_archives':old,'step0':'NOT PASS','differences_from_step5':{k:[env[k],v] for k,v in [('versions',versions),('all_packages',packages),('python',sys.version),('platform',platform.platform())] if env[k]!=v}}
 current['step5_gpu_identity']=env['gpu']; current['gpu_identity_matches_step5']=gpu['uuid'] in env['gpu'] and gpu['driver_version'] in env['gpu']
 p=R/'preflight/environment.json'
 if p.exists():
  prev=read(p)
  for k in ['versions','all_packages','python','platform','models','installed_source_hashes','historical_archives']:assert prev[k]==current[k],k
  assert prev['gpu']['uuid']==gpu['uuid'] and prev['gpu']['driver_version']==gpu['driver_version']
 else:
  put(p,current);(R/'preflight/pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
 print('Environment differences',current['differences_from_step5'],'GPU identity match',current['gpu_identity_matches_step5'],flush=True)
if __name__=='__main__':main()
