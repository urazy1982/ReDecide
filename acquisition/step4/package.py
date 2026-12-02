"""Seal only actual evidence and verified manifests; exclude runtime caches/private model files."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import datetime,hashlib,json,shutil,sys
R=Path(__file__).resolve().parents[1];root=R.parents[1]
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
label=sys.argv[1] if len(sys.argv)>1 else 'CHECKPOINT';assert label in ['CHECKPOINT','COMPLETE','BLOCKED']
if label=='COMPLETE':assert len(list((R/'acquisition').glob('primary-*/accepted.json')))==40
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
name=f'SM120-Step4-Observational-{stamp}-{label}.zip';target=root/'handoff'/name
files={}
for p in R.rglob('*'):
 if not p.is_file():continue
 rel=p.relative_to(R);parts=rel.parts
 if len(parts)>=4 and parts[0]=='acquisition' and parts[2].startswith('attempt-') and not (R.joinpath(*parts[:3])/'end.json').exists():continue
 if 'cache' in parts or '__pycache__' in parts or p.name in ['controller.lock','source-items.json','SHA256SUMS'] or p.suffix in ['.safetensors','.so','.whl','.pyc']:continue
 files[str(rel)]=p
manifest=''.join(f'{sha(p)}  {n}\n' for n,p in sorted(files.items()))
with ZipFile(target,'x',compression=ZIP_DEFLATED,compresslevel=6) as z:
 for n,p in sorted(files.items()):z.write(p,n)
 z.writestr('SHA256SUMS',manifest)
with ZipFile(target) as z:
 assert z.testzip() is None
 for line in manifest.splitlines():
  h,n=line.split('  ',1);assert hashlib.sha256(z.read(n)).hexdigest()==h,n
h=sha(target);receipt=target.with_suffix('.zip.sha256');receipt.write_text(f'{h}  {name}\n')
win=Path('/mnt/c/Users/uraz/Downloads')/name
shutil.copyfile(target,win);shutil.copyfile(receipt,win.with_suffix('.zip.sha256'));assert sha(win)==h
print(h,target,win,sep='\n')
