from common import *
import platform,importlib.metadata as md,sys
from prepare_step5 import prepare
prepare(ARCHIVE,R/'inputs')
manifest=read(R/'inputs/preflight/panel-manifest.json')
prior=read(R/'inputs/preflight/model-verification.json')
models={}
for arm,model in manifest['models'].items():
    old=prior['models'][arm]
    assert model['revision']==old['revision']
    actual={}
    for n,h in old['files'].items():
        actual[n]=sha(Path(model['path'])/n)
        assert actual[n]==h,(arm,n)
    models[arm]={**model,'files':actual}
    print(arm,len(actual),'files verified',flush=True)
versions={n:md.version(n) for n in prior['versions']}
assert versions==prior['versions']
out={'models':models,'versions':versions,'all_packages':sorted([d.metadata['Name'],d.version] for d in md.distributions()),'python':sys.version,'platform':platform.platform(),'gpu':telemetry(),'nvidia_smi':subprocess.check_output(['nvidia-smi'],text=True),'settings':SETTINGS,'step0':'NOT PASS','source_lineage':prior['source_lineage']}
target=R/'preflight/environment.json'
if target.exists():
    old=read(target)
    for k in ['models','versions','all_packages','python','platform','settings']:assert old[k]==out[k],k
    assert old['gpu'].split(', ')[:4]==out['gpu'].split(', ')[:4]
else:put(target,out)
