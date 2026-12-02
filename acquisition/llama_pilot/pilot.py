"""Bounded Llama pilot. Run prepare on CPU, then run on Ubuntu-CBO."""
import argparse
import collections
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile

ARCHIVE = '41bc566a278c79cd7f34a4a03faebdc5e88351f0102bfca26f385c74e4039b47'
SEED = 2026120107
ARMS = ('BF16', 'NVFP4')
REPOS = dict(BF16='meta-llama/Llama-3.1-8B-Instruct', NVFP4='nvidia/Llama-3.1-8B-Instruct-NVFP4')
PREFIX = '<|im_start|>user\n'
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:'

def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

def tokenhash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()

def save(path, value):
    with path.open('x') as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write('\n')

def load(path):
    return json.loads(path.read_text())

def check(condition, message):
    if not condition:
        raise ValueError(message)

def prepare(archive):
    check(digest(archive) == ARCHIVE, 'Unexpected Step 5 ZIP digest')
    rng = random.Random(SEED)
    blocks = sorted(rng.sample(range(32), 4))
    sequence = {arm: rng.sample(['ABBA','BAAB'],2) + rng.sample(['ABBA','BAAB'],2) for arm in ARMS}
    schedule = [(arm,sequence[arm][i]) for i in range(4) for arm in rng.sample(ARMS,2)]
    panels = {}
    with ZipFile(archive) as z:
        for panel, count in [('smoke',32),('primary',1024)]:
            rows = json.loads(z.read('inputs/'+panel+'-inputs.json'))
            check(len(rows)==count,'Panel size')
            selected = rows if panel=='smoke' else [r for i,r in enumerate(rows) if i//32 in blocks]
            panels[panel] = []
            for r in selected:
                text = r['prompt']
                check(text.startswith(PREFIX) and text.endswith(SUFFIX),'Unknown historical template')
                check(text.count('<|im_start|>')==2 and text.count('<|im_end|>')==1,'Ambiguous template')
                panels[panel].append(dict(id=r['id'], user=text[len(PREFIX):-len(SUFFIX)], options=len(r['option_ids'])))
    primary = [r['id'] for r in panels['primary']]
    smoke = [r['id'] for r in panels['smoke']]
    check(len(set(primary+smoke))==160,'Duplicate or overlapping IDs')
    return panels,dict(seed=SEED, historical_archive=ARCHIVE, zero_based_batches=blocks,
                       primary_ids=primary, smoke_ids=smoke, primary_schedule=schedule, models=REPOS)

def identity(path, arm):
    path = path.absolute()
    check(path.is_dir() and re.fullmatch('[0-9a-f]{40}',path.name),'Expected pinned Hugging Face snapshot directory')
    repo = 'models--'+REPOS[arm].replace('/','--')
    check(path.parent.name=='snapshots' and path.parent.parent.name==repo,'Wrong model namespace or snapshot layout')
    files = {p.relative_to(path).as_posix(): digest(p) for p in sorted(path.rglob('*')) if p.is_file()}
    index=load(path/'model.safetensors.index.json') if (path/'model.safetensors.index.json').exists() else None
    expected=set(index['weight_map'].values()) if index else {'model.safetensors'}
    check(expected.issubset(files),'Missing checkpoint shard')
    cfg=load(path/'config.json')
    check(cfg.get('model_type')=='llama','Wrong family')
    quant=json.dumps([cfg.get('quantization_config'),load(path/'hf_quant_config.json') if (path/'hf_quant_config.json').exists() else None]).lower()
    check(('nvfp4' in quant) if arm=='NVFP4' else not cfg.get('quantization_config'),'Checkpoint format mismatch')
    return dict(path=str(path),revision=path.name,files=files)

def first_difference(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right)) if len(left) != len(right) else None


def matched_panels(tokenizers, panels, report, audit_path):
    """Render once with the base checkpoint and independently verify both encodings."""
    result = {}
    current = {}
    try:
        for panel, items in panels.items():
            result[panel] = []
            for item in items:
                current = {'panel': panel, 'id': item['id']}
                messages = [{'role': 'user', 'content': item['user']}]
                native = {
                    arm: tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 date_string='01 Dec 2026') + 'Answer:'
                    for arm, tok in tokenizers.items()
                }
                prompt = native['BF16']
                offset = first_difference(prompt, native['NVFP4'])
                if offset is not None:
                    report['native_text_differences'] += 1
                    if 'first_native_difference' not in report:
                        report['first_native_difference'] = dict(current, character_offset=offset,
                            snippets={arm: text[max(0, offset-24):offset+40] for arm, text in native.items()})
                encodings = {arm: tok.encode(prompt, add_special_tokens=False)
                             for arm, tok in tokenizers.items()}
                ids = encodings['BF16']
                position = first_difference(ids, encodings['NVFP4'])
                if position is not None:
                    raise ValueError(f"Shared prompt token {position} differs: " +
                        repr({arm: tokens[position:position+1] for arm, tokens in encodings.items()}))
                check(len(ids)+2 <= 1024, 'Shared prompt exceeds pilot context')
                options = []
                for i in range(item['options']):
                    letter = chr(65+i)
                    appended = {}
                    for arm, tok in tokenizers.items():
                        full = tok.encode(prompt+' '+letter, add_special_tokens=False)
                        check(len(full)==len(ids)+1 and full[:-1]==ids,
                              f'{arm} contextual continuation failed for option {letter}')
                        appended[arm] = full[-1]
                    check(appended['BF16']==appended['NVFP4'],
                          f'Contextual option {letter} differs: {appended}')
                    options.append(appended['BF16'])
                check(len(set(options))==len(options),'Duplicate option IDs')
                result[panel].append(dict(id=item['id'],ids=ids,option_ids=options,
                                          input_sha256=tokenhash(ids),prompt=prompt))
                report['verified_items'] += 1
    except Exception as exc:
        report.update(status='FAIL', failed_item=current, reason=str(exc))
        save(audit_path, report)
        raise ValueError(f'{current}: {exc}. Evidence: {audit_path}') from exc
    report['status'] = 'PASS'
    save(audit_path, report)
    return result


def render_matched(models, panels, audit_path):
    from transformers import AutoTokenizer
    tokenizers = {arm: AutoTokenizer.from_pretrained(model['path'], local_files_only=True)
                  for arm, model in models.items()}
    report = dict(policy='v1.2 shared base-checkpoint template; date_string=01 Dec 2026',
                  revisions={arm: m['revision'] for arm,m in models.items()},
                  verified_items=0, native_text_differences=0)
    return matched_panels(tokenizers, panels, report, audit_path)


def idle():
    line=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    name,free,util=[x.strip() for x in line.split(',')]
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    check('5090' in name and int(free)>=29000 and int(util)<=10 and not apps,'GPU idle guard: '+line+' '+apps)

def summary(root, plan, archive):
    with ZipFile(archive) as z:
        gold={x['id']:ord(x['gold'])-65 for x in json.loads(z.read('inputs/primary-gold.json'))}
    result={}
    for arm in ARMS:
        for route in 'AB':
            values=[]; correct=[]
            for i,(a,seq) in enumerate(plan['primary_schedule']):
                if a!=arm:continue
                p=root/'primary'/f'{i:02d}-{arm}'
                check(digest(p/'records.jsonl')==load(p/'seal.json')['records_sha256'],'Record seal')
                rows=[json.loads(l) for l in (p/'records.jsonl').read_text().splitlines()]
                first=[r for r in rows if r['pass_index']==seq.index(route)]
                check([r['id'] for r in first]==plan['primary_ids'],'Item grid')
                choices=[max(range(len(r['option_ids'])),key=r['option_logprobs'].__getitem__) for r in first]
                values.append(choices)
                correct.append([c==gold[r['id']] for c,r in zip(choices,first,strict=True)])
            def mismatches(v):
                return sum(x!=y for a,b in itertools.combinations(v,2) for x,y in zip(a,b,strict=True))
            result[arm+'_'+route]=dict(starts=len(values),pair_items=768,choice_diff=mismatches(values),
                                      correctness_diff=mismatches(correct),correct_by_start=[sum(v) for v in correct])
    return result

def verify_versions(archive, packages, torch_build, cuda_build):
    with ZipFile(archive) as evidence:
        expected = json.loads(evidence.read('preflight/environment.json'))['versions']
    for name, observed in packages.items():
        check(observed == expected[name],
              f'{name} distribution: expected {expected[name]!r}, observed {observed!r}')
    check((torch_build, cuda_build) == ('2.13.0+cu130', '13.0'),
          f'PyTorch runtime: expected 2.13.0+cu130 / CUDA 13.0, observed {torch_build!r} / {cuda_build!r}')

def run(args, panels, plan):
    check(not sys.flags.optimize and not os.environ.get('PYTHONOPTIMIZE'),'Step 5 worker requires assertions')
    root=args.out.absolute()
    root.mkdir(parents=True,exist_ok=False)
    for sub in ('code','inputs','preflight','smoke','primary'): (root/sub).mkdir()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='0')
    versions={k:importlib.metadata.version(k) for k in ['torch','transformers','vllm','flashinfer-python']}
    import torch
    torch_build = str(torch.__version__)
    cuda_build = torch.version.cuda
    save(root/'preflight/version-probe.json', dict(packages=versions, torch_build=torch_build, cuda_build=cuda_build))
    verify_versions(args.archive, versions, torch_build, cuda_build)
    models={arm:identity(path,arm) for arm,path in zip(ARMS,(args.bf16,args.nvfp4),strict=True)}
    panels_b=render_matched(models,panels,root/'preflight/prompt-parity.json')
    save(root/'preflight/environment.json',dict(models=models,versions=versions))
    for panel,rows in panels_b.items():save(root/'inputs'/(panel+'-inputs.json'),rows)
    with ZipFile(args.archive) as z:
        for name in ['common.py','worker.py']:(root/'code'/name).write_bytes(z.read('code/'+name))
    save(root/'plan.json',plan)
    shutil.copyfile(__file__,root/'code/pilot.py')
    frozen={str(p.relative_to(root)):digest(p) for p in sorted(root.rglob('*')) if p.is_file()}
    save(root/'freeze.json',frozen)
    sys.path.insert(0,str(root/'code'))
    from common import validate_records
    jobs=[('smoke',a,'ABBA') for a in ARMS]+[('primary',a,s) for a,s in plan['primary_schedule']]
    for j,(panel,arm,seq) in enumerate(jobs):
        if j:time.sleep(60)
        idle()
        check(all(digest(root/p)==d for p,d in frozen.items()),'Frozen file changed')
        ix=j if panel=='smoke' else j-2
        target=root/panel/f'{ix:02d}-{arm}';target.mkdir()
        cache=target/'cache';cache.mkdir()
        env=dict(os.environ)
        for key in ['XDG_CACHE_HOME','VLLM_CACHE_ROOT','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','FLASHINFER_WORKSPACE_BASE']:
            child=cache/key;child.mkdir();env[key]=str(child)
        with (target/'worker.log').open('x') as log:
            rc=subprocess.run([sys.executable,'-B',str(root/'code/worker.py'),arm,panel,seq,'matrix',str(target)],env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        save(target/'exit.json',dict(returncode=rc))
        check(rc==0,'Worker failure, retained at '+str(target))
        n=validate_records(target/'records.jsonl',panels_b[panel],seq,'matrix')
        log=(target/'worker.log').read_text(errors='replace')
        quant='quantization=modelopt_fp4' if arm=='NVFP4' else 'quantization=None'
        check(quant in log and 'FULL_AND_PIECEWISE' in log and 'enable_prefix_caching=True' in log,'Effective deployment gate')
        if panel=='smoke':check(load(target/'optional-standard.json')['status']=='supported','Optional indexing API smoke failed')
        save(target/'seal.json',dict(rows=n,records_sha256=digest(target/'records.jsonl'),worker_log_sha256=digest(target/'worker.log')))
        print('Accepted',target.name,n,flush=True)
        shutil.rmtree(cache)
    save(root/'results.json',summary(root,plan,args.archive))
    print((root/'results.json').read_text())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--bf16',type=Path)
    parser.add_argument('--nvfp4',type=Path)
    args=parser.parse_args()
    panels,plan=prepare(args.archive)
    if args.action=='prepare':save(args.out,plan)
    else:
        check(args.bf16 and args.nvfp4,'Provide both local snapshot directories')
        check(json.loads(json.dumps(plan))==load(Path(__file__).with_name('panel-plan.json')),'Distributed plan mismatch')
        run(args,panels,plan)
