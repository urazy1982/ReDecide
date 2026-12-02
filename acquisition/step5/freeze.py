from common import *
import sys
api=sys.argv[1] if len(sys.argv)>1 else 'matrix'
p=read(R/'inputs/step5-plan.json')
rows=read(R/'inputs/smoke-inputs.json');s={}
for arm in ['BF16','NVFP4']:
    d=R/'smoke'/f'{arm}-{api}';seal=verify_seal(d,rows,'ABBA',api);a=d/seal['attempt']
    c=read(a/'complete.json');end=read(a/'end.json')
    # Per-pass 32-item rate extrapolation is a rough estimate, not a limit.
    extrap=sum(x['seconds'] for x in c['passes'])*32
    s[arm]={'smoke_seal_sha256':sha(d/'accepted.json'),'passes':c['passes'],'startup_seconds':c['startup_seconds'],'estimated_primary_seconds_per_start':c['startup_seconds']+extrap+(end['seconds']-c['startup_seconds']-sum(x['seconds'] for x in c['passes'])),'optional_standard_status':read(a/'optional-standard.json')['status']}
files=[*sorted((R/'code').glob('*.py')),*sorted((R/'inputs').rglob('*.json')),R/'preflight/environment.json',R/'preflight/api.md',R/'smoke-code.sha256',R/'cpu-tests.log',R/'preflight/smoke-check.json',R/'RESUME.md',*sorted((R/'preflight/smoke-source').glob('*.py'))]
data={'b_api':api,'plan_sha256':sha(R/'inputs/step5-plan.json'),'hashes':{str(f.relative_to(R)):sha(f) for f in files},'smoke':s,'estimated_gpu_hours':sum(20*x['estimated_primary_seconds_per_start'] for x in s.values())/3600,'estimated_wall_hours_with_cooldown':(sum(20*x['estimated_primary_seconds_per_start'] for x in s.values())+40*60)/3600,'estimate_notes':'32-item pass times extrapolated 32x; cache behavior, warmup and optional check overhead can differ. No alternate provider needed. No early stopping.'}
put(R/'freeze.json',data)
print(json.dumps(data,indent=2))
