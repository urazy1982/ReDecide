from pathlib import Path
import json, hashlib,random,datetime
R=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
# Only timing and technical completeness are read; no choices, correctness or score comparisons.
smoke={a:json.loads((R/'acquisition'/('smoke-'+a)/'accepted.json').read_text())['timing'] for a in ['BF16','NVFP4']}
order=['BF16','NVFP4']*20;random.Random(3011202604).shuffle(order)
budget={a:smoke[a]['startup_seconds']+32*smoke[a]['inference_seconds']+60 for a in smoke}
plan={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'seed':3011202604,'order':order,'cooldown_seconds':60,'starts_per_arm':20,'batch_size':32,'context':1024,'endpoint':'exact-choice-token logprobs from ordinary LLM.generate, one greedy vocabulary token, non-masked option argmax','smoke_timings':smoke,'estimated_seconds_per_start':budget,'estimated_qwen_total_seconds':sum(budget.values())*20,'additional_families':'Evaluate access and available GPU budget only after Qwen completion; no large additional downloads during primary.'}
files=['code/worker.py','code/controller.py','code/prepare.py','code/freeze_plan.py','preflight/panel-manifest.json','preflight/model-verification.json','primary-inputs.json','primary-gold.json','smoke-inputs.json','smoke-gold.json'];plan['frozen_hashes']={n:sha(R/n) for n in files}
with (R/'primary-plan.json').open('x') as f:json.dump(plan,f,indent=2);f.write('\n')
print('Frozen plan',sha(R/'primary-plan.json'),'estimated Qwen hours',plan['estimated_qwen_total_seconds']/3600)
