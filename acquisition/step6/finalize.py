"""Make a unique mirrored evidence ZIP after independent analysis and verification."""
from common import *
from collections import Counter
from zipfile import ZipFile,ZIP_DEFLATED
import sys,shutil,time,re
def rate(v):
 if not v.get('denominator'):return 'not estimable'
 return f"{v['numerator']}/{v['denominator']} ({100*v['estimate']:.6f}%)"
def ci(v):
 a=v.get('ci95');return f"[{100*a[0]:.4f}%, {100*a[1]:.4f}%]" if a is not None else 'N/A'
def pct(n,d):return f"{n}/{d} ({100*n/d:.6f}%)" if d else 'N/A'
def report():
 f=read(R/'freeze.json');p=read(R/'primary-plan.json');feas=read(R/'preflight/feasibility.json');v=read(R/'verification/final-verification.json');res=read(R/'analysis/results.json');tim=read(R/'analysis/timing.json')
 complete=all(x['accepted_starts']==10 for x in res['arms'].values()) and res['reference']['BF16']['reference_repeats']==3
 status='COMPLETE' if complete else 'INCOMPLETE';lines=['# SM120 Step 6 v1.1 — '+status,'','Supplement to *Same Model, Different Decisions: Deployment-Dependent Reproducibility in Low-Precision LLM Inference*. Step 0 remains **NOT PASS**. Historical Step 0–5 archive identities reverified unchanged. No additional model families, datasets, or software modifications.','', '## Scope and feasibility','', '| Arm | Decision | Requested KV | Verified effective KV | Backend | Accepted primary | Failed primary attempts |','|---|---|---|---|---|---:|---:|']
 for arm,x in feas.items():
  e=x['effective'] or {};n=res['arms'].get(arm,{}).get('accepted_starts',0);fails=sum(a['spec']['kind']=='primary' and a['spec']['arm']==arm and a['failure'] is not None for a in v['attempts'])
  lines.append(f"| {arm} | {x['status']} | {x['requested'].get('kv_cache_dtype','original default')} | {e.get('kv_cache_dtype','unverified')} | {', '.join(e.get('attention_backends',[])) or 'unverified'} | {n}/{'10' if arm in p['feasible_arms'] else '0'} | {fails} |")
 lines+=['',f"Accepted primary vectors: {v['accepted_primary_rows']:,}/{p['primary_vectors_planned']:,} feasible-arm planned (maximum 122,880). Accepted reference vectors: {v['accepted_reference_rows']}/192. Accepted smoke vectors: {v['accepted_smoke_rows']} (excluded).",f"Attempt counts by kind: {dict(Counter(a['spec']['kind'] for a in v['attempts']))}. Objective failure counts: {dict(Counter(a['failure'] for a in v['attempts'] if a['failure']))}.", 'The exact NVFP4 checkpoint declares modelopt and the installed Transformers loader rejects that configuration. NVFP4_REFERENCE_NOT_FEASIBLE; no conversion, fallback checkpoint, or new package. BF16 agreement alone cannot validate NVFP4.','', '## Primary endpoints', 'Choice = highest returned option score; ties select lowest original option index. Gold read only after acquisition. A = original-prefix generated-position score; B = one-token-appended prompt matrix scores at original boundary. Generated tokens separate from choice. Process-level conditional t intervals shown; no independent-pair binomial CI.','', '| Arm | Route | Starts | Endpoint | Exact count / rate | Conditional 95% CI |','|---|---|---:|---|---|---|']
 for arm,x in res['arms'].items():
  n=x['accepted_starts']
  for r in 'AB':
   for k in ['restart_choice','restart_correctness','within_choice','within_correctness','accuracy']+(['restart_token','within_token'] if r=='A' else []):
    a=x[r][k];lines.append(f"| {arm} | {r} | {n} | {k} | {rate(a)} | {ci(a)} |")
   lines.append(f"| {arm} | {r} | {n} | accuracy count range | {x[r]['accuracy_count_range']} / 1024 | — |")
  for k in ['choice','correctness']:
   a=x['cross_route'][k];lines.append(f"| {arm} | A vs B | {n} | matched {k} disagreement | {rate(a)} | {ci(a)} |")
 lines+=['','## Completed-arm contrasts','Welch contrasts on independent process jackknife pseudovalues (restart) or means (within/accuracy). Differences shown in percentage points with unadjusted conditional 95% t intervals; no causal attribution.','', '| Contrast | Route | Endpoint | Difference (pp) | 95% interval (pp) |','|---|---|---|---:|---|']
 for label,c in res['contrasts'].items():
  for r,x in c.items():
   for k,y in x.items():lines.append(f"| {label} | {r} | {k} | {100*y['estimate']:.5f} | [{100*y['ci95'][0]:.5f}, {100*y['ci95'][1]:.5f}] |")
 lines+=['','Paired A-minus-B process summaries:']
 for arm,x in res['arms'].items():
  for k,y in x['paired_A_minus_B'].items():
   if y:lines.append(f"- {arm} {k}: {100*y['estimate']:.5f} pp; {ci(y)}.")
 lines+=['','## Runtime and warnings']
 for arm in ARMS:
  entries=[]
  for a in v['accepted']:
   s=a['spec']
   if s['kind']!='primary' or s['arm']!=arm:continue
   d=R/'acquisition/primary'/s['id'];seal=read(d/'accepted.json');e=read(d/seal['attempt']/'effective-runtime.json');entries.append(e)
  if not entries:continue
  lines.append(f"### {arm} ({len(entries)} accepted primary starts)")
  for k in ['quantization','model_compute_dtype','kv_cache_dtype','attention_backends','prefix_caching','chunked_prefill','compilation_backend','compilation_mode','cuda_graph_mode','flashinfer_autotune','activation_quantization_fusion','enforce_eager']:
   lines.append(f"- {k}: {dict(Counter(str(e[k]) for e in entries))}")
  lines.append(f"- CUDA graph capture evidence: {sum(bool(e['cuda_graph_capture_lines']) for e in entries)}/{len(entries)}; KV capacity logged for {sum(bool(e['kv_capacity_lines']) for e in entries)}/{len(entries)}.")
  for k in entries[0]['warnings']:lines.append(f"- {k} ordinary log message count: total {sum(e['warnings'][k] for e in entries)}, per-start range {min(e['warnings'][k] for e in entries)}–{max(e['warnings'][k] for e in entries)}.")
  # Exact per-start capacity/available memory in raw audit and launch files.
  cap=[re.search(r'GPU KV cache size: ([\d,]+) tokens',l) for e in entries for l in e['kv_capacity_lines']]
  cap=[int(m.group(1).replace(',','')) for m in cap if m]
  lines.append(f"- KV token capacity range: {min(cap) if cap else 'unverified'}–{max(cap) if cap else 'unverified'}. Exact per-start memory, allocation, graph, fusion and autotune logs retained.")
 lines+=['','Scale-conversion and FP8 accuracy messages are observations, not evidence of incorrect scaling. Requested settings may change multiple effective runtime components. A1 default backend may resolve to FlashAttention, making A2 an explicit-selection replication rather than a distinct realized attention backend. Compare actual settings above, not labels.']
 lines+=['','## Independent reference (outcome-selected diagnostic subset)','64 items (32 greatest and 32 least NVFP4 historical Route A restart disagreement; deterministic ID ties; no correctness used for selection). BF16 Transformers eager forward-only, FP32 log_softmax, exact local checkpoint/IDs. Separate inference implementation, not a numerical ground truth. Do not generalize this selected subset.','', '| Build | Stratum | Ref repeats | Choice agreement vs historical starts | Modal agreement | Ref repeat choice disagreement | Mean abs score diff | Mean max-relative diff | Max repeated abs spread |','|---|---|---:|---|---|---|---:|---:|---:|']
 for arm,x in res['reference'].items():
  if not x['strata']:lines.append(f"| {arm} | {x['status']} | {x['reference_repeats']} | N/A | N/A | N/A | N/A | N/A | N/A |")
  for group,y in x['strata'].items():
   def p2(k):d=y[k];return pct(d['numerator'],d['denominator'])
   lines.append(f"| {arm} | {group} | {x['reference_repeats']} | {p2('choice_agreement')} | {p2('modal_choice_agreement')} | {p2('reference_repeat_choice_disagreement')} | {y['absolute_logprob_diff']['mean']:.6f} | {y['relative_max_normalized_diff']['mean']:.6f} | {y['reference_repeated_absolute_score_spread']['max']:.6f} |")
 lines+=['','## Historical comparison and limitations','Historical exact restart counts are in analysis/results.json and the Step 5 archive.', 'The principal manuscript remains deployment-dependent reproducibility. These observations do not establish an isolated KV-cache or attention component cause. Conditional process-level intervals assume exchangeability on this fixed panel; ten-process sample is limited. Multiple descriptive contrasts, no multiplicity adjustment. The shared backend and request-length differences remain.']
 # Replace the historical comparison with authoritative exact rates (not a rounded or stale value).
 old=res['historical_step5']
 lines=[l for l in lines if not l.startswith('Step 5 NVFP4 Route A:')]
 historical=[]
 for r in 'AB':
  c=old[r]['restart_pairs'];historical.append(f"Step 5 NVFP4 {r} restart choice {pct(c['answer_diff'],c['n'])}; correctness {pct(c['correctness_diff'],c['n'])}.")
 lines.insert(lines.index('## Historical comparison and limitations')+1,' '.join(historical)+' Step 6 is not pooled: different acquisition block, n and route sequences.')
 lines+=['','## Integrity and timing',f"Independent raw count audit: {v['status']}; {v['frozen_hashes_verified']} frozen hashes; all accepted seals checked. Minimum observed cooldown {v['minimum_cooldown_seconds']} seconds. Acquisition process time (smokes, references and failed attempts included): {v['acquisition_process_seconds']:.3f} s; wall span including cooldowns: {v['acquisition_wall_seconds']:.3f} s. Analysis: {tim['analysis_seconds']:.3f} s; independent verification: {v['verification_seconds']:.3f} s.",f"Historical Step 5 SHA256 {H5}; Step 4 SHA256 {H4}. The final ZIP SHA256 is in the adjacent verified receipt (a ZIP cannot include its own final digest). No more experiments initiated."]
 (R/'STEP6_REPORT.md').write_text('\n'.join(lines)+'\n')
 return status
def main():
 status=report()
 files=[p for p in sorted(R.rglob('*')) if p.is_file() and not {'cache','__pycache__'}&set(p.relative_to(R).parts) and p.name not in ['controller.lock','SHA256SUMS']]
 m={str(p.relative_to(R)):sha(p) for p in files};manifest=''.join(f'{h}  {n}\n' for n,h in m.items());(R/'SHA256SUMS').write_text(manifest)
 ts=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
 p=ROOT/'handoff'/f'SM120-Step6-{ts}-{status}.zip'
 with ZipFile(p,'x',ZIP_DEFLATED,compresslevel=6) as z:
  for n in m:z.write(R/n,n)
  z.writestr('SHA256SUMS',manifest)
 h=sha(p);receipt=p.with_suffix('.zip.sha256');receipt.write_text(f'{h}  {p.name}\n')
 win=Path('/mnt/c/Users/uraz/Downloads')/p.name;shutil.copy2(p,win);shutil.copy2(receipt,win.with_suffix('.zip.sha256'))
 for a in [p,win]:
  assert sha(a)==h and a.with_suffix('.zip.sha256').read_text()==receipt.read_text()
  with ZipFile(a) as z:
   assert set(z.namelist())==set(m)|{'SHA256SUMS'} and z.read('SHA256SUMS').decode()==manifest
   assert all(hbytes(z.read(n))==v for n,v in m.items())
 print(status,p,win,h,sep='\n')
if __name__=='__main__':main()
