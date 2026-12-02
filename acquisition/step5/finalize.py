"""Run post-acquisition verification, independent analysis, report and mirrored packaging."""
from common import *
import sys,os,datetime,shutil
from zipfile import ZipFile,ZIP_DEFLATED
def tool(n,out):
    data=subprocess.check_output([sys.executable,'-B',str(R/'code'/n),*([str(R)] if n=='analyze_step5.py' else [])])
    out.write_bytes(data)
    return json.loads(data)
def rate(c,key):
    return f"{c[key]}/{c['n']} ({100*c[key]/c['n']:.6f}%)" if c.get('n',0) else 'not estimable'
def main():
    source=tool('analyze_step5.py',R/'bundled-analysis.json');ind=tool('independent.py',R/'independent-analysis.json')
    for arm,s in source.items():
        x=ind['arms'][arm]
        assert s['accepted_starts']==x['accepted_starts']
        for route in 'AB':
            for field in ['restart_pairs','within_start_repeats']:
                assert s[route][field]=={k:v for k,v in x[route][field].items() if k!='token_diff'}
            if x['accepted_starts']:
                assert s[route]['per_start_correct']==x[route]['per_start_correct'] and s[route]['items_with_any_disagreement']==x[route]['items_with_any_disagreement']
        assert s['matched_first_A_vs_first_B']==x['matched_first_A_vs_first_B']
    status='COMPLETE' if ind['accepted_grid_rows']==163840 and all(x['accepted_starts']==20 for x in ind['arms'].values()) else 'BLOCKED'
    put_path=R/'final-validation.json'
    put_path.write_text(json.dumps({'status':status,'bundled_independent_exact_match':True,'accepted_grid_rows':ind['accepted_grid_rows'],'plan_sha256':ind['plan_sha256'],'planned_rows':163840},indent=2))
    lines=['# SM120 Step 5 — '+status,'','Step 0 remains NOT PASS. Steps 0–4 were not modified.','',f"Accepted {ind['accepted_grid_rows']:,}/163,840 primary score vectors. This is the same frozen 1,024-item panel, not new questions.",'','## Endpoint and methods','Choice endpoint: highest returned option log probability, lowest original option index on exact ties; correctness against separate frozen gold. This is not an actually generated answer. A: unrestricted greedy next-token logprob_token_ids on original prefix. B: '+(read(R/'freeze.json')['b_api'] if (R/'freeze.json').exists() else 'not frozen')+', ordinary prompt continuation scoring at original boundary. One fresh process = one initialization; two passes per route within each process. ABBA/BAAB balanced by plan. Both routes share model/backend; the appended token changes prefill length and prompt scoring can skip prefix-cache reads. No mechanism or API defect inferred. Raw A greedy token disagreement is separate; B post-append token is not compared.','', '## Observed primary results','', '| Build | Route | Starts | First-pass accuracy | Restart answer diff | Restart correctness diff | Within answer diff | Within correctness diff | Items with any restart choice diff |','|---|---|---:|---:|---|---|---|---|---:|']
    for arm,x in ind['arms'].items():
        for r in 'AB':
            p=x[r];a=f"{100*p['accuracy']:.6f}%" if 'accuracy' in p else 'N/A'
            lines.append(f"| {arm} | {r} | {p['starts']} | {a} | {rate(p.get('restart_pairs',{}),'answer_diff')} | {rate(p.get('restart_pairs',{}),'correctness_diff')} | {rate(p['within_start_repeats'],'answer_diff')} | {rate(p['within_start_repeats'],'correctness_diff')} | {p.get('items_with_any_disagreement','N/A')} |")
    for arm,x in ind['arms'].items():
        lines += ['',f'### {arm}',f"First A vs first B answer differences: {rate(x['matched_first_A_vs_first_B'],'answer_diff')}; correctness differences: {rate(x['matched_first_A_vs_first_B'],'correctness_diff')}.",f"Matched normalized score differences: {x['matched_normalized_score_difference']}.",f"Raw A token restart disagreement: {rate(x['A'].get('restart_pairs',{}),'token_diff')}; within: {rate(x['A']['within_start_repeats'],'token_diff')}.",f"Historical Step4 A answer disagreement: {rate(x['historical_step4_A']['historical']['restart_pairs'],'answer_diff')}; new vs historical cross-sample: {rate(x['historical_step4_A']['new_vs_historical'],'answer_diff')}.",f"Ties (first A/B, repeat A/B): {x['A'].get('ties',0)}/{x['B'].get('ties',0)}, {x['A']['repeat_ties']}/{x['B']['repeat_ties']}."]
        for route in 'AB':
            p=x[route];lines.append(f"Route {route} within normalized difference: {p['within_norm_difference']}; early/late restart counts: {p['early_late']['early'].get('restart_pairs',{})} / {p['early_late']['late'].get('restart_pairs',{})}.")
            for seq,s in p['sequence_strata'].items():lines.append(f"{route} {seq}: {s['first']['starts']} starts, restart {s['first'].get('restart_pairs',{})}, within {s['within']}.")
    lines+=['','## Sensitivity and limitations','All explicit pair counts, per-start accuracy, leave-one-start-out, early/late, sequence strata and shared-item resampling appear in independent-analysis.json. Pair observations are dependent; no independent-binomial confidence interval. Item resampling holds starts fixed and is descriptive. Cross-build comparisons include different checkpoint lineage and ordinary KV-cache dtype (see logs); they are not isolated precision effects. No independent kernel mechanism validation. No additional models or causal interventions.','']
    rates={}
    for arm,x in ind['arms'].items():
        for route in 'AB':
            c=x[route].get('restart_pairs',{})
            if c.get('n'):rates[arm,route]=c['answer_diff']/c['n']
    if status=='COMPLETE':
        if all(rates['NVFP4',r]>rates['BF16',r] for r in 'AB'):lines.append('Both documented public methods show higher NVFP4 than BF16 restart choice disagreement on this panel (descriptive support across interfaces).')
        else:lines.append('The two public interfaces do not both reproduce the NVFP4 > BF16 choice-disagreement ordering; preserve this discordance.')
    else:lines.append('Acquisition incomplete. No full-grid conclusion; pending starts remain exactly those without accepted.json. See controller logs and RESUME.md.')
    lines+=['','## Verification','Bundled analyzer and independent raw-score recomputation match exactly on answer/correctness endpoints; complete seals, frozen hashes, positions, shapes and option ordering verified. Smoke remains separate. See final-validation.json, preflight and logs.']
    (R/'REPORT.md').write_text('\n'.join(lines)+'\n')
    # Exclude only caches, locks, bytecode, no prior archives or model weights.
    members=[p for p in sorted(R.rglob('*')) if p.is_file() and not any(k in p.relative_to(R).parts for k in ['cache','__pycache__']) and p.name not in ['controller.lock','SHA256SUMS']]
    manifest={str(p.relative_to(R)):sha(p) for p in members}
    text=''.join(f'{h}  {n}\n' for n,h in manifest.items())
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    dest=ROOT/'handoff'/f'SM120-Step5-{stamp}-{status}.zip'
    with ZipFile(dest,'x',ZIP_DEFLATED,compresslevel=6) as z:
        for p in members:z.write(p,str(p.relative_to(R)))
        z.writestr('SHA256SUMS',text)
    h=sha(dest);receipt=dest.with_suffix('.zip.sha256');receipt.write_text(f'{h}  {dest.name}\n')
    win=Path('/mnt/c/Users/uraz/Downloads')/dest.name
    for p in [dest,win]:
        if p==win:shutil.copy2(dest,p);shutil.copy2(receipt,p.with_suffix('.zip.sha256'))
        assert sha(p)==h and p.with_suffix('.zip.sha256').read_text()==receipt.read_text()
        with ZipFile(p) as z:
            assert set(z.namelist())==set(manifest)|{'SHA256SUMS'}
            assert z.read('SHA256SUMS').decode()==text
            assert all(hashlib.sha256(z.read(n)).hexdigest()==v for n,v in manifest.items())
    print(dest,win,h,status,sep='\n')
if __name__=='__main__':main()
