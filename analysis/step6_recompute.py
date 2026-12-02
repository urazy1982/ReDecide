"""Independent CPU recomputation of SM120 Step 6 (read-only).

Reads the extracted Step 6 run directory and the Step 5 archive. Recomputes
restart / within / accuracy / token endpoints per arm and route with process
jackknife intervals, pass-order-stratified restart disagreement, Welch arm
contrasts, and the BF16 reference comparison against Step 5 BF16 Route A.
Usage: python step6_recompute.py STEP6_DIR STEP5.zip OUT.json
"""
import hashlib, itertools, json, os, sys, zipfile
import numpy as np
from scipy.stats import t as tdist


def jk_restart(C):
    S = C.shape[0]
    M = np.zeros((S, S))
    for s, u in itertools.combinations(range(S), 2):
        M[s, u] = M[u, s] = np.mean(C[s] != C[u])
    U = M.sum() / (S * (S - 1))
    loo = np.array([M[np.ix_([k for k in range(S) if k != j], [k for k in range(S) if k != j])].sum() / ((S - 1) * (S - 2)) for j in range(S)])
    pv = S * U - (S - 1) * loo
    h = tdist.ppf(0.975, S - 1) * pv.std(ddof=1) / np.sqrt(S)
    return 100 * U, [100 * (U - h), 100 * (U + h)], 100 * pv


def mean_ci(x):
    x = np.asarray(x); h = tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return 100 * x.mean(), [100 * (x.mean() - h), 100 * (x.mean() + h)], 100 * x


def welch(a, b):
    a, b = np.asarray(a), np.asarray(b)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    d = b.mean() - a.mean(); se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = tdist.ppf(0.975, df) * se
    return [float(d), float(d - h), float(d + h)]


def main(d6, z5path, out):
    plan = json.load(open(os.path.join(d6, 'primary-plan.json')))
    gold = np.array([ord(g['gold']) - 65 for g in json.load(open(os.path.join(d6, 'inputs/primary-gold.json')))])
    items = json.load(open(os.path.join(d6, 'inputs/primary-inputs.json')))
    N = len(items)
    z5 = zipfile.ZipFile(z5path)
    same_inputs = hashlib.sha256(open(os.path.join(d6, 'inputs/primary-inputs.json'), 'rb').read()).hexdigest() == \
        hashlib.sha256(z5.read('inputs/primary-inputs.json')).hexdigest()
    same_gold = hashlib.sha256(open(os.path.join(d6, 'inputs/primary-gold.json'), 'rb').read()).hexdigest() == \
        hashlib.sha256(z5.read('inputs/primary-gold.json')).hexdigest()
    procs = {}
    checks = dict(records=0, input_hash_ok=0, finite=0, option_ids_ok=0, seal_ok=0, processes=0)
    for spec in [o for o in plan['order'] if o['kind'] == 'primary']:
        base = os.path.join(d6, 'acquisition/primary', spec['id'])
        acc = json.load(open(os.path.join(base, 'accepted.json')))
        raw = open(os.path.join(base, acc['attempt'], 'records.jsonl'), 'rb').read()
        checks['processes'] += 1
        checks['seal_ok'] += int(hashlib.sha256(raw).hexdigest() == acc['records_sha256'])
        recs = [json.loads(l) for l in raw.splitlines()]
        passes = []
        for k, route in enumerate(spec['routes']):
            block = recs[k * N:(k + 1) * N]
            for r, it in zip(block, items):
                checks['records'] += 1
                checks['input_hash_ok'] += int(r['id'] == it['id'] and r['input_sha256'] == it['input_sha256'])
                checks['finite'] += int(all(np.isfinite(r['option_logprobs'])) and len(r['option_logprobs']) == len(it['option_ids']))
                checks['option_ids_ok'] += int(r['option_ids'] == it['option_ids'])
            passes.append(dict(route=route, choice=np.array([int(np.argmax(r['option_logprobs'])) for r in block]),
                               tok=[r.get('greedy_token_id') for r in block],
                               cached=float(np.mean([r.get('num_cached_tokens') or 0 for r in block]))))
        procs.setdefault(spec['arm'], []).append(dict(id=spec['id'], order=spec['routes'], passes=passes))
    R = dict(same_inputs_as_step5=same_inputs, same_gold_as_step5=same_gold, checks=checks, arms={}, contrasts={})
    PV = {}
    for arm, P in sorted(procs.items()):
        R['arms'][arm] = {}
        for route in 'AB':
            first = [[q for q in p['passes'] if q['route'] == route][0] for p in P]
            second = [[q for q in p['passes'] if q['route'] == route][1] for p in P]
            C = np.array([q['choice'] for q in first]); Corr = (C == gold[None, :]).astype(int)
            rc, rci, rpv = jk_restart(C); cc, cci, cpv = jk_restart(Corr)
            w = [np.mean(a['choice'] != b['choice']) for a, b in zip(first, second)]
            wc, wci, wpv = mean_ci(w)
            accs = Corr.mean(1); ac, aci, apv = mean_ci(accs)
            res = dict(restart_choice=[rc, rci], restart_correctness=[cc, cci], within_choice=[wc, wci],
                       accuracy=[ac, aci], correct_range=[int(Corr.sum(1).min()), int(Corr.sum(1).max())])
            # stratified restart by order
            strat = {}
            for g in ('ABBA', 'BAAB', 'mixed'):
                vals = []
                for (i, p), (j, q) in itertools.combinations(enumerate(P), 2):
                    key = p['order'] if p['order'] == q['order'] else 'mixed'
                    if key == g:
                        vals.append(np.mean(C[i] != C[j]))
                strat[g] = [len(vals), 100 * float(np.mean(vals))]
            res['stratified_pass1'] = strat
            res['cached_pass1_by_order'] = {o: float(np.mean([f['cached'] for f, p in zip(first, P) if p['order'] == o])) for o in ('ABBA', 'BAAB')}
            res['within_by_order'] = {o: 100 * float(np.mean([x for x, p in zip(w, P) if p['order'] == o])) for o in ('ABBA', 'BAAB')}
            if route == 'A':
                T = [q['tok'] for q in first]
                cnt = sum(a != b for s, u in itertools.combinations(range(len(T)), 2) for a, b in zip(T[s], T[u]))
                res['restart_token'] = [int(cnt), int(len(T) * (len(T) - 1) / 2 * N)]
            R['arms'][arm][route] = res
            PV[(arm, route)] = dict(rc=rpv, cc=cpv, w=wpv, acc=apv)
    for a, b in (('A0', 'A1'), ('A0', 'A2'), ('A1', 'A2')):
        for route in 'AB':
            R['contrasts'][f'{b}-{a}_{route}'] = {k: welch(PV[(a, route)][k], PV[(b, route)][k]) for k in ('rc', 'cc', 'w', 'acc')}
    # BF16 reference vs Step 5 BF16 Route A first pass
    sub = json.load(open(os.path.join(d6, 'reference-subset.json')))
    ids = sub['ids'] if isinstance(sub, dict) and 'ids' in sub else [x['id'] if isinstance(x, dict) else x for x in (sub.get('items') if isinstance(sub, dict) else sub)]
    idx = {it['id']: i for i, it in enumerate(items)}
    s5 = [(s['id'], s['routes']) for s in json.loads(z5.read('inputs/step5-plan.json'))['order'] if s['precision'] == 'BF16']
    hist = []
    for sid, routes in s5:
        recs = [json.loads(l) for l in z5.read(f'starts/{sid}/records.jsonl').splitlines()]
        k = routes.index('A'); hist.append({r['id']: np.array(r['option_logprobs']) for r in recs[k * N:(k + 1) * N]})
    ref = []
    for rd in sorted(os.listdir(os.path.join(d6, 'acquisition/reference'))):
        base = os.path.join(d6, 'acquisition/reference', rd)
        acc = json.load(open(os.path.join(base, 'accepted.json')))
        ref.append({json.loads(l)['id']: np.array(json.loads(l)['option_logprobs']) for l in open(os.path.join(base, acc['attempt'], 'records.jsonl'))})
    agree = tot = 0; modal_agree = 0; diffs = []; rep_dis = 0; norm_diffs = []
    for i in ids:
        r0 = ref[0][i]
        rep_dis += sum(int(np.argmax(r[i]) != np.argmax(r0)) for r in ref[1:])
        hc = [int(np.argmax(h[i])) for h in hist]
        modal = max(set(hc), key=hc.count)
        modal_agree += int(np.argmax(r0) == modal)
        for h in hist:
            tot += 1; agree += int(np.argmax(h[i]) == np.argmax(r0))
            diffs.append(np.abs(h[i] - r0).mean())
            ln = lambda v: v - (np.log(np.exp(v - v.max()).sum()) + v.max())
            norm_diffs.append(np.abs(ln(h[i]) - ln(r0)).mean())
    R['reference'] = dict(items=len(ids), repeats=len(ref), repeat_choice_disagreements=int(rep_dis),
                          choice_agreement=[agree, tot], modal_agreement=[modal_agree, len(ids)],
                          mean_abs_raw_diff=float(np.mean(diffs)), mean_abs_normalized_diff=float(np.mean(norm_diffs)))
    json.dump(R, open(out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main(*sys.argv[1:4])
