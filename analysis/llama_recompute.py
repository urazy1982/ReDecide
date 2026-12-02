"""Independent CPU recomputation of the SM120 Llama pilot (read-only).

Reads the sealed Llama pilot ZIP and the Step 5 archive (for gold labels and the
panel). Verifies record hashes against seals, input identity across arms, and
recomputes restart / within / token / accuracy endpoints, greedy-token vs
option-argmax consistency, and pass-order strata.
Usage: python llama_recompute.py LLAMA.zip STEP5.zip OUT.json
"""
import hashlib, itertools, json, sys, zipfile
import numpy as np
from scipy.stats import t as tdist


def jk(C):
    S = C.shape[0]
    M = np.zeros((S, S))
    for s, u in itertools.combinations(range(S), 2):
        M[s, u] = M[u, s] = np.mean(C[s] != C[u])
    U = M.sum() / (S * (S - 1))
    loo = np.array([M[np.ix_([k for k in range(S) if k != j], [k for k in range(S) if k != j])].sum() / ((S - 1) * (S - 2)) for j in range(S)])
    pv = S * U - (S - 1) * loo
    h = tdist.ppf(0.975, S - 1) * pv.std(ddof=1) / np.sqrt(S)
    return 100 * U, [100 * (U - h), 100 * (U + h)]


def main(lz, s5, out):
    z = zipfile.ZipFile(lz); z5 = zipfile.ZipFile(s5)
    plan = json.loads(z.read('plan.json'))
    items = json.loads(z.read('inputs/primary-inputs.json'))
    ids = [it['id'] for it in items]
    gold = {g['id']: ord(g['gold']) - 65 for g in json.loads(z5.read('inputs/primary-gold.json'))}
    panel5 = [it['id'] for it in json.loads(z5.read('inputs/primary-inputs.json'))]
    batches = [panel5[b * 32:(b + 1) * 32] for b in plan['zero_based_batches']]
    R = dict(models=plan['models'], ids_equal_plan=ids == plan['primary_ids'],
             ids_are_intact_step5_batches=sorted(ids) == sorted(sum(batches, [])),
             items=len(ids))
    procs = {}
    chk = dict(seal_ok=0, rows=0, finite=0, greedy_is_option=0, greedy_equals_choice=0, greedy_records=0)
    input_hash = {}
    for j, (arm, order) in enumerate(plan['primary_schedule']):
        d = f'primary/{j:02d}-{arm}'
        seal = json.loads(z.read(d + '/seal.json')); raw = z.read(d + '/records.jsonl')
        chk['seal_ok'] += int(hashlib.sha256(raw).hexdigest() == seal['records_sha256'])
        chk['seal_ok'] += 0
        rows = [json.loads(l) for l in raw.splitlines()]
        chk['rows'] += len(rows)
        passes = {}
        for r in rows:
            chk['finite'] += int(all(np.isfinite(r['option_logprobs'])))
            input_hash.setdefault((arm, r['id']), set()).add(r.get('realized_input_sha256') or r.get('input_sha256'))
            passes.setdefault((r['pass_index'], r['route']), {})[r['id']] = r
        out_p = []
        for (pi, route), m in sorted(passes.items()):
            ch = np.array([int(np.argmax(m[i]['option_logprobs'])) for i in ids])
            tok = [m[i].get('greedy_token_id') for i in ids]
            cached = float(np.mean([m[i].get('num_cached_tokens') or 0 for i in ids]))
            if route == 'A':
                for i, c in zip(ids, ch):
                    r = m[i]; chk['greedy_records'] += 1
                    chk['greedy_is_option'] += int(r['greedy_token_id'] in r['option_ids'])
                    chk['greedy_equals_choice'] += int(r['greedy_token_id'] == r['option_ids'][c])
            out_p.append(dict(pass_index=pi, route=route, choice=ch, tok=tok, cached=cached))
        procs.setdefault(arm, []).append(dict(order=order, passes=out_p))
    # identical token inputs across arms?
    same = sum(int(input_hash[('BF16', i)] == input_hash[('NVFP4', i)]) for i in ids)
    R['inputs_identical_across_arms'] = [same, len(ids)]
    R['checks'] = chk
    g = np.array([gold[i] for i in ids])
    R['arms'] = {}
    for arm, P in procs.items():
        R['arms'][arm] = {}
        for route in 'AB':
            first = [[q for q in p['passes'] if q['route'] == route][0] for p in P]
            second = [[q for q in p['passes'] if q['route'] == route][1] for p in P]
            C = np.array([q['choice'] for q in first]); Corr = (C == g[None, :]).astype(int)
            S = len(P); pairs = S * (S - 1) // 2
            res = dict(choice=[int(sum((C[a] != C[b]).sum() for a, b in itertools.combinations(range(S), 2))), pairs * len(ids)],
                       correctness=[int(sum((Corr[a] != Corr[b]).sum() for a, b in itertools.combinations(range(S), 2))), pairs * len(ids)],
                       choice_jk=jk(C), correct_by_start=Corr.sum(1).tolist(),
                       within=[int(sum((a['choice'] != b['choice']).sum() for a, b in zip(first, second))), S * len(ids)],
                       items_any_change=int(sum(len(set(C[:, k])) > 1 for k in range(C.shape[1]))),
                       cached_first_by_order={o: float(np.mean([f['cached'] for f, p in zip(first, P) if p['order'] == o])) for o in ('ABBA', 'BAAB')})
            if route == 'A':
                T = [q['tok'] for q in first]
                res['token'] = [int(sum(x != y for a, b in itertools.combinations(range(S), 2) for x, y in zip(T[a], T[b]))), pairs * len(ids)]
                res['token_within'] = [int(sum(x != y for a, b in zip(first, second) for x, y in zip(a['tok'], b['tok']))), S * len(ids)]
            # order strata
            st = {}
            for (a, p), (b, q) in itertools.combinations(enumerate(P), 2):
                key = p['order'] if p['order'] == q['order'] else 'mixed'
                st.setdefault(key, []).append(int((C[a] != C[b]).sum()))
            res['order_strata'] = {k: [sum(v), len(v) * len(ids)] for k, v in st.items()}
            R['arms'][arm][route] = res
    json.dump(R, open(out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main(*sys.argv[1:4])
