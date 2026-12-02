"""Extended descriptive analyses for the SM120 manuscript (read-only, CPU).

All quantities are post hoc and descriptive. Choice rule: argmax of returned
option log-probabilities, lowest index on exact ties (numpy argmax).
Usage: python extended_analysis.py STEP4.zip STEP5.zip OUT.json
"""
import collections, itertools, json, sys, zipfile
import numpy as np

rng = np.random.default_rng(20261201)


def read(z, p):
    return json.loads(z.read(p))


def load(path, step):
    z = zipfile.ZipFile(path)
    pre = 'inputs/' if step == 5 else ''
    items = read(z, pre + 'primary-inputs.json')
    goldrec = read(z, pre + 'primary-gold.json')
    gold = np.array([ord(r['gold']) - 65 for r in goldrec])
    if step == 5:
        specs = read(z, 'inputs/step5-plan.json')['order']
        dirs = ['starts/' + s['id'] for s in specs]
    else:
        dirs = sorted(n.rsplit('/', 1)[0] for n in z.namelist()
                      if n.startswith('acquisition/primary-') and n.endswith('/accepted.json'))
        specs = [{'id': d.split('/')[-1], 'precision': d.rsplit('-', 1)[-1], 'routes': 'A'} for d in dirs]
    procs = []
    n = len(items)
    for d, s in zip(dirs, specs):
        a = read(z, d + '/accepted.json')
        raw = z.read(d + '/records.jsonl') if step == 5 else z.read(d + '/' + a['attempt'] + '/responses.jsonl')
        recs = [json.loads(l) for l in raw.splitlines()]
        passes = []
        for k, route in enumerate(s['routes']):
            block = recs[k * n:(k + 1) * n]
            L = [np.array(r['option_logprobs']) for r in block]
            passes.append(dict(route=route, lp=L, choice=np.array([int(np.argmax(x)) for x in L]),
                               secs=float(sum(r.get('batch_seconds', 0) for r in block[::32]))))
        procs.append(dict(id=s['id'], idx=int(s['id'].split('-')[1]), precision=s['precision'],
                          order=s['routes'], passes=passes))
    return procs, gold, goldrec, items


def first(p, route):
    return next(q for q in p['passes'] if q['route'] == route)


def U(C, sel=None):
    """Pairwise restart disagreement over item subset sel."""
    if sel is not None:
        C = C[:, sel]
    S = C.shape[0]
    tot = 0.0
    for s, t in itertools.combinations(range(S), 2):
        tot += np.mean(C[s] != C[t])
    return 100 * tot / (S * (S - 1) / 2)


def two_way_bootstrap(C, B=400):
    S, N = C.shape
    out = []
    for _ in range(B):
        ps = rng.choice(S, S, replace=True)
        it = rng.choice(N, N, replace=True)
        Cb = C[ps][:, it]
        # pairs among resampled processes, excluding identical-index pairs
        tot = cnt = 0
        for a, b in itertools.combinations(range(S), 2):
            if ps[a] == ps[b]:
                continue
            tot += np.mean(Cb[a] != Cb[b]); cnt += 1
        out.append(100 * tot / cnt)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def item_bootstrap(C, B=1000):
    S, N = C.shape
    D = np.zeros(N)
    for s, t in itertools.combinations(range(S), 2):
        D += (C[s] != C[t])
    D /= S * (S - 1) / 2
    est = [100 * D[rng.choice(N, N, replace=True)].mean() for _ in range(B)]
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def analyse(procs, gold, goldrec, items, route, label):
    P = sorted([p for p in procs], key=lambda p: p['idx'])
    C = np.array([first(p, route)['choice'] for p in P])
    LP = [first(p, route)['lp'] for p in P]
    N = C.shape[1]
    cats = np.array([g['category'] for g in goldrec])
    nopt = np.array([g['options_count'] for g in goldrec])
    plen = np.array([len(i['ids']) for i in items])
    corr = C == gold[None, :]
    res = {}
    res['per_process_accuracy_pct'] = (100 * corr.mean(1)).tolist()
    res['process_ids_time_order'] = [p['id'] for p in P]
    # category
    res['by_category'] = {c: dict(n=int((cats == c).sum()), restart_choice_pct=U(C, cats == c),
                                  accuracy_pct=float(100 * corr[:, cats == c].mean()))
                          for c in sorted(set(cats))}
    # option count
    res['by_option_count'] = {int(k): dict(n=int((nopt == k).sum()), restart_choice_pct=U(C, nopt == k))
                              for k in sorted(set(nopt))}
    # prompt length tertiles
    q = np.quantile(plen, [1 / 3, 2 / 3])
    bins = [(plen <= q[0]), (plen > q[0]) & (plen <= q[1]), (plen > q[1])]
    res['by_prompt_length_tertile'] = [dict(range=[int(plen[b].min()), int(plen[b].max())], n=int(b.sum()),
                                            restart_choice_pct=U(C, b)) for b in bins]
    # early vs late processes (time order within arm)
    S = C.shape[0]
    h = S // 2
    res['early_late_restart_choice_pct'] = [U(C[:h]), U(C[h:])]
    cross = np.mean([np.mean(C[a] != C[b]) for a in range(h) for b in range(h, S)]) * 100
    res['early_vs_late_cross_pct'] = float(cross)
    # per-item SD of option log-prob of the modal option across processes
    modal = np.array([collections.Counter(C[:, i]).most_common(1)[0][0] for i in range(N)])
    sd = np.array([np.std([LP[s][i][modal[i]] for s in range(S)]) for i in range(N)])
    res['modal_option_logprob_sd'] = dict(median=float(np.median(sd)), p90=float(np.percentile(sd, 90)),
                                         share_zero=float(np.mean(sd == 0)), max=float(sd.max()))
    res['_sd'] = sd.tolist()
    # top-1 minus top-2 margin per item (median across processes)
    marg = np.array([[np.sort(LP[s][i])[-1] - np.sort(LP[s][i])[-2] for i in range(N)] for s in range(S)])
    res['_median_margin'] = np.median(marg, 0).tolist()
    res['exact_tie_records'] = int((marg == 0).sum())
    # per-item disagreement
    D = np.zeros(N)
    for s, t in itertools.combinations(range(S), 2):
        D += (C[s] != C[t])
    D /= S * (S - 1) / 2
    res['_item_disagreement'] = D.tolist()
    res['items_ge_10pct'] = int((D >= 0.10).sum())
    res['items_ge_50pct_pairs'] = int((D >= 0.5).sum())
    res['share_of_disagreement_top50_items'] = float(np.sort(D)[::-1][:50].sum() / D.sum()) if D.sum() else None
    res['share_of_disagreement_top10pct_items'] = float(np.sort(D)[::-1][:N // 10].sum() / D.sum()) if D.sum() else None
    res['modal'] = modal.tolist()
    res['item_bootstrap_ci95'] = item_bootstrap(C)
    res['two_way_bootstrap_ci95'] = two_way_bootstrap(C)
    # majority vote accuracy
    res['majority_vote_accuracy_pct'] = float(100 * np.mean(modal == gold))
    res['mean_single_run_accuracy_pct'] = float(100 * corr.mean())
    # any-correct / all-correct across processes
    res['items_correct_in_all_processes'] = int(corr.all(0).sum())
    res['items_correct_in_some_but_not_all'] = int((corr.any(0) & ~corr.all(0)).sum())
    return res


def main(s4, s5, out):
    p4, g4, gr4, it4 = load(s4, 4)
    p5, g5, gr5, it5 = load(s5, 5)
    R = {}
    for blk, procs, g, gr, it, routes in (('step4', p4, g4, gr4, it4, 'A'), ('step5', p5, g5, gr5, it5, 'AB')):
        R[blk] = {}
        for prec in ('BF16', 'NVFP4'):
            pp = [p for p in procs if p['precision'] == prec]
            R[blk][prec] = {r: analyse(pp, g, gr, it, r, f'{blk}-{prec}-{r}') for r in routes}
    # cross-arm comparisons (Step 5 route A)
    mb = np.array(R['step5']['BF16']['A']['modal']); mn = np.array(R['step5']['NVFP4']['A']['modal'])
    R['step5_modal_choice_agreement_BF16_vs_NVFP4_pct'] = float(100 * np.mean(mb == mn))
    db = np.array(R['step5']['BF16']['A']['_item_disagreement']); dn = np.array(R['step5']['NVFP4']['A']['_item_disagreement'])
    R['step5_item_disagreement_spearman'] = float(np.corrcoef(np.argsort(np.argsort(db)), np.argsort(np.argsort(dn)))[0, 1])
    # step4 vs step5 per-item disagreement correlation (NVFP4 A)
    d4 = np.array(R['step4']['NVFP4']['A']['_item_disagreement'])
    R['step4_vs_step5_item_disagreement_pearson_NVFP4'] = float(np.corrcoef(d4, dn)[0, 1])
    d4b = np.array(R['step4']['BF16']['A']['_item_disagreement'])
    R['step4_vs_step5_item_disagreement_pearson_BF16'] = float(np.corrcoef(d4b, db)[0, 1])
    # step5 per-process within disagreement vs order, and A-B first-pass per process
    wp = {}
    for prec in ('BF16', 'NVFP4'):
        rows = []
        for p in sorted([p for p in p5 if p['precision'] == prec], key=lambda p: p['idx']):
            A = [q for q in p['passes'] if q['route'] == 'A']; Bp = [q for q in p['passes'] if q['route'] == 'B']
            rows.append(dict(id=p['id'], order=p['order'], within_A_pct=float(100 * np.mean(A[0]['choice'] != A[1]['choice'])),
                             within_B_pct=float(100 * np.mean(Bp[0]['choice'] != Bp[1]['choice'])),
                             firstA_vs_firstB_pct=float(100 * np.mean(A[0]['choice'] != Bp[0]['choice']))))
        wp[prec] = rows
    R['step5_per_process'] = wp
    json.dump(R, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:4])
