"""Supplementary descriptive analyses for the SM120 manuscript (read-only, CPU).

Reads the sealed Step 4 and Step 5 archives, reuses the same choice rule as
recompute_uncertainty.py (argmax of returned option log-probabilities, lowest
index on ties) and writes descriptive item-level summaries to JSON.
"""
import collections, itertools, json, sys, zipfile
import numpy as np


def read(z, p):
    return json.loads(z.read(p))


def load(path, step):
    z = zipfile.ZipFile(path)
    pre = 'inputs/' if step == 5 else ''
    items = read(z, pre + 'primary-inputs.json')
    gold = np.array([ord(r['gold']) - 65 for r in read(z, pre + 'primary-gold.json')])
    if step == 5:
        specs = read(z, 'inputs/step5-plan.json')['order']
        dirs = ['starts/' + s['id'] for s in specs]
    else:
        dirs = sorted(n.rsplit('/', 1)[0] for n in z.namelist()
                      if n.startswith('acquisition/primary-') and n.endswith('/accepted.json'))
        specs = [{'id': d.split('/')[-1], 'precision': d.rsplit('-', 1)[-1], 'routes': 'A'} for d in dirs]
    data = []  # per process: dict
    for d, s in zip(dirs, specs):
        a = read(z, d + '/accepted.json')
        raw = z.read(d + '/records.jsonl') if step == 5 else z.read(d + '/' + a['attempt'] + '/responses.jsonl')
        recs = [json.loads(l) for l in raw.splitlines()]
        n = len(items)
        passes = []
        for k, route in enumerate(s['routes']):
            block = recs[k * n:(k + 1) * n]
            lp = [r['option_logprobs'] for r in block]
            choice = np.array([int(np.argmax(x)) for x in lp])
            srt = [sorted(x, reverse=True) for x in lp]
            margin = np.array([x[0] - x[1] for x in srt])
            tok = [tuple(r['sampled_token_ids']) if 'sampled_token_ids' in r else (r['greedy_token_id'],) for r in block] if route == 'A' else None
            cached = np.array([r.get('num_cached_tokens') or 0 for r in block])
            passes.append(dict(route=route, choice=choice, margin=margin, tok=tok, cached=cached))
        data.append(dict(id=s['id'], precision=s['precision'], order=s['routes'], passes=passes))
    return data, gold, items


def first(proc, route):
    return next(p for p in proc['passes'] if p['route'] == route)


def item_stats(procs, gold, route):
    C = np.array([first(p, route)['choice'] for p in procs])  # starts x items
    M = np.array([first(p, route)['margin'] for p in procs])
    n_items = C.shape[1]
    distinct = np.array([len(set(C[:, i])) for i in range(n_items)])
    unstable = distinct > 1
    corr = (C == gold[None, :])
    corr_unstable = np.array([len(set(corr[:, i])) > 1 for i in range(n_items)])
    # pair-level transition types
    tt = collections.Counter()
    for s, t in itertools.combinations(range(C.shape[0]), 2):
        diff = C[s] != C[t]
        cs, ct = corr[s], corr[t]
        tt['wrong_to_wrong'] += int(np.sum(diff & ~cs & ~ct))
        tt['correctness_changing'] += int(np.sum(diff & (cs != ct)))
    med_margin = np.median(M, axis=0)
    bins = [0, 0.25, 0.5, 1, 2, 4, np.inf]
    by_bin = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (med_margin >= lo) & (med_margin < hi)
        pair_dis = []
        for s, t in itertools.combinations(range(C.shape[0]), 2):
            pair_dis.append(np.mean(C[s, sel] != C[t, sel]) if sel.any() else np.nan)
        by_bin.append(dict(lo=lo, hi=None if hi == np.inf else hi, n_items=int(sel.sum()),
                           restart_choice_pct=float(100 * np.nanmean(pair_dis)) if sel.any() else None))
    # majority-vote modal choice share
    modal_share = np.array([collections.Counter(C[:, i]).most_common(1)[0][1] / C.shape[0] for i in range(n_items)])
    return dict(
        n_starts=int(C.shape[0]), n_items=int(n_items),
        items_any_choice_change=int(unstable.sum()),
        items_any_correctness_change=int(corr_unstable.sum()),
        items_ge3_distinct_choices=int((distinct >= 3).sum()),
        max_distinct_choices=int(distinct.max()),
        pair_disagreements=dict(tt),
        median_top1_top2_margin_nats=float(np.median(M)),
        share_items_median_margin_lt_0_5=float(np.mean(med_margin < 0.5)),
        restart_choice_by_median_margin_bin=by_bin,
        mean_modal_share=float(modal_share.mean()),
        accuracy_range_pct=[float(100 * corr.mean(1).min()), float(100 * corr.mean(1).max())],
        correct_items_range=[int(corr.sum(1).min()), int(corr.sum(1).max())],
    )


def token_disagreement(procs):
    T = [first(p, 'A')['tok'] for p in procs]
    cnt = den = 0
    for s, t in itertools.combinations(range(len(T)), 2):
        for a, b in zip(T[s], T[t]):
            cnt += a != b
            den += 1
    return dict(count=cnt, denominator=den)


def within_by_order(procs):
    out = {}
    for order in ('ABBA', 'BAAB'):
        sub = [p for p in procs if p['order'] == order]
        res = {}
        for route in 'AB':
            ps = [[q for q in p['passes'] if q['route'] == route] for p in sub]
            dis = [float(np.mean(a['choice'] != b['choice'])) for a, b in ps]
            cached = [[float(a['cached'].mean()), float(b['cached'].mean())] for a, b in ps]
            res[route] = dict(n_processes=len(sub), within_choice_pct_mean=100 * float(np.mean(dis)),
                              within_choice_pct_range=[100 * min(dis), 100 * max(dis)],
                              mean_cached_tokens_first_second=np.mean(cached, axis=0).tolist())
        out[order] = res
    return out


def ab_matched(procs, gold):
    cnt = corr = den = 0
    for p in procs:
        a, b = first(p, 'A')['choice'], first(p, 'B')['choice']
        cnt += int(np.sum(a != b)); corr += int(np.sum((a == gold) != (b == gold))); den += len(a)
    return dict(choice=cnt, correctness=corr, denominator=den)


def main(step4, step5, out):
    res = {}
    d4, g4, _ = load(step4, 4)
    d5, g5, _ = load(step5, 5)
    assert np.array_equal(g4, g5)
    for name, data, gold, routes in (('step4', d4, g4, 'A'), ('step5', d5, g5, 'AB')):
        res[name] = {}
        for prec in ('BF16', 'NVFP4'):
            procs = [p for p in data if p['precision'] == prec]
            r = {route: item_stats(procs, gold, route) for route in routes}
            r['A_greedy_token_restart'] = token_disagreement(procs)
            if name == 'step5':
                r['within_by_order'] = within_by_order(procs)
                r['AB_first_pass_matched'] = ab_matched(procs, gold)
            res[name][prec] = r
    # cross-arm: how many NVFP4-unstable items are BF16-unstable too (Step 5 route A)
    def unstable(data, prec):
        C = np.array([first(p, 'A')['choice'] for p in data if p['precision'] == prec])
        return np.array([len(set(C[:, i])) > 1 for i in range(C.shape[1])])
    u_b, u_n = unstable(d5, 'BF16'), unstable(d5, 'NVFP4')
    res['step5_overlap_unstable_items_A'] = dict(bf16=int(u_b.sum()), nvfp4=int(u_n.sum()), both=int((u_b & u_n).sum()))
    json.dump(res, open(out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main(*sys.argv[1:4])
