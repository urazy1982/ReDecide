"""Revision analyses requested by internal review (read-only, CPU).

1. Pass-order-stratified restart disagreement in Step 5 (ABBA-ABBA, BAAB-BAAB,
   ABBA-BAAB pairs), for both routes and both arms, for the first and second pass
   of each route, with process-level jackknife intervals within strata.
2. Out-of-sample margin-dispersion validation: fit per-item (mu, sigma) on Step 4
   NVFP4/BF16 Route A and predict Step 5 per-item restart disagreement.
3. Scoring-interface consistency checks from the archived records.
Usage: python revision_analysis.py STEP4.zip STEP5.zip OUT.json
"""
import itertools, json, sys, zipfile
import numpy as np
from scipy.stats import norm, t as tdist


def read(z, p):
    return json.loads(z.read(p))


def load5(path):
    z = zipfile.ZipFile(path)
    items = read(z, 'inputs/primary-inputs.json')
    specs = read(z, 'inputs/step5-plan.json')['order']
    n = len(items)
    P = []
    for s in specs:
        recs = [json.loads(l) for l in z.read('starts/' + s['id'] + '/records.jsonl').splitlines()]
        passes = []
        for k, route in enumerate(s['routes']):
            block = recs[k * n:(k + 1) * n]
            passes.append(dict(route=route, lp=[np.array(r['option_logprobs']) for r in block],
                               cached=np.array([r.get('num_cached_tokens') or 0 for r in block]),
                               scored=[r.get('scored_position') for r in block],
                               start=[r.get('prompt_logprob_start') for r in block],
                               shape=[r.get('matrix_shape') for r in block],
                               app=[r.get('appended_token_id') for r in block],
                               opt=[r['option_ids'] for r in block]))
        P.append(dict(id=s['id'], arm=s['precision'], order=s['routes'], passes=passes))
    return P, items


def load4(path):
    z = zipfile.ZipFile(path)
    dirs = sorted(n.rsplit('/', 1)[0] for n in z.namelist()
                  if n.startswith('acquisition/primary-') and n.endswith('/accepted.json'))
    P = []
    for d in dirs:
        a = read(z, d + '/accepted.json')
        recs = [json.loads(l) for l in z.read(d + '/' + a['attempt'] + '/responses.jsonl').splitlines()]
        P.append(dict(arm=d.rsplit('-', 1)[-1], lp=[np.array(r['option_logprobs']) for r in recs]))
    return P


def choices(lps):
    return np.array([int(np.argmax(x)) for x in lps])


def pair_rate(a, b):
    return float(np.mean(a != b))


def strata(P, arm, route, which):
    """which=0: first pass of route, 1: second pass."""
    procs = [p for p in P if p['arm'] == arm]
    C = [choices([q for q in p['passes'] if q['route'] == route][which]['lp']) for p in procs]
    orders = [p['order'] for p in procs]
    S = len(procs)
    groups = {'ABBA-ABBA': [], 'BAAB-BAAB': [], 'ABBA-BAAB': []}
    for s, u in itertools.combinations(range(S), 2):
        key = '-'.join(sorted([orders[s], orders[u]])) if orders[s] != orders[u] else f'{orders[s]}-{orders[u]}'
        key = 'ABBA-BAAB' if orders[s] != orders[u] else key
        groups[key].append((s, u, pair_rate(C[s], C[u])))
    out = {}
    for g, lst in groups.items():
        vals = np.array([x[2] for x in lst])
        est = 100 * vals.mean()
        # jackknife over processes involved
        idx = sorted(set([x[0] for x in lst] + [x[1] for x in lst]))
        pv = []
        for j in idx:
            rest = np.array([x[2] for x in lst if j not in (x[0], x[1])])
            pv.append(len(idx) * est - (len(idx) - 1) * 100 * rest.mean())
        pv = np.array(pv); se = pv.std(ddof=1) / np.sqrt(len(pv))
        h = tdist.ppf(0.975, len(pv) - 1) * se
        cached = [float(np.mean([q for q in procs[i]['passes'] if q['route'] == route][which]['cached'])) for i in idx]
        out[g] = dict(pairs=len(lst), estimate_pct=float(est), ci95=[float(est - h), float(est + h)],
                      mean_cached_tokens=float(np.mean(cached)))
    return out


def fit_mu_sigma(lps_by_proc):
    S = len(lps_by_proc); N = len(lps_by_proc[0])
    res = []
    for i in range(N):
        M = np.array([p[i] for p in lps_by_proc])
        o = np.argsort(-M.mean(0))
        d = M[:, o[0]] - M[:, o[1]]
        res.append((o[0], o[1], d.mean(), d.std(ddof=1)))
    return res


def predict(fit):
    out = []
    for o1, o2, mu, sg in fit:
        if sg == 0:
            out.append(0.0)
        else:
            p = norm.cdf(mu / sg); out.append(2 * p * (1 - p))
    return np.array(out)


def item_disagreement(C):
    S = C.shape[0]; D = np.zeros(C.shape[1])
    for s, u in itertools.combinations(range(S), 2):
        D += C[s] != C[u]
    return D / (S * (S - 1) / 2)


def main(s4, s5, out):
    P5, items = load5(s5)
    P4 = load4(s4)
    R = {'stratified': {}}
    for arm in ('BF16', 'NVFP4'):
        for route in 'AB':
            for which in (0, 1):
                R['stratified'][f'{arm}_{route}_pass{which + 1}'] = strata(P5, arm, route, which)
    # out-of-sample margin-dispersion: Step 4 fit -> Step 5 observed (route A first pass)
    R['oos'] = {}
    for arm in ('BF16', 'NVFP4'):
        fit4 = fit_mu_sigma([p['lp'] for p in P4 if p['arm'] == arm])
        pred = predict(fit4)
        C5 = np.array([choices([q for q in p['passes'] if q['route'] == 'A'][0]['lp']) for p in P5 if p['arm'] == arm])
        obs5 = item_disagreement(C5)
        C4 = np.array([choices(p['lp']) for p in P4 if p['arm'] == arm])
        obs4 = item_disagreement(C4)
        bins = [0, 0.001, 0.05, 0.15, 0.3, 0.51]
        cal = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (pred >= lo) & (pred < hi)
            cal.append(dict(lo=lo, hi=hi, n=int(sel.sum()), pred=float(100 * pred[sel].mean()) if sel.any() else None,
                            obs5=float(100 * obs5[sel].mean()) if sel.any() else None))
        R['oos'][arm] = dict(pearson_pred4_obs5=float(np.corrcoef(pred, obs5)[0, 1]),
                             pearson_obs4_obs5=float(np.corrcoef(obs4, obs5)[0, 1]),
                             mean_pred=float(100 * pred.mean()), mean_obs5=float(100 * obs5.mean()),
                             mae_pp=float(100 * np.abs(pred - obs5).mean()), calibration=cal)
    # interface consistency checks
    chk = dict(records=0, routeB_scored_eq_len=0, routeB_start_eq_len_minus1=0, routeB_shape_ok=0,
               routeB_appended_is_first_option=0, option_ids_match_frozen=0, B_records=0)
    corr = {'BF16': [], 'NVFP4': []}
    for p in P5:
        A = [q for q in p['passes'] if q['route'] == 'A'][0]; B = [q for q in p['passes'] if q['route'] == 'B'][0]
        for q in p['passes']:
            for i, it in enumerate(items):
                chk['records'] += 1
                chk['option_ids_match_frozen'] += int(q['opt'][i] == it['option_ids'])
                if q['route'] == 'B':
                    chk['B_records'] += 1
                    L = len(it['ids'])
                    chk['routeB_scored_eq_len'] += int(q['scored'][i] == L)
                    chk['routeB_start_eq_len_minus1'] += int(q['start'][i] == L - 1)
                    chk['routeB_shape_ok'] += int(q['shape'][i] == [1, len(it['option_ids'])])
                    chk['routeB_appended_is_first_option'] += int(q['app'][i] == it['option_ids'][0])
        # correlation of normalized option scores A vs B (log-softmax over options)
        ra = []; rb = []
        for i in range(len(items)):
            a = A['lp'][i]; b = B['lp'][i]
            a = a - np.log(np.exp(a - a.max()).sum()) - a.max(); b = b - np.log(np.exp(b - b.max()).sum()) - b.max()
            ra.extend(a.tolist()); rb.extend(b.tolist())
        corr[p['arm']].append(float(np.corrcoef(ra, rb)[0, 1]))
    chk['AB_normalized_score_pearson_min'] = {k: min(v) for k, v in corr.items()}
    chk['AB_normalized_score_pearson_mean'] = {k: float(np.mean(v)) for k, v in corr.items()}
    R['interface_checks'] = chk
    json.dump(R, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:4])
