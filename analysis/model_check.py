"""Model check, restart-count planning and illustrative heatmap data (read-only, CPU).

1. Two-option Gaussian flip model: for each item, take its two most frequently
   top-ranked options across processes (modal and runner-up by mean score), compute
   per-process score difference D_s = score(o1) - score(o2), estimate mu and sigma
   across processes, predict pairwise disagreement 2p(1-p) with p = Phi(mu/sigma),
   and compare with the observed per-item disagreement d_i.
2. Restart-count planning: subsample S' processes without replacement (2000 draws)
   and report the spread of the restart-disagreement estimate.
3. Heatmap data: choices of the 40 most unstable items across processes.
Usage: python model_check.py STEP5.zip OUT.json
"""
import itertools, json, sys, zipfile, math
import numpy as np
from scipy.stats import norm

rng = np.random.default_rng(7)


def load(path):
    z = zipfile.ZipFile(path)
    items = json.loads(z.read('inputs/primary-inputs.json'))
    gold = np.array([ord(r['gold']) - 65 for r in json.loads(z.read('inputs/primary-gold.json'))])
    specs = json.loads(z.read('inputs/step5-plan.json'))['order']
    out = {}
    n = len(items)
    for s in specs:
        recs = [json.loads(l) for l in z.read('starts/' + s['id'] + '/records.jsonl').splitlines()]
        for k, route in enumerate(s['routes']):
            key = (s['precision'], route)
            if any(p['id'] == s['id'] for p in out.get(key, [])):
                continue  # first pass of this route only
            block = recs[k * n:(k + 1) * n]
            out.setdefault(key, []).append(dict(id=s['id'], lp=[np.array(r['option_logprobs']) for r in block]))
    return out, gold


def pairwise(C):
    S = C.shape[0]
    D = np.zeros(C.shape[1])
    for s, t in itertools.combinations(range(S), 2):
        D += C[s] != C[t]
    return D / (S * (S - 1) / 2)


def model_check(procs):
    S = len(procs); N = len(procs[0]['lp'])
    C = np.array([[int(np.argmax(x)) for x in p['lp']] for p in procs])
    obs = pairwise(C)
    pred = np.zeros(N); mus = np.zeros(N); sigs = np.zeros(N)
    for i in range(N):
        M = np.array([p['lp'][i] for p in procs])  # S x options
        order = np.argsort(-M.mean(0))
        o1, o2 = order[0], order[1]
        d = M[:, o1] - M[:, o2]
        mu, sg = d.mean(), d.std(ddof=1)
        mus[i], sigs[i] = mu, sg
        if sg == 0:
            pr = 0.0
        else:
            p = norm.cdf(mu / sg)
            pr = 2 * p * (1 - p)
        pred[i] = pr
    bins = [0, 0.001, 0.05, 0.15, 0.3, 0.5, 1.01]
    tab = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (pred >= lo) & (pred < hi)
        tab.append(dict(lo=lo, hi=hi, n=int(sel.sum()), mean_pred=float(pred[sel].mean()) if sel.any() else None,
                        mean_obs=float(obs[sel].mean()) if sel.any() else None))
    return dict(observed_mean=float(obs.mean()), predicted_mean=float(pred.mean()),
                pearson=float(np.corrcoef(pred, obs)[0, 1]), calibration=tab,
                median_sigma=float(np.median(sigs)), _pred=pred.tolist(), _obs=obs.tolist())


def planning(procs, sizes=(2, 3, 5, 10, 15), draws=2000):
    C = np.array([[int(np.argmax(x)) for x in p['lp']] for p in procs])
    S = C.shape[0]
    M = np.zeros((S, S))
    for s, t in itertools.combinations(range(S), 2):
        M[s, t] = M[t, s] = np.mean(C[s] != C[t])
    res = {}
    for k in sizes:
        est = []
        for _ in range(draws):
            idx = rng.choice(S, k, replace=False)
            sub = M[np.ix_(idx, idx)]
            est.append(100 * sub.sum() / (k * (k - 1)))
        res[k] = dict(mean=float(np.mean(est)), p2_5=float(np.percentile(est, 2.5)), p97_5=float(np.percentile(est, 97.5)))
    return res


def heatmap(procs, gold, top=40):
    C = np.array([[int(np.argmax(x)) for x in p['lp']] for p in procs])
    d = pairwise(C)
    idx = np.argsort(-d)[:top]
    return dict(items=idx.tolist(), choices=C[:, idx].tolist(), gold=gold[idx].tolist(), d=d[idx].tolist())


def main(path, out):
    data, gold = load(path)
    R = {}
    for (prec, route), procs in data.items():
        k = f'{prec}_{route}'
        R[k] = dict(model=model_check(procs), planning=planning(procs))
        if route == 'A':
            R[k]['heatmap'] = heatmap(procs, gold)
    # heatmap for BF16 on NVFP4's top items, for comparison
    Cb = np.array([[int(np.argmax(x)) for x in p['lp']] for p in data[('BF16', 'A')]])
    R['BF16_A']['heatmap_on_nvfp4_items'] = Cb[:, R['NVFP4_A']['heatmap']['items']].tolist()
    json.dump(R, open(out, 'w'))


if __name__ == '__main__':
    main(*sys.argv[1:3])
