"""Leave-one-process-out ranges of restart choice disagreement (Steps 4 and 5).

Usage: python loo.py STEP4.zip STEP5.zip OUT.json
"""
import importlib.util, itertools, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('ea', os.path.join(HERE, 'extended_analysis.py'))
ea = importlib.util.module_from_spec(spec); spec.loader.exec_module(ea)


def main(s4, s5, out):
    p4, *_ = ea.load(s4, 4)
    p5, *_ = ea.load(s5, 5)
    res = {}
    for blk, P, routes in (('step4', p4, 'A'), ('step5', p5, 'AB')):
        for arm in ('BF16', 'NVFP4'):
            for r in routes:
                C = np.array([ea.first(p, r)['choice'] for p in P if p['precision'] == arm])
                S = len(C); M = np.zeros((S, S))
                for s, t in itertools.combinations(range(S), 2):
                    M[s, t] = M[t, s] = np.mean(C[s] != C[t])
                keep = lambda j: [k for k in range(S) if k != j]
                loo = [100 * M[np.ix_(keep(j), keep(j))].sum() / ((S - 1) * (S - 2)) for j in range(S)]
                res[f'{blk}_{arm}_{r}'] = [round(min(loo), 3), round(max(loo), 3)]
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:4])
