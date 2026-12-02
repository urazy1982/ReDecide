#!/usr/bin/env python3
"""Reproduce every number and figure of the SM120 manuscript from the sealed archives.

CPU only. No model weights, no GPU, no network. The archives are read, never executed.

Usage:
    python reproduce.py EVIDENCE_DIR [--out OUTDIR] [--skip-figures]

EVIDENCE_DIR must contain the four primary archives listed in EVIDENCE below
(file names may carry a prefix; they are matched by pattern and verified by SHA-256).
"""
import argparse, hashlib, json, os, subprocess, sys, tempfile, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
A = HERE / 'analysis'

EVIDENCE = {
    'step4': ('*Step4-Observational-*COMPLETE.zip', '0f6fee10442eff1d0a6f3b2ad9f81c5292d5f12e97ac7e9190a7bd253c7b2602'),
    'step5': ('*Step5-*COMPLETE.zip', '41bc566a278c79cd7f34a4a03faebdc5e88351f0102bfca26f385c74e4039b47'),
    'step6': ('*Step6-*COMPLETE.zip', '841ec8024fc7290926eb715fd4979e7f2dc00a8dc3059be1801d5750f085a3ec'),
    'llama': ('*LlamaPilot-*.zip', '6b1a1a48f90436b626226d0a920047bf8d8af468b6916c0e1822fda5192706dd'),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def locate(ev):
    found = {}
    for key, (pattern, digest) in EVIDENCE.items():
        matches = [p for p in sorted(ev.glob(pattern)) if p.is_file()]
        ok = [p for p in matches if sha256(p) == digest]
        if not ok:
            sys.exit(f'[FAIL] {key}: no file matching {pattern} with SHA-256 {digest} in {ev}')
        found[key] = ok[0]
        print(f'[ OK ] {key}: {ok[0].name}')
    return found


def run(script, *args, stdout=None):
    cmd = [sys.executable, '-I', str(A / script), *map(str, args)]
    print('[RUN ]', script, flush=True)
    if stdout:
        with open(stdout, 'w') as f:
            subprocess.run(cmd, check=True, stdout=f)
    else:
        subprocess.run(cmd, check=True)


def strip(d):
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if 'time' not in k.lower() and 'seconds' not in k.lower()}
    if isinstance(d, list):
        return [strip(x) for x in d]
    if isinstance(d, float):
        return round(d, 9)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('evidence', type=Path)
    ap.add_argument('--out', type=Path, default=HERE / 'reproduced')
    ap.add_argument('--skip-figures', action='store_true')
    a = ap.parse_args()
    ev = locate(a.evidence.resolve())
    res = a.out / 'results'; fig = a.out / 'figures'
    res.mkdir(parents=True, exist_ok=True); fig.mkdir(parents=True, exist_ok=True)
    s4, s5, s6, ll = ev['step4'], ev['step5'], ev['step6'], ev['llama']

    run('recompute_uncertainty.py', s4, s5, res / 'recomputed.json')
    run('extra_analysis.py', s4, s5, res / 'extra.json')
    run('extended_analysis.py', s4, s5, res / 'extended.json')
    run('loo.py', s4, s5, res / 'loo.json')
    run('model_check.py', s5, res / 'modelcheck.json')
    run('revision_analysis.py', s4, s5, res / 'revision.json')
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(s6) as z:
            z.extractall(tmp)
        run('step6_recompute.py', tmp, s5, res / 'step6.json')
    run('llama_recompute.py', ll, s5, res / 'llama.json')
    with tempfile.TemporaryDirectory() as tmp:
        for key in ('step6', 'llama'):
            os.symlink(ev[key], Path(tmp) / ev[key].name)
        run('recount.py', tmp, stdout=res / 'recount.json')

    if not a.skip_figures:
        run('make_figures.py', res / 'recomputed.json', res / 'extra.json', fig)
        run('make_figures2.py', res / 'extended.json', fig)
        run('make_figures3.py', res / 'modelcheck.json', fig)
        run('make_figures4.py', res / 'extended.json', res / 'recomputed.json', res / 'step6.json', fig)

    ref = HERE / 'results'
    bad = []
    for f in sorted(ref.glob('*.json')):
        new = res / f.name
        if not new.exists():
            bad.append(f'{f.name}: missing'); continue
        if strip(json.load(open(f))) != strip(json.load(open(new))):
            bad.append(f'{f.name}: differs')
    if bad:
        print('[FAIL] Differences from the published results:', *bad, sep='\n  ')
        sys.exit(1)
    print(f'[ OK ] All {len(list(ref.glob("*.json")))} result files match the published results. Output in {a.out}')


if __name__ == '__main__':
    main()
