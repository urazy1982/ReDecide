"""Recount first-occurrence restart endpoints from sealed ZIPs, using the standard library."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
from zipfile import ZipFile


def recount(archive, gold, pilot):
    groups = defaultdict(list)
    suffix = '/seal.json' if pilot else '/accepted.json'
    prefix = 'primary/' if pilot else 'acquisition/primary/'
    for path in sorted(archive.namelist()):
        if not (path.startswith(prefix) and path.endswith(suffix)):
            continue
        seal = json.loads(archive.read(path))
        root = path.rsplit('/', 1)[0]
        arm = root.split('-')[-1]
        data_root = root if pilot else root + '/' + seal['attempt']
        data = archive.read(data_root + '/records.jsonl')
        assert sha256(data).hexdigest() == seal['records_sha256']
        rows = list(map(json.loads, data.splitlines()))
        assert len(rows) == seal['rows'] == (512 if pilot else 4096)
        for route in 'AB':
            select = [r for r in rows if r['route'] == route]
            first = min(r['pass_index'] for r in select)
            items = {}
            for r in select:
                if r['pass_index'] != first:
                    continue
                scores = r['option_logprobs']
                choice = max(range(len(scores)), key=scores.__getitem__)
                token = r.get('greedy_token_id') if route == 'A' else None
                if pilot and route == 'A':
                    assert token in r['option_ids']
                items[r['id']] = (choice, choice == gold[r['id']], token)
            assert len(items) == (128 if pilot else 1024)
            groups[arm, route].append(items)
    counts = {}
    for (arm, route), starts in sorted(groups.items()):
        assert len(starts) == (4 if pilot else 10)
        choice = correct = token = denominator = 0
        for a, b in combinations(starts, 2):
            assert a.keys() == b.keys()
            for key, left in a.items():
                right = b[key]
                choice += left[0] != right[0]
                correct += left[1] != right[1]
                token += left[2] != right[2]
                denominator += 1
        counts[arm + '_' + route] = dict(choice=choice, correctness=correct,
            greedy_token=token if route == 'A' else None, denominator=denominator)
    return counts


if __name__ == '__main__':
    root = Path(sys.argv[1] if len(sys.argv) > 1 else 'evidence')
    with ZipFile(next(root.glob('*Step6-*.zip'))) as s6, ZipFile(next(root.glob('*LlamaPilot*.zip'))) as pilot:
        gold = {r['id']: ord(r['gold']) - ord('A') for r in json.loads(s6.read('inputs/primary-gold.json'))}
        print(json.dumps({'Step6': recount(s6, gold, False), 'Llama': recount(pilot, gold, True)}, indent=2))
