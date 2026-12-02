"""Recompute fixed-panel endpoint agreement from ordinary inference records.

records.jsonl, one object per item/pass: route, pass_index (0..3), id,
input_sha256, option_ids, option_logprobs. Gold stays separate.
"""
import argparse
import json
import hashlib
import math
from collections import Counter
from itertools import combinations
from pathlib import Path


def score(values):
    if not 2 <= len(values) <= 10 or not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid choice vector")
    return chr(65 + max(range(len(values)), key=values.__getitem__))


def disagreement(left, right):
    if len(left) != len(right):
        raise ValueError("Unequal panels")
    return {"n": len(left), "answer_diff": sum(a[0] != b[0] for a,b in zip(left,right)),
            "correctness_diff": sum(a[1] != b[1] for a,b in zip(left,right))}


def pair_summary(vectors):
    totals = Counter()
    for a, b in combinations(vectors, 2):
        totals.update(disagreement(a,b))
    return dict(totals)


def read_start(path, spec, panel, gold):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    n = len(panel)
    if len(rows) != 4*n:
        raise ValueError(f"Incomplete start: {path}")
    output = {}
    for i, route in enumerate(spec["routes"]):
        block = rows[i*n:(i+1)*n]
        vectors = []
        for row, item, target in zip(block, panel, gold, strict=True):
            if (row["pass_index"],row["route"],row["id"],row["input_sha256"],row["option_ids"]) != (i,route,item["id"],item["input_sha256"],item["option_ids"]):
                raise ValueError(f"Input/order mismatch: {path}")
            vals = row["option_logprobs"]
            if len(vals) != len(item["option_ids"]):
                raise ValueError("Missing scores")
            answer = score(vals)
            vectors.append((answer,answer==target["gold"]))
        output.setdefault(route,[]).append(vectors)
    return output


def main(root):
    plan = json.loads((root/"inputs/step5-plan.json").read_text())
    for name, expected in plan["hashes"].items():
        if hashlib.sha256((root/"inputs"/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen input mismatch: {name}")
    panel = json.loads((root/"inputs/primary-inputs.json").read_text())
    gold = json.loads((root/"inputs/primary-gold.json").read_text())
    assert [x["id"] for x in panel] == [x["id"] for x in gold]
    results = {}
    for arm in ("BF16","NVFP4"):
        starts = []
        for spec in plan["order"]:
            if spec["precision"] != arm:
                continue
            folder = root/"starts"/spec["id"]
            if not (folder/"accepted.json").is_file():
                continue
            accepted = json.loads((folder/"accepted.json").read_text())
            record_path = folder/"records.jsonl"
            if hashlib.sha256(record_path.read_bytes()).hexdigest() != accepted["records_sha256"]:
                raise ValueError(f"Unverified records: {record_path}")
            starts.append(read_start(record_path, spec, panel,gold))
        output = {"accepted_starts":len(starts),"planned_starts":20}
        for route in ("A","B"):
            vectors = [s[route][0] for s in starts]
            p = pair_summary(vectors)
            inner = Counter()
            for s in starts:
                inner.update(disagreement(*s[route]))
            output[route]={"restart_pairs":p,"within_start_repeats":dict(inner),
                           "per_start_correct":[sum(x[1] for x in v) for v in vectors],
                           "items_with_any_disagreement":sum(len({v[i][0] for v in vectors})>1 for i in range(len(panel))) if vectors else None}
        cross=Counter()
        for s in starts:
            cross.update(disagreement(s["A"][0],s["B"][0]))
        output["matched_first_A_vs_first_B"]=dict(cross)
        results[arm]=output
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    main(p.parse_args().run)
