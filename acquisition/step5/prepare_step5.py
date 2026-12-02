"""Extract frozen, outcome-independent inputs from the verified Step 4 archive."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from zipfile import ZipFile

ARCHIVE_SHA = "0f6fee10442eff1d0a6f3b2ad9f81c5292d5f12e97ac7e9190a7bd253c7b2602"
SEED = 2026120105


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def put(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen file differs: {path}")
    else:
        path.write_bytes(data)


def prepare(archive, out):
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError("Step 4 archive SHA-256 mismatch")
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        manifest = {name: h for h, name in (line.split("  ", 1) for line in z.read("SHA256SUMS").decode().splitlines())}
        if set(manifest) != set(z.namelist()) - {"SHA256SUMS"}:
            raise ValueError("Bad source manifest")
        for name, expected in manifest.items():
            if hashlib.sha256(z.read(name)).hexdigest() != expected:
                raise ValueError(f"Source member mismatch: {name}")
        files = ["primary-inputs.json", "primary-gold.json", "smoke-inputs.json", "smoke-gold.json",
                 "preflight/panel-manifest.json", "preflight/model-verification.json", "primary-plan.json"]
        for name in files:
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            put(path, z.read(name))
    ids = {}
    for mode, expected in [("primary", 1024), ("smoke", 32)]:
        rows = json.loads((out/f"{mode}-inputs.json").read_text())
        gold = json.loads((out/f"{mode}-gold.json").read_text())
        ids[mode] = {r["id"] for r in rows}
        assert len(rows) == expected == len(ids[mode])
        assert [r["id"] for r in rows] == [g["id"] for g in gold]
        for row in rows:
            assert len(row["ids"]) + 2 <= 1024
            assert 2 <= len(row["option_ids"]) <= 10 and len(set(row["option_ids"])) == len(row["option_ids"])
    assert ids["primary"].isdisjoint(ids["smoke"])
    order = [(arm, sequence) for arm in ("BF16", "NVFP4")
             for sequence in ("ABBA", "BAAB") for _ in range(10)]
    random.Random(SEED).shuffle(order)
    plan = {"source_archive_sha256": ARCHIVE_SHA, "seed": SEED, "cooldown_seconds": 60,
            "expected_items_per_pass": 1024, "batch_size": 32, "starts_per_precision": 20,
            "order": [{"id": f"primary-{i:02d}-{arm}", "precision": arm, "routes": seq}
                      for i, (arm, seq) in enumerate(order)],
            "hashes": {name: sha(out/name) for name in files}}
    put(out/"step5-plan.json", (json.dumps(plan, indent=2) + "\n").encode())
    print("Frozen 1,024 primary + 32 smoke items; 40 starts; balanced ABBA/BAAB; 4 passes per start.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    prepare(args.archive, args.destination)
