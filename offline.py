"""Model-free analysis: threshold calibration, threshold sweep, and content-layer checks.

    python offline.py calibrate            # tau per dataset from key-equal history pairs
    python offline.py sweep                # reuse rate / wrong reuses vs tau on incoming
    python offline.py content              # fold every corpus scenario, check losslessness

None of this calls a model. ``sweep`` simulates the task layer on the incoming stream
with history as the only index (no agent answers are added, so it is a lower bound on
reuse) and grades every reused answer with the dataset's own verify.py.
"""

import argparse
import itertools
import json
import os
import sys
import time

import paths
from content import ContentReuser, reconstruct
from minhash import estimate
from policy import TaskReusePolicy

OUT = os.path.join(paths.HERE, "results", "offline")
TAUS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def calibrate(datasets):
    """Among history pairs with equal validation keys, how similar are same- vs different-answer pairs?"""
    rows = []
    for ds in datasets:
        pol = TaskReusePolicy(ds, paths.env_dir(ds))
        same, diff = [], []
        for ids in pol.by_key.values():
            for a, b in itertools.combinations(ids, 2):
                sim = estimate(pol.lsh.signatures[a], pol.lsh.signatures[b])
                equal = json.dumps(_strip(pol.records[a][1]), sort_keys=True) == \
                    json.dumps(_strip(pol.records[b][1]), sort_keys=True)
                (same if equal else diff).append(sim)
        row = {"dataset": ds, "key_equal_pairs": len(same) + len(diff),
               "same_answer": len(same), "diff_answer": len(diff),
               "max_sim_diff_answer": round(max(diff), 3) if diff else None,
               "min_sim_same_answer": round(min(same), 3) if same else None,
               "suggested_tau": round(max(diff) + 0.05, 2) if diff else 0.0,
               "policy_tau": pol.tau}
        rows.append(row)
        print(json.dumps(row))
    _dump("calibration.json", rows)


def _strip(answer):
    # docs answers carry the record's own hid; compare the category only.
    return {k: v for k, v in answer.items() if k != "duplicate_of"}


def sweep(datasets, taus):
    rows = []
    for ds in datasets:
        verifier = paths.load_verifier(ds)
        tasks = paths.incoming(ds)
        for tau, bucket in itertools.product(taus, (True, False)):
            pol = TaskReusePolicy(ds, paths.env_dir(ds), tau=tau, use_key_bucket=bucket)
            reused = correct = 0
            secs = 0.0
            for task in tasks:
                d = pol.lookup(task)
                secs += d.seconds
                if d.answer is not None:
                    reused += 1
                    correct += not verifier.shortfall(task["tid"], d.answer)
            row = {"dataset": ds, "tau": tau, "key_bucket": bucket, "tasks": len(tasks),
                   "reused": reused, "correct": correct, "wrong": reused - correct,
                   "lookup_ms_per_task": round(1000 * secs / len(tasks), 3)}
            rows.append(row)
        for tau in (0.7, 0.8, 0.85, 0.9, 0.95):   # ablation: similarity alone, no validation key
            pol = TaskReusePolicy(ds, paths.env_dir(ds), tau=tau, use_key_bucket=False, validate=False)
            reused = correct = 0
            for task in tasks:
                d = pol.lookup(task)
                if d.answer is not None:
                    reused += 1
                    correct += not verifier.shortfall(task["tid"], d.answer)
            rows.append({"dataset": ds, "tau": tau, "key_bucket": False, "validate": False,
                         "tasks": len(tasks), "reused": reused, "correct": correct, "wrong": reused - correct})
        default = TaskReusePolicy(ds, paths.env_dir(ds)).tau
        best = [r for r in rows if r["dataset"] == ds and r["tau"] == default and r["key_bucket"]]
        print(ds, "default tau", default, best[0] if best else "")
    _dump("sweep.json", rows)


def content(datasets):
    """Read every file of every scenario in sorted order through the content layer."""
    rows = []
    for ds in datasets:
        if ds not in paths.CORPUS:
            continue
        root = os.path.join(paths.env_dir(ds), "scenarios")
        orig = shown = folds = files = 0
        secs = 0.0
        for scen in sorted(os.listdir(root)):
            reuser = ContentReuser()
            base = os.path.join(root, scen)
            for dirpath, _, names in sorted(os.walk(base)):
                for name in sorted(names):
                    rel = os.path.relpath(os.path.join(dirpath, name), base)
                    text = _numbered(os.path.join(dirpath, name))
                    out = reuser.process("read_file", rel, text)
                    files += 1
                    orig += len(text)
                    shown += len(out)
                    folds += out != text
                    if out != text:   # losslessness: the fold must rebuild the exact output
                        rebuilt = reconstruct(out, reuser.shown)
                        assert rebuilt == text, "lossy fold in %s/%s/%s" % (ds, scen, rel)
            secs += reuser.seconds
        row = {"dataset": ds, "files": files, "folded": folds, "chars_original": orig,
               "chars_shown": shown, "saving_pct": round(100 * (1 - shown / orig), 1),
               "overhead_ms_per_file": round(1000 * secs / files, 3)}
        rows.append(row)
        print(json.dumps(row))
    _dump("content.json", rows)


def _numbered(path):
    """What Spartacus' read_file returns for ``path`` (``N<TAB>line``)."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines()
    return "\n".join("%d\t%s" % (n, line) for n, line in enumerate(lines, 1))


def _dump(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as handle:
        json.dump(rows, handle, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["calibrate", "sweep", "content"])
    ap.add_argument("--datasets", nargs="*", default=paths.ALL)
    args = ap.parse_args()
    {"calibrate": lambda: calibrate(args.datasets),
     "sweep": lambda: sweep(args.datasets, TAUS),
     "content": lambda: content(args.datasets)}[args.what]()
