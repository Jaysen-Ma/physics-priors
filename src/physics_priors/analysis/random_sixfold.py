"""Fit the random, branch-stratified six-fold baseline on the shared formula roster."""
import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import os
import platform
import shutil
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy

from physics_priors.analysis import seven_branch_comparison as katz
from physics_priors.paths import ROOT, code_hashes, require_checkout
from physics_priors.priors.history_katz import numeric_prefix


SEED = 8888
N_FOLDS = 6
HISTORIES = tuple(range(1, 15))
WEIGHTS = tuple(range(1, 11))
SPLIT = ROOT / "data/priors/random_sixfold.json"


def assign_folds(rows, seed):
    """Randomise IDs within label combinations and balance branch counts across folds."""
    strata = defaultdict(list)
    for row in rows:
        strata[tuple(sorted(row["tags"]))].append(row["id"])
    rng = np.random.Generator(np.random.PCG64(seed))
    counts = [Counter() for _ in range(N_FOLDS)]
    held = [[] for _ in range(N_FOLDS)]
    # Assign overlapping labels together before filling the single-label quotas.
    for labels in sorted(strata, key=lambda tags: (-len(tags), tags)):
        ids = sorted(strata[labels])
        rng.shuffle(ids)
        for ident in ids:
            load = [(sum(count[tag] for tag in labels), len(fold))
                    for count, fold in zip(counts, held, strict=True)]
            smallest = min(load)
            index = int(rng.choice([i for i, value in enumerate(load) if value == smallest]))
            held[index].append(ident)
            counts[index].update(labels)
    return [sorted(ids) for ids in held]


def freeze(path, data):
    content = json.dumps(data, indent=2) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Inputs differ from the frozen record at {path}")
    else:
        with path.open("x") as f:
            f.write(content)


def prepare(output, create_split=False):
    source = katz.read_json(katz.FOLDS)
    rows = source["rows"]
    branches = source["branches"]
    held = assign_folds(rows, SEED)
    manifest = dict(seed=SEED, roster_sha256=katz.digest(katz.FOLDS), test_folds=held)
    if create_split:
        freeze(SPLIT, manifest)
    elif manifest != katz.read_json(SPLIT):
        raise ValueError("Random fold assignment differs from the saved split.")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)) or sorted(ids) != sorted(i for block in held for i in block):
        raise ValueError("Every equation must appear in exactly one test fold.")
    if set(t for r in rows for t in r["tags"]) != set(branches):
        raise ValueError("Unexpected branch labels.")
    encoded = [dict(id=r["id"], source=r["source"], tags=r["tags"], group="",
                    prefix=numeric_prefix(r["formula"], r["prefix"])) for r in rows]
    prefix_sha = hashlib.sha256(json.dumps([(r["id"], r["prefix"]) for r in encoded],
                                           separators=(",", ":")).encode()).hexdigest()
    reference = katz.read_json(ROOT / "results/prior_scoring/expanded_fluid_numeric_grid.json")
    if prefix_sha != reference["design"]["prefix_sha256"]:
        raise ValueError("The numeric-leaf encoding differs from the reference.")
    folds = []
    for test in held:
        test_set = set(test)
        folds.append({"test": test, "train": {"random": [i for i in ids if i not in test_set]}})
    plan = dict(rows=encoded, branches=branches, folds=folds, training="random", numeric_leaves=True,
                weight=10, share=0.6, settings={f"h{h}": (h, False) for h in HISTORIES})
    files = ["analysis/random_sixfold.py", "analysis/seven_branch_comparison.py",
             *katz.MODEL_FILES, "priors/history_katz.py"]
    output.mkdir(parents=True, exist_ok=True)
    freeze(output / "protocol.json", dict(
        split_sha256=katz.digest(SPLIT), roster_sha256=manifest["roster_sha256"], prefix_sha256=prefix_sha,
        code=code_hashes(files),
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        histories=HISTORIES, numeric_leaves=True, depth_token=False, training_weights=WEIGHTS,
        mixture_shares=[i/10 for i in range(1,11)], primary=dict(history=1, weight=10, share=0.6),
        training="exact complement of test IDs", weighting="equal equations; mean log ratio across labels within equation",
        count="branches with unrounded mean log ratio greater than zero",
        discovery_scores_sha256=katz.digest(ROOT / "results/prior_scoring/fixed_holdout/scores.csv.gz")))
    return plan


def fit_history(history, plan, directory):
    output = Path(directory)
    dest = output / f"h{history}"
    protocol_hash = katz.digest(output / "protocol.json")
    if dest.exists():
        receipt = katz.read_json(dest / "receipt.json")
        if receipt["protocol_sha256"] != protocol_hash or katz.digest(dest / "scores.csv") != receipt["scores_sha256"]:
            raise ValueError(f"Invalid checkpoint at {dest}")
        return
    with tempfile.TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        keys, scores, info = katz.fit_variant(f"h{history}", plan, WEIGHTS, stage)
        if len(keys) != sum(len(r["tags"]) for r in plan["rows"]) or len(set(keys)) != len(keys) or not np.isfinite(scores).all():
            raise ValueError(f"Incomplete scoring at context length {history}")
        with (stage / "scores.csv").open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["history", "id", "fold", "branch", "pooled_logp", *[f"weighted_logp_{w}" for w in WEIGHTS[1:]]])
            for key, values in zip(keys, scores.T, strict=True):
                writer.writerow([history, *key, *values])
        freeze(stage / "receipt.json", dict(history=history, warnings=info["warnings"],
               scores_sha256=katz.digest(stage / "scores.csv"), protocol_sha256=protocol_hash))
        os.rename(stage, dest)
    print(f"Completed and checked h={history}", flush=True)


def fit(output, workers):
    plan = prepare(output)
    with (output / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(fit_history, h, plan, output) for h in HISTORIES]
            for job in jobs:
                job.result()
        with tempfile.TemporaryDirectory(dir=output) as staging:
            archive = Path(staging) / "scores.csv.gz"
            with archive.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                for h in HISTORIES:
                    with (output / f"h{h}/scores.csv").open("rb") as part:
                        if h != HISTORIES[0]:
                            part.readline()
                        shutil.copyfileobj(part, compressed)
            warnings = {str(h): messages for h in HISTORIES
                        if (messages := katz.read_json(output / f"h{h}/receipt.json")["warnings"])}
            receipt = dict(protocol_sha256=katz.digest(output / "protocol.json"),
                           scores_sha256=katz.digest(archive), warnings_by_history=warnings)
            freeze(output / "receipt.json", receipt)
            os.replace(archive, output / archive.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "fit"])
    parser.add_argument("--output", type=Path, default=Path(".scratch/random-sixfold"))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    require_checkout()
    if args.action == "freeze":
        prepare(args.output, create_split=True)
    else:
        fit(args.output, args.workers)
