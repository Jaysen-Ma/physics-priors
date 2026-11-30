"""Refit and verify the Katz priors for either version 1 evaluation."""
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
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy

from physics_priors import RANDOM_SEED
from physics_priors.analysis.prior_scores import HISTORIES, N_FOLDS, WEIGHTS, digest, holdout_roles, read_fits, read_json
from physics_priors.priors._katz.back_off import BackOff
from physics_priors.paths import ROOT, code_hashes, require_checkout
from physics_priors.priors.history_katz import fit_and_score, history_events, numeric_prefix


ROSTER = ROOT / "data/priors/seven_branch_folds.json"
ARCHIVED_PROTOCOL = ROOT / "results/prior_scoring/random_sixfold/protocol.json"
KATZ_WARNINGS = {
    "divide by zero encountered in scalar divide",
    "invalid value encountered in scalar multiply",
    "invalid value encountered in scalar divide",
}
RESULTS = ROOT / "results/prior_scoring"
SPLITS = {
    "sixfold": ROOT / "data/priors/random_sixfold.json",
    "holdout": ROOT / "data/catalog/prior_split.json",
}
ARCHIVES = {
    "sixfold": RESULTS / "random_sixfold/scores.csv.gz",
    "holdout": RESULTS / "fixed_holdout/scores.csv.gz",
}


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
        with tempfile.TemporaryDirectory(dir=path.parent) as staging:
            complete = Path(staging) / path.name
            complete.write_text(content)
            os.replace(complete, path)


def prepare(output, design):
    source = read_json(ROSTER)
    rows, branches = source["rows"], source["branches"]
    ids = [row["id"] for row in rows]
    split = read_json(SPLITS[design])
    reference = read_json(ARCHIVED_PROTOCOL)
    roster_hash = digest(ROSTER)
    if roster_hash != reference["roster_sha256"] or len(ids) != len(set(ids)):
        raise ValueError("Formula roster differs from the archived evaluation.")
    if design == "sixfold":
        held = assign_folds(rows, RANDOM_SEED)
        if (digest(SPLITS[design]) != reference["split_sha256"]
                or held != split["test_folds"] or sorted(ids) != sorted(i for block in held for i in block)):
            raise ValueError("Random fold assignment differs from the saved split.")
        folds = []
        for test in held:
            test_set = set(test)
            folds.append({"test": test, "train": [i for i in ids if i not in test_set]})
        receipt = read_json(RESULTS / "random_sixfold/receipt.json")
        if digest(ARCHIVED_PROTOCOL) != receipt["protocol_sha256"]:
            raise ValueError("Random six-fold protocol differs from its archived receipt.")
        scores_hash = receipt["scores_sha256"]
    else:
        recorded = read_json(RESULTS / "fixed_holdout/summary.json")["fit"]
        train, test = holdout_roles(split, ids, recorded)
        # The original fit visited training and test formulas in catalogue order.
        folds = [{"train": [i for i in ids if i in train], "test": [i for i in ids if i in test]}]
        scores_hash = recorded["scores_sha256"]
    if digest(ARCHIVES[design]) != scores_hash:
        raise ValueError(f"The {design} score archive differs from its recorded checksum.")
    encoded = [dict(id=r["id"], tags=r["tags"],
                    prefix=numeric_prefix(r["formula"], r["prefix"])) for r in rows]
    prefix_sha = hashlib.sha256(json.dumps([(r["id"], r["prefix"]) for r in encoded],
                                           separators=(",", ":")).encode()).hexdigest()
    if prefix_sha != reference["prefix_sha256"]:
        raise ValueError("The numeric-leaf encoding differs from the reference.")
    plan = dict(design=design, rows=encoded, branches=branches, folds=folds)
    files = ["analysis/prior_refit.py", "analysis/prior_scores.py", "priors/encoding.py", "priors/history_katz.py",
             "priors/_katz/back_off.py", "priors/_katz/good_turing.py"]
    output.mkdir(parents=True, exist_ok=True)
    freeze(output / "protocol.json", dict(
        design=design, split_sha256=digest(SPLITS[design]), roster_sha256=roster_hash,
        prefix_sha256=prefix_sha, reference_scores_sha256=scores_hash, code=code_hashes(files),
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        histories=HISTORIES, numeric_leaves=True, depth_token=False, training_weights=WEIGHTS))
    return plan


def score_history(history, plan, weights):
    rows = {row["id"]: row for row in plan["rows"]}
    events = {ident: list(history_events(row["prefix"], history)) for ident, row in rows.items()}
    keys, scores = [], []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        for index, fold in enumerate(plan["folds"]):
            train, test = fold["train"], fold["test"]
            pooled = fit_and_score(train, test, events)
            for branch in plan["branches"]:
                training_branch = [i for i in train if branch in rows[i]["tags"]]
                held_branch = [i for i in test if branch in rows[i]["tags"]]
                weighted = [
                    fit_and_score(train + training_branch * (weight - 1), held_branch, events)
                    for weight in weights[1:]
                ]
                for ident in held_branch:
                    keys.append((ident, index, branch))
                    scores.append([pooled[ident], *(fit[ident] for fit in weighted)])
    katz_source = Path(BackOff.get_pbo.__code__.co_filename)
    for warning in caught:
        if (warning.category is not RuntimeWarning or Path(warning.filename) != katz_source
                or str(warning.message) not in KATZ_WARNINGS):
            raise RuntimeError(f"Unexpected warning at context length {history}: {warning.message}")
    return keys, np.asarray(scores).T, dict(Counter(str(w.message) for w in caught))


def expected_keys(plan):
    tags = {row["id"]: row["tags"] for row in plan["rows"]}
    return {(ident, index, branch) for index, fold in enumerate(plan["folds"])
            for ident in fold["test"] for branch in tags[ident]}


def fit_history(history, plan, directory):
    output = Path(directory)
    dest = output / f"h{history}"
    protocol_hash = digest(output / "protocol.json")
    if dest.exists():
        receipt = read_json(dest / "receipt.json")
        if receipt["protocol_sha256"] != protocol_hash or digest(dest / "scores.csv") != receipt["scores_sha256"]:
            raise ValueError(f"Invalid checkpoint at {dest}")
        return
    with tempfile.TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        keys, scores, warning_counts = score_history(history, plan, WEIGHTS)
        if set(keys) != expected_keys(plan) or len(set(keys)) != len(keys) or not np.isfinite(scores).all():
            raise ValueError(f"Incomplete scoring at context length {history}")
        with (stage / "scores.csv").open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            folded = plan["design"] == "sixfold"
            fields = ["history", "id", *(["fold"] if folded else []), "branch", "pooled_logp"]
            writer.writerow([*fields, *[f"weighted_logp_{w}" for w in WEIGHTS[1:]]])
            for (ident, fold, branch), values in zip(keys, scores.T, strict=True):
                writer.writerow([history, ident, *([fold] if folded else []), branch, *values])
        freeze(stage / "receipt.json", dict(history=history, warnings=warning_counts,
               scores_sha256=digest(stage / "scores.csv"), protocol_sha256=protocol_hash))
        os.rename(stage, dest)
    print(f"Completed and checked h={history}", flush=True)


def fit(output, workers, design):
    if output.resolve().is_relative_to(RESULTS.resolve()):
        raise ValueError("Choose a refit output outside the published results directory.")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = prepare(output, design)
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
            expected = expected_keys(plan)
            folded = design == "sixfold"
            published = read_fits(ARCHIVES[design], HISTORIES, WEIGHTS, expected, folded=folded)
            refit = read_fits(archive, HISTORIES, WEIGHTS, expected, folded=folded)
            max_error = max(float(np.max(np.abs(refit[h][1] - published[h][1]))) for h in HISTORIES)
            if max_error > 1e-12:
                raise ValueError(f"The refit differs from the published log probabilities by up to {max_error}.")
            warnings = {str(h): messages for h in HISTORIES
                        if (messages := read_json(output / f"h{h}/receipt.json")["warnings"])}
            receipt = dict(protocol_sha256=digest(output / "protocol.json"),
                           scores_sha256=digest(archive), max_abs_logp_error=max_error, warnings_by_history=warnings)
            freeze(output / "receipt.json", receipt)
            os.replace(archive, output / archive.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", choices=SPLITS)
    parser.add_argument("--output", type=Path, help="Checkpoint directory (default: .scratch/refits/DESIGN)")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    require_checkout()
    output = args.output or Path(".scratch/refits") / args.design
    fit(output, args.workers, args.design)
    receipt = read_json(output / "receipt.json")
    print(f"Verified {args.design} scores in {output}. Maximum absolute log-score difference: "
          f"{receipt['max_abs_logp_error']:.3g}")


if __name__ == "__main__":
    main()
