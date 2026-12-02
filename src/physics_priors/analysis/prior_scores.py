"""Aggregate tree log probabilities for the paper's two evaluation designs."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json

import numpy as np


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_formula_roster(root, expected_sha256):
    """Load the formulas and labels used to reproduce both prior evaluations."""
    raw = (root / "data/priors/formula_roster.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Formula roster differs from the archived evaluation.")
    return json.loads(raw)


N_FOLDS = 6
HISTORIES = tuple(range(1, 15))
WEIGHTS = tuple(range(1, 11))


def holdout_roles(split, roster_ids, fit_record):
    """Validate the reviewed split and the identities used in the published fit."""
    train, test = set(split["train"]), set(split["test"])
    excluded = set(split["excluded"])
    if (len(train) != len(split["train"]) or len(test) != len(split["test"])
            or (len(train), len(test), len(excluded)) != (510, 182, 398)
            or train & test or train & excluded or test & excluded
            or train | test | excluded != set(roster_ids)):
        raise ValueError("The holdout must partition the 1,090 equations into 510 train, 182 test and 398 excluded.")
    role_ids = json.dumps([sorted(train), sorted(test)], separators=(",", ":")).encode()
    if (hashlib.sha256(role_ids).hexdigest() != fit_record["role_ids_sha256"]
            or split["protocol_sha256"] != fit_record["fit_protocol_sha256"]):
        raise ValueError("Holdout role assignments differ from the archived fit.")
    return train, test


def read_fits(path, histories, weights, expected, *, folded):
    """Check every scored equation, fold and branch against the evaluation design."""
    columns = ["pooled_logp", *[f"weighted_logp_{w}" for w in weights[1:]]]
    by_history = defaultdict(list)
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            fold = int(row["fold"]) if folded else 0
            key = (row["id"], fold, row["branch"])
            by_history[int(row["history"])].append((key, [float(row[c]) for c in columns]))
    if set(by_history) != set(histories):
        raise ValueError(f"Incomplete set of context lengths in {path}.")
    fits = {}
    for history in histories:
        keys, values = zip(*sorted(by_history[history]), strict=True)
        scores = np.asarray(values).T
        if len(keys) != len(expected) or set(keys) != expected:
            raise ValueError(f"Invalid held-out equation, fold or branch in {path} at history {history}.")
        if not np.isfinite(scores).all() or (scores > 0).any():
            raise ValueError(f"Invalid log probability in {path} at history {history}.")
        fits[history] = keys, scores
    return fits


def aggregate(fits, branches, weights, shares):
    """Average log gains by branch and by equation, dividing a formula's weight across its labels."""
    keys = next(iter(fits.values()))[0]
    if len(set(keys)) != len(keys):
        raise ValueError("An equation, fold and branch may only be scored once.")
    ids, _, tags = zip(*keys, strict=True)
    tag_counts = Counter(ids)
    overall_weights = np.array([1 / (len(tag_counts) * tag_counts[i]) for i in ids])
    tag_indices = np.array([branches.index(tag) for tag in tags])
    counts = {b: tags.count(b) for b in branches}
    counts['Overall'] = len(tag_counts)

    shape = (len(fits), len(weights), len(shares), len(branches) + 1)
    averages = np.empty(shape)
    with np.errstate(divide='ignore'):
        log_a = np.log(shares)[:, None]
        log_complement = np.log1p(-shares)[:, None]
    for v, (variant_keys, scores) in enumerate(fits.values()):
        if variant_keys != keys:
            raise ValueError('The variants must score identical formula and branch pairs once.')
        for w, delta in enumerate(scores - scores[0]):
            gains = np.logaddexp(log_complement, log_a + delta[None, :])
            averages[v, w, :, -1] = gains @ overall_weights
            for j in range(len(branches)):
                averages[v, w, :, j] = gains[:, tag_indices == j].mean(axis=1)
    return averages, counts
