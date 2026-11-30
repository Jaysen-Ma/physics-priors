"""Katz scoring with the extended tree histories used in the seven-branch study."""

from functools import cache
import math

import numpy as np

from ._katz.back_off import BackOff, NormalisedBackOff
from .encoding import BINARY, UNARY, normalized_tree, prefix_labels


NUMBER = 'a'
OPERATORS = (*UNARY, *BINARY)
VOCABULARY = ('x', *OPERATORS, NUMBER)
UNIFORM_MASS = 0.001


def numeric_prefix(formula, frozen_prefix):
    """Separate numerical leaves while retaining the frozen tree and symbol identities."""
    tree = normalized_tree(formula)
    if prefix_labels(tree) != frozen_prefix:
        raise ValueError('Formula does not reproduce its frozen prefix tree.')

    def numbers(node):
        label, *children = node
        yield not children and (label.startswith('@') or label == 'pi')
        for child in children:
            yield from numbers(child)

    return [NUMBER if is_number else token
            for token, is_number in zip(frozen_prefix, numbers(tree), strict=True)]


def node_word(token):
    if token in OPERATORS or token == NUMBER:
        return token
    return 'x'


def history_events(prefix, size):
    """Extend the context while preserving the original tree tokens."""
    nodes = iter(prefix)

    def visit(token, lineage, sibling=None):
        right = sibling is not None
        word = node_word(token)
        history = lineage
        if right:
            sibling_word = node_word(sibling)
            history = (*history, sibling_word)
            if word == sibling_word == 'x' and token != sibling:
                word = 'y'
        context = history[-size:]
        yield ('right' if right else 'left'), context, word
        if token in OPERATORS:
            left = next(nodes)
            children_lineage = (*lineage, token)
            yield from visit(left, children_lineage)
            if token in BINARY:
                yield from visit(next(nodes), children_lineage, left)

    yield from visit(next(nodes), ('None',) * size)
    if next(nodes, None) is not None:
        raise ValueError(f'Invalid prefix tree: {prefix}')


def fit_and_score(training, held_out, events):
    """Fit one side-specific model and score each complete held-out tree."""
    samples = {'left': [], 'right': []}
    for ident in training:
        for side, context, word in events[ident]:
            samples[side].append((*context, word))
    backoffs = {side: BackOff(phrases) for side, phrases in samples.items()}
    for raw in backoffs.values():
        raw.get_pbo = cache(raw.get_pbo)
        raw.get_alpha = cache(raw.get_alpha)
    words = (*VOCABULARY, 'y')
    normalized = {
        'left': NormalisedBackOff(backoffs['left'], VOCABULARY),
        'right': NormalisedBackOff(backoffs['right'], words, follows={'y': 'x'}),
    }

    @cache
    def log_conditional(side, context):
        legal = np.ones(len(words), dtype=bool)
        legal[-1] = side == 'right' and context[-1] == 'x'
        probs = np.array([normalized[side].get_pbo(word, context) for word in words])
        uniform = legal / legal.sum()
        if not probs.any():
            probs = uniform
        probs = (1.0 - UNIFORM_MASS) * probs + UNIFORM_MASS * uniform
        if (not np.isfinite(probs).all() or (probs[legal] <= 0).any()
                or (probs[~legal] != 0).any() or not math.isclose(probs.sum(), 1., abs_tol=1e-12, rel_tol=0)):
            raise ValueError('A fitted prior has invalid probabilities or grammar support.')
        logs = np.log(probs, where=legal, out=np.full_like(probs, -np.inf))
        return dict(zip(words, logs, strict=True))

    scores = {
        ident: math.fsum(log_conditional(side, context)[word] for side, context, word in events[ident])
        for ident in held_out
    }
    for raw in backoffs.values():
        raw.get_pbo.cache_clear()
        raw.get_alpha.cache_clear()
    if not all(math.isfinite(score) for score in scores.values()):
        raise ValueError('A Katz fit produced a nonfinite formula score.')
    return scores
