"""Katz scoring with the extended tree histories used in the seven-branch study."""

from functools import cache
import math

import numpy as np

from . import model
from .encoding import BINARY, normalized_tree, prefix_labels


NUMBER = 'a'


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
    if token in model.OPERATORS or token == NUMBER:
        return token
    return 'x'


def history_events(prefix, size, use_depth):
    """Extend the context while preserving the original tree tokens."""
    nodes = iter(prefix)

    def visit(token, lineage, depth, sibling=None):
        right = sibling is not None
        word = node_word(token)
        history = lineage
        if right:
            sibling_word = node_word(sibling)
            history = (*history, sibling_word)
            if word == sibling_word == 'x' and token != sibling:
                word = 'y'
        context = history[-size:]
        if use_depth:
            context = (f'depth-{min(depth, 4)}', *context)
        yield ('right' if right else 'left'), context, word
        if token in model.OPERATORS:
            left = next(nodes)
            children_lineage = (*lineage, token)
            yield from visit(left, children_lineage, depth + 1)
            if token in BINARY:
                yield from visit(next(nodes), children_lineage, depth + 1, left)

    yield from visit(next(nodes), ('None',) * size, 0)
    if next(nodes, None) is not None:
        raise ValueError(f'Invalid prefix tree: {prefix}')


def fit_and_score(training, held_out, events, *, numeric_leaves=False):
    """Fit one side-specific model and score each complete held-out tree."""
    samples = {'left': [], 'right': []}
    for ident in training:
        for side, context, word in events[ident]:
            samples[side].append((*context, word))
    backoffs = {side: model.BackOff(phrases) for side, phrases in samples.items()}
    for raw in backoffs.values():
        raw.get_pbo = cache(raw.get_pbo)
        raw.get_alpha = cache(raw.get_alpha)
    vocabulary = (*model.VOCABULARY, NUMBER) if numeric_leaves else model.VOCABULARY
    words = (*vocabulary, 'y')
    normalized = {
        'left': model.NormalisedBackOff(backoffs['left'], vocabulary),
        'right': model.NormalisedBackOff(backoffs['right'], words, follows={'y': 'x'}),
    }

    @cache
    def log_conditional(side, context):
        legal = np.ones(len(words), dtype=bool)
        legal[-1] = side == 'right' and context[-1] == 'x'
        probs = np.array([normalized[side].get_pbo(word, context) for word in words])
        uniform = legal / legal.sum()
        if not probs.any():
            probs = uniform
        probs = (1.0 - model.UNIFORM_MASS) * probs + model.UNIFORM_MASS * uniform
        model.check_table(probs[None, :], legal[None, :])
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
