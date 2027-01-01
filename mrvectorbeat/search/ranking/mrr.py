"""Srednji reciprocni rang preko vise upita."""

from collections.abc import Hashable, Mapping, Sequence
import math

from .reciprocal_rank import reciprocal_rank


def mrr(ranked: Mapping[Hashable, Sequence[Hashable]] | Sequence[Sequence[Hashable]],
        qrels: Mapping[Hashable, Mapping[Hashable, float]] | Sequence[Hashable]) -> float:
    """Prosek RR za recnike upita i ocena ili za liste predloga i po jedan cilj.

    Prazan skup upita daje 0. Prazne liste rezultata ulaze u prosek kao 0.
    """
    if isinstance(ranked, Mapping) and isinstance(qrels, Mapping):
        pairs = ((results, qrels.get(query_id, {})) for query_id, results in ranked.items())
    elif not isinstance(ranked, Mapping) and not isinstance(qrels, Mapping):
        pairs = ((results, {target: 1}) for results, target in zip(ranked, qrels, strict=True))
    else:
        raise TypeError("Ocekivana su dva recnika ili dve sekvence.")
    total = math.fsum(reciprocal_rank(results, grades) for results, grades in pairs)
    return total / len(ranked) if len(ranked) else 0.0
