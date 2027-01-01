"""Udeo primera sa tacnim odgovorom medju prvih k predloga."""

from collections.abc import Hashable, Sequence


def hit_rate(liste: Sequence[Sequence[Hashable]], ciljevi: Sequence[Hashable],
             k: int) -> float:
    """Svaki primer ima jedan cilj i doprinosi najvise jednim pogotkom."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k mora biti pozitivan ceo broj.")
    pogoci = sum(cilj in lista[:k] for lista, cilj in zip(liste, ciljevi, strict=True))
    return pogoci / len(ciljevi) if len(ciljevi) else 0.0
