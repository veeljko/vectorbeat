"""Markovljev lanac prvog reda za predvidjanje sledece pesme ili reci."""

from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable
from itertools import pairwise


class MarkovljevLanac:
    """Svaka sekvenca je zasebna istorija slusanja ili recenica."""

    def __init__(self, sekvence: Iterable[Iterable[Hashable]]):
        prelazi = defaultdict(Counter)
        popularnost = Counter()
        for sekvenca in sekvence:
            for prethodna, sledeca in pairwise(sekvenca):
                prelazi[prethodna][sledeca] += 1
                popularnost[sledeca] += 1
        self.prelazi = dict(prelazi)
        self.najcesce = [pesma for pesma, _ in popularnost.most_common()]

    def predlozi(self, poslednja: Hashable, k: int | None = None) -> list[Hashable]:
        """Vrati vidjene nastavke. Za zadato k dopuni listu popularnim ciljevima obuke."""
        if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k <= 0):
            raise ValueError("k mora biti pozitivan ceo broj.")
        brojac = self.prelazi.get(poslednja, Counter())
        rang = brojac.most_common(None if k is None else k + 1)
        predlozi = [pesma for pesma, _ in rang if pesma != poslednja]
        if k is None:
            return predlozi
        for pesma in self.najcesce:
            if len(predlozi) >= k:
                break
            if pesma != poslednja and pesma not in predlozi:
                predlozi.append(pesma)
        if len(predlozi) < k:
            raise ValueError("Nema dovoljno različitih pesama za traženi broj predloga.")
        return predlozi[:k]

    def izmeri(self, sekvence: Iterable[Iterable[Hashable]]) -> dict[str, float]:
        """Svaki susedni par je jedan primer. MRR koristi celu rang-listu."""
        from mrvectorbeat.search.ranking import hit_rate, mrr

        # Ista poslednja pesma uvek daje istu listu, pa je sortiramo samo jednom.
        rangovi = {}
        liste, ciljevi = [], []
        for sekvenca in sekvence:
            for prethodna, sledeca in pairwise(sekvenca):
                if prethodna not in rangovi:
                    rangovi[prethodna] = self.predlozi(prethodna)
                liste.append(rangovi[prethodna])
                ciljevi.append(sledeca)
        return {
            "hit-rate@1": hit_rate(liste, ciljevi, 1),
            "hit-rate@3": hit_rate(liste, ciljevi, 3),
            "MRR": mrr(liste, ciljevi),
        }
