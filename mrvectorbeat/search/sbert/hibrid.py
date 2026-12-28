"""Iste liste porodica za RRF u aplikaciji i u evaluaciji."""

from collections.abc import Hashable, Iterable
from dataclasses import dataclass

from mrvectorbeat.search.sbert.faiss import po_porodici


DUBINA = 100
RRF_K = 60


def rrf(liste: Iterable[Iterable[Hashable]], k: int = RRF_K) -> tuple[list, dict]:
    """Saberi 1 / (k + mesto) za svaku porodicu, bez koriscenja ocena modela."""
    if k < 0:
        raise ValueError("RRF konstanta k mora biti nenegativna.")
    zbir = {}
    for lista in liste:
        for mesto, porodica in enumerate(lista, start=1):
            zbir[porodica] = zbir.get(porodica, 0.0) + 1 / (k + mesto)
    return sorted(zbir, key=zbir.get, reverse=True), zbir


def rang_bm25(indeks, upit, porodice, dubina=DUBINA, **parametri):
    """Postojeci rank_bm25 vec obradjuje upit kao u pretrazi stihova."""
    return po_porodici(indeks.rank_bm25(upit, **parametri), porodice, dubina)


@dataclass
class RangListe:
    """Svaki recnik cuva redosled porodica i ID najbolje verzije u toj listi."""

    bm25: dict
    sbert: dict

    @classmethod
    def iz_rezultata(cls, bm25, sbert, porodice):
        def lista(rezultati):
            prva_verzija = {}
            for i, _ in rezultati:
                prva_verzija.setdefault(porodice.get(i, i), i)
            return prva_verzija

        return cls(lista(bm25), lista(sbert))

    def spoji(self, k=RRF_K):
        return rrf([self.bm25, self.sbert], k)

    def predstavnik(self, porodica):
        # Ako obe liste sadrze pesmu, prikazi verziju sa pogodjenim recima.
        return self.bm25.get(porodica, self.sbert.get(porodica))
