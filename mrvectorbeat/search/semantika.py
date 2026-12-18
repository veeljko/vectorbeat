"""Povezuje Word2Vec sa tokenima i porodicama pesama iz kataloga."""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from mrvectorbeat.word2vec.word2vec import Word2Vec


MIN_POJAVLJIVANJA = 10
PROZOR = 4
MAKS_PAROVA = 4_000_000
VELICINA_GRUPE = 512
TEZINA_CESTIH_RECI = 0.001
SEED = 42


@dataclass
class SemantickaPretraga:
    model: Word2Vec
    tezine_reci: np.ndarray
    katalog_ids: tuple[int, ...]
    vektori_pesama: np.ndarray
    porodice: dict[int, str]
    broj_parova: int

    @property
    def recnik(self) -> dict[str, int]:
        return self.model.recnik

    def najslicnije(self, rec: str, k: int = 5) -> list[tuple[str, float]]:
        return self.model.najslicnije(rec, k)

    def vektor_teksta(self, tokeni: Iterable[str]) -> np.ndarray | None:
        return self.model.vektor_teksta(tokeni, tezine=self.tezine_reci)

    def trazi(self, upit: str | Iterable[str], k: int = 5) -> list[tuple[int, float]]:
        """Vrati ID i kosinusnu slicnost najbolje verzije iz svake porodice."""
        if k <= 0:
            return []
        rezultati = []
        prikazane = set()
        for i, slicnost in self.model.rangiraj(upit, tezine=self.tezine_reci, vektori=self.vektori_pesama):
            katalog_id = self.katalog_ids[i]
            porodica = self.porodice.get(katalog_id, katalog_id)
            if porodica in prikazane:
                continue
            prikazane.add(porodica)
            rezultati.append((katalog_id, slicnost))
            if len(rezultati) == k:
                break
        return rezultati


def pripremi_pretragu(tokeni: Sequence[Sequence[str]], katalog_ids: Iterable[int],
                      porodice: dict[int, str]) -> SemantickaPretraga:
    """Iz postojecih tokena izdvoji recnik i obuci model za pretragu po smislu."""
    katalog_ids = tuple(katalog_ids)
    if len(katalog_ids) != len(tokeni):
        raise ValueError("Svaka lista tokena mora imati ID pesme.")

    brojanja = Counter(rec for tekst in tokeni for rec in tekst)
    dovoljno_ceste = {rec for rec, broj in brojanja.items() if broj >= MIN_POJAVLJIVANJA}
    filtrirani = [[rec for rec in tekst if rec in dovoljno_ceste] for tekst in tokeni]
    model = Word2Vec(filtrirani, prozor=PROZOR, seed=SEED)

    pozicije = [np.fromiter((model.recnik.get(rec, -1) for rec in tekst), dtype=np.int32)
                for tekst in tokeni]
    model.treniraj(maks_parova=MAKS_PAROVA, velicina_grupe=VELICINA_GRUPE,
                   indeksi_za_parove=pozicije, rng=np.random.default_rng(SEED))

    frekvencije = np.array([brojanja[rec] for rec in model.indeks_u_rec])
    verovatnoce = frekvencije / (sum(brojanja.values()) or 1)
    tezine = TEZINA_CESTIH_RECI / (TEZINA_CESTIH_RECI + verovatnoce)
    pozicije_pesama, vektori = model.vektori_dokumenata(tezine=tezine)
    ids_sa_vektorima = tuple(katalog_ids[i] for i in pozicije_pesama)
    return SemantickaPretraga(model, tezine, ids_sa_vektorima, vektori, porodice, model.broj_parova)
