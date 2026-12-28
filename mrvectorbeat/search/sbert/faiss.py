"""Zajednicka tacna pretraga normalizovanih Word2Vec i SBERT vektora."""

from collections.abc import Iterable, Mapping

import faiss
import numpy as np


def napravi_faiss(vektori: np.ndarray) -> faiss.IndexFlatIP:
    indeks = faiss.IndexFlatIP(vektori.shape[1])
    indeks.add(np.ascontiguousarray(vektori, dtype=np.float32))
    return indeks


def po_porodici(rang: Iterable[tuple[int, float]], porodice: Mapping[int, str],
                k: int) -> list[tuple[int, float]]:
    """Zadrzi prvu verziju u poretku, pa tek onda primeni ogranicenje."""
    rezultat = []
    vidjene = set()
    for doc_id, skor in rang:
        if len(rezultat) >= k:
            break
        porodica = porodice.get(doc_id, doc_id)
        if porodica not in vidjene:
            vidjene.add(porodica)
            rezultat.append((doc_id, skor))
    return rezultat


def trazi_faiss(indeks, vektor, ids, porodice, k=10, *, parametri=None) -> list[tuple[int, float]]:
    """Prosiri pretragu ako prvih k redova ne daje dovoljno razlicitih pesama."""
    if k <= 0 or not indeks.ntotal:
        return []
    upit = np.asarray(vektor, dtype=np.float32).reshape(1, -1)
    broj = min(indeks.ntotal, 2 * k)
    while True:
        ocene, pozicije = indeks.search(upit, broj, params=parametri)
        # Kod jednakih kosinusa zadrzi redosled iz baze, kao u stabilnom NumPy sortiranju.
        red = np.lexsort((pozicije[0], -ocene[0]))
        rang = ((ids[pozicije[0, i]], float(ocene[0, i])) for i in red if pozicije[0, i] >= 0)
        rezultat = po_porodici(rang, porodice, k)
        if (broj == indeks.ntotal or pozicije[0, -1] < 0 or
                (len(rezultat) == k and rezultat[-1][1] > ocene[0, -1])):
            return rezultat
        broj = min(indeks.ntotal, 2 * broj)
