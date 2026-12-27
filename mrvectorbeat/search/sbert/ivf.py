"""Pretraga vektora po kosinusnoj slicnosti i merenje odziva IVF indeksa."""

from collections.abc import Iterable
from time import perf_counter

import faiss
import numpy as np


def _najblizi_numpy(baza: np.ndarray, upit_vektor: np.ndarray,
                    k: int) -> tuple[np.ndarray, np.ndarray]:
    slicnosti = baza @ upit_vektor
    pozicije = np.argsort(-slicnosti, kind="stable")[:max(0, k)]
    return pozicije, np.clip(slicnosti[pozicije], -1, 1)


def trazi_numpy(baza: np.ndarray, upit_vektor: np.ndarray, k: int = 10) -> np.ndarray:
    """Za normalizovane vektore vrati pozicije k najslicnijih redova baze."""
    pozicije, _ = _najblizi_numpy(baza, upit_vektor, k)
    return pozicije


def _normalizuj(vektori: np.ndarray) -> np.ndarray:
    # FAISS normalizuje na mestu, pa radimo na kopiji.
    matrica = np.array(vektori, dtype=np.float32, order="C", copy=True)
    if matrica.ndim != 2 or not matrica.size:
        raise ValueError("Ocekivana je neprazna matrica vektora.")
    if not np.isfinite(matrica).all() or np.any(np.all(matrica == 0, axis=1)):
        raise ValueError("Vektori moraju biti konacni i razliciti od nule.")
    faiss.normalize_L2(matrica)
    return matrica


class IVF:
    """Jednom grupise redove baze, a pri svakom upitu bira najblize grupe."""

    def __init__(self, baza: np.ndarray, nlist: int | None = None):
        self.baza = _normalizuj(baza)
        broj, dimenzija = self.baza.shape
        if nlist is None:
            # FAISS preporucuje bar 39 primera po centru tokom obuke.
            nlist = min(400, max(1, broj // 39))
        if not isinstance(nlist, int) or isinstance(nlist, bool) or not 1 <= nlist <= broj:
            raise ValueError("nlist mora biti ceo broj od 1 do broja vektora.")
        self.nlist = nlist
        centri = faiss.IndexFlatIP(dimenzija)
        self.indeks = faiss.IndexIVFFlat(centri, dimenzija, nlist, faiss.METRIC_INNER_PRODUCT)
        if nlist == 1:
            # Svi redovi pripadaju istoj grupi i za najmanje baze.
            self.indeks.cp.min_points_per_centroid = 1
        self.indeks.train(self.baza)
        self.indeks.add(self.baza)

    def _parametri(self, nprobe: int) -> faiss.SearchParametersIVF:
        if (not isinstance(nprobe, int) or isinstance(nprobe, bool)
                or not 1 <= nprobe <= self.nlist):
            raise ValueError(f"nprobe mora biti ceo broj od 1 do {self.nlist}.")
        # Parametar pripada samo ovom upitu, cak i kada se indeks deli.
        return faiss.SearchParametersIVF(nprobe=nprobe)

    def _trazi(self, upit: np.ndarray, k: int, parametri: faiss.SearchParametersIVF) -> np.ndarray:
        _, pozicije = self.indeks.search(upit[None], k, params=parametri)
        # Ako u pregledanim grupama nema k rezultata, FAISS dopunjava sa -1.
        return pozicije[0][pozicije[0] >= 0]

    def trazi(self, upit_vektor: np.ndarray, k: int = 10, nprobe: int = 1) -> np.ndarray:
        """Vrati pozicije u bazi pretragom nprobe najblizih grupa."""
        parametri = self._parametri(nprobe)
        if k <= 0:
            return np.empty(0, dtype=np.int64)
        upit = _normalizuj(np.atleast_2d(upit_vektor))
        if upit.shape != (1, self.indeks.d):
            raise ValueError("Prosledi jedan vektor iste dimenzije kao vektori baze.")
        return self._trazi(upit[0], min(k, len(self.baza)), parametri)

    def izmeri(self, upiti: np.ndarray, nprobe_vrednosti: Iterable[int] | None = None,
               k: int = 10) -> list[tuple[int, float, float]]:
        """Za svaki nprobe vrati (nprobe, ms po upitu, prosecan odziv@k)."""
        upiti = _normalizuj(upiti)
        if upiti.shape[1] != self.indeks.d or k <= 0:
            raise ValueError("Upiti moraju imati dimenziju baze i k mora biti pozitivan.")
        if nprobe_vrednosti is None:
            nprobe_vrednosti = [n for n in (1, 4, 16, 64) if n <= self.nlist]
        k = min(k, len(self.baza))
        tacni = [set(trazi_numpy(self.baza, upit, k)) for upit in upiti]
        rezultati = []
        for nprobe in nprobe_vrednosti:
            parametri = self._parametri(nprobe)
            pocetak = perf_counter()
            nadjeni = [self._trazi(upit, k, parametri) for upit in upiti]
            ms = (perf_counter() - pocetak) * 1000 / len(upiti)
            odziv = sum(len(t.intersection(n)) / k for t, n in zip(tacni, nadjeni)) / len(upiti)
            rezultati.append((nprobe, ms, odziv))
        return rezultati
