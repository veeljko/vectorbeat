"""SBERT pretraga tekstova i spajanje rangiranih lista pomocu RRF-a."""

from collections.abc import Hashable, Iterable, Mapping
from functools import cached_property

import faiss
import numpy as np

from .ivf import IVF, _najblizi_numpy


def rrf(liste: Iterable[Iterable[Hashable]], k: int = 60) -> tuple[list, dict]:
    """Saberi 1 / (k + mesto) za svaki ID i vrati poredak i zbir po ID-u."""
    if k < 0:
        raise ValueError("RRF konstanta k mora biti nenegativna.")
    zbir = {}
    for lista in liste:
        for mesto, doc_id in enumerate(lista, start=1):
            zbir[doc_id] = zbir.get(doc_id, 0.0) + 1 / (k + mesto)
    return sorted(zbir, key=zbir.get, reverse=True), zbir


class SBERT:
    """Kodira tekstove jednom. ID je kljuc recnika ili redni broj u listi."""

    def __init__(self, recenice: Iterable[str] | Mapping[Hashable, str] = (),
                 uredjaj: str | None = None, *, model=None):
        if isinstance(recenice, str):
            recenice = [recenice]
        if isinstance(recenice, Mapping):
            self.document_ids = list(recenice)
            tekstovi = list(recenice.values())
        else:
            tekstovi = list(recenice)
            self.document_ids = list(range(len(tekstovi)))

        if model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            if uredjaj is None:
                uredjaj = "cuda" if torch.cuda.is_available() else "cpu"
            model = SentenceTransformer("all-MiniLM-L6-v2", device=uredjaj)
        self.model = model
        self.vektori = self.encode(tekstovi)
        self.ivf: IVF | None = None

    def encode(self, recenice: str | Iterable[str]) -> np.ndarray:
        """Vrati matricu normalizovanih vektora, jedan red po tekstu."""
        tekstovi = [recenice] if isinstance(recenice, str) else list(recenice)
        if not tekstovi:
            return np.empty((0, self.model.get_embedding_dimension()), dtype=np.float32)
        vektori = self.model.encode(tekstovi, normalize_embeddings=True)
        return np.ascontiguousarray(vektori, dtype=np.float32)

    def slicnost(self, a: str, b: str) -> float:
        """Kosinusna slicnost dva teksta je skalarni proizvod jedinicnih vektora."""
        prvi, drugi = self.encode([a, b])
        # Zaokruzivanje float32 moze dati npr. 1.0000002 za isti tekst.
        return float(np.clip(prvi @ drugi, -1, 1))

    def trazi_sbert(self, upit: str, k: int = 5) -> list[tuple[Hashable, float]]:
        """Grubom silom nadji do k parova (ID dokumenta, kosinusna slicnost)."""
        if k <= 0 or not self.document_ids:
            return []
        vektor = self.encode(upit)[0]
        pozicije, ocene = _najblizi_numpy(self.vektori, vektor, k)
        return [(self.document_ids[i], float(ocena)) for i, ocena in zip(pozicije, ocene)]

    @cached_property
    def indeks(self) -> faiss.IndexFlatIP:
        """Tacan FAISS indeks se pravi samo pri prvom rangiranju."""
        indeks = faiss.IndexFlatIP(self.vektori.shape[1])
        indeks.add(self.vektori)
        return indeks

    def napravi_ivf(self, nlist: int | None = None) -> IVF:
        """Grupisi vec kodirane tekstove za pribliznu pretragu."""
        self.ivf = IVF(self.vektori, nlist)
        return self.ivf

    def rang_sbert(self, upit: str, dubina: int = 100,
                   nprobe: int | None = None) -> list[Hashable]:
        """Vrati ID-eve za RRF. Bez nprobe koristi tacnu FAISS pretragu."""
        if dubina <= 0 or not self.document_ids:
            return []
        vektor = self.encode(upit)[0]
        if nprobe is None:
            _, redovi = self.indeks.search(vektor[None], min(dubina, len(self.document_ids)))
            pozicije = redovi[0]
        else:
            ivf = self.ivf or self.napravi_ivf()
            pozicije = ivf.trazi(vektor, k=dubina, nprobe=nprobe)
        return [self.document_ids[i] for i in pozicije]

    def hibridna_pretraga(self, upit: str, bm25, k: int = 10, dubina: int = 100,
                          nprobe: int | None = None) -> list[tuple[Hashable, float]]:
        """Spoji rangove postojeceg BM25 indeksa i SBERT-a po istom katalog_id."""
        if k <= 0 or dubina <= 0:
            return []
        rang_bm25 = [doc_id for doc_id, _ in bm25.rank_bm25(upit)[:dubina]]
        rang_sbert = self.rang_sbert(upit, dubina, nprobe)
        poredak, zbir = rrf([rang_bm25, rang_sbert])
        return [(doc_id, zbir[doc_id]) for doc_id in poredak[:k]]
