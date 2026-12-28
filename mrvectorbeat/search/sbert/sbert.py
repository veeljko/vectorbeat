"""SBERT pretraga tekstova i spajanje rangiranih lista pomocu RRF-a."""

from collections.abc import Hashable, Iterable, Mapping
from functools import cached_property

import faiss
import numpy as np

from mrvectorbeat.search.sbert.faiss import napravi_faiss, po_porodici, trazi_faiss
from .hibrid import DUBINA, RRF_K, RangListe, rang_bm25
from .ivf import IVF, _najblizi_numpy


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

        self.uredjaj = uredjaj
        if model is not None:
            self.model = model
        self.porodice = {}
        if tekstovi:
            self.vektori = self.encode(tekstovi)
        self.ivf: IVF | None = None

    @cached_property
    def model(self):
        import torch
        from sentence_transformers import SentenceTransformer

        uredjaj = self.uredjaj or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            return SentenceTransformer("all-MiniLM-L6-v2", device=uredjaj, local_files_only=True)
        except OSError:
            return SentenceTransformer("all-MiniLM-L6-v2", device=uredjaj)

    @classmethod
    def iz_indeksa(cls, indeks, ids, porodice=None):
        """Ucitaj sacuvan FlatIP bez ponovnog kodiranja ili dodavanja stihova."""
        if indeks.ntotal != len(ids):
            raise ValueError("Broj vektora u indeksu ne odgovara broju ID-eva.")
        pretraga = cls()
        pretraga.document_ids = ids
        pretraga.porodice = porodice or {}
        pretraga.indeks = indeks
        return pretraga

    @cached_property
    def vektori(self) -> np.ndarray:
        """Za ucitan indeks izdvoji matricu tek kada je zatraze NumPy ili IVF."""
        if not self.document_ids:
            return self.encode([])
        return self.indeks.reconstruct_n(0, self.indeks.ntotal)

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
        pozicije, ocene = _najblizi_numpy(self.vektori, vektor, len(self.document_ids))
        rang = ((self.document_ids[i], float(ocena)) for i, ocena in zip(pozicije, ocene))
        return po_porodici(rang, self.porodice, k)

    @cached_property
    def indeks(self) -> faiss.IndexFlatIP:
        return napravi_faiss(self.vektori)

    def trazi_faiss(self, upit, porodice=None, k=10, nprobe=None):
        """Pretrazi FlatIP ili, uz prosledjen nprobe, odgovarajuce IVF grupe."""
        if k <= 0 or not self.document_ids:
            return []
        if porodice is None:
            porodice = self.porodice
        vektor = self.encode(upit)[0]
        if nprobe is None:
            return trazi_faiss(self.indeks, vektor, self.document_ids, porodice, k)
        ivf = self.ivf or self.napravi_ivf()
        return trazi_faiss(ivf.indeks, vektor, self.document_ids, porodice, k,
                           parametri=ivf.parametri(nprobe))

    def napravi_ivf(self, nlist: int | None = None) -> IVF:
        """Grupisi vec kodirane tekstove za pribliznu pretragu."""
        self.ivf = IVF(self.vektori, nlist)
        return self.ivf

    def rang_sbert(self, upit: str, dubina: int = DUBINA,
                   nprobe: int | None = None) -> list[Hashable]:
        """Vrati ID-eve za RRF. Bez nprobe koristi tacnu FAISS pretragu."""
        return [i for i, _ in self.trazi_faiss(upit, k=dubina, nprobe=nprobe)]

    def hibridna_pretraga(self, upit: str, bm25, k: int = 10, dubina: int = DUBINA,
                          nprobe: int | None = None, *, porodice=None,
                          rrf_k=RRF_K) -> list[tuple[Hashable, float]]:
        """Spoji rangove po porodici, ili po ID-u za samostalne tekstove."""
        if k <= 0 or dubina <= 0:
            return []
        if porodice is None:
            porodice = self.porodice
        reci = rang_bm25(bm25, upit, porodice, dubina)
        smisao = self.trazi_faiss(upit, porodice, dubina, nprobe)
        liste = RangListe.iz_rezultata(reci, smisao, porodice)
        poredak, zbir = liste.spoji(rrf_k)
        return [(liste.predstavnik(p), zbir[p]) for p in poredak[:k]]
