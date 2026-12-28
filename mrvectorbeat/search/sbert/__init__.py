"""Semanticka pretraga i spajanje rangiranih lista.

Primer sa pripremljenim katalogom i BM25 indeksom:

    from mrvectorbeat import pipeline

    sbert = pipeline.ucitaj_sbert()
    upit = "missing my love"
    rezultati = sbert.trazi_faiss(upit, k=5)
    spojeni = sbert.hibridna_pretraga(upit, pipeline.ucitaj_bm25(), k=5)

    # Poseban ogled sa pribliznom pretragom, van aplikacije.
    ivf = sbert.napravi_ivf(nlist=400)
    rang = sbert.rang_sbert(upit, dubina=10, nprobe=16)
    merenja = ivf.izmeri(sbert.encode([upit, "summer nights"]), [1, 4, 16, 64])

IVF.trazi i trazi_numpy vracaju pozicije redova. Metode klase SBERT
prevode te pozicije u izvorne ID-eve dokumenata.
"""

from .ivf import IVF, trazi_numpy
from .hibrid import rrf
from .sbert import SBERT

__all__ = ["SBERT", "IVF", "trazi_numpy", "rrf"]
