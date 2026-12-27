"""Semanticka pretraga i spajanje rangiranih lista.

Primer sa pripremljenim katalogom i BM25 indeksom:

    from mrvectorbeat import pipeline
    from mrvectorbeat.search.sbert import SBERT

    df = pipeline.ucitaj_katalog()
    sbert = SBERT(dict(zip(df["katalog_id"], df["lyrics"])))
    ivf = sbert.napravi_ivf(nlist=400)

    upit = "missing my love"
    rezultati = sbert.trazi_sbert(upit, k=5)
    rang = sbert.rang_sbert(upit, dubina=10, nprobe=16)
    spojeni = sbert.hibridna_pretraga(upit, pipeline.ucitaj_bm25(), k=5)
    merenja = ivf.izmeri(sbert.encode([upit, "summer nights"]), [1, 4, 16, 64])

IVF.trazi i trazi_numpy vracaju pozicije redova. Metode klase SBERT
prevode te pozicije u izvorne ID-eve dokumenata.
"""

from .ivf import IVF, trazi_numpy
from .sbert import SBERT, rrf

__all__ = ["SBERT", "IVF", "trazi_numpy", "rrf"]
