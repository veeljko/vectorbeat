"""Priprema tabela za karticu Merenje. Aplikacija ih samo cita."""

from time import perf_counter

import numpy as np
import pandas as pd

from mrvectorbeat.search.ranking import mrr, ndcg_at_k, precision_at_k
from mrvectorbeat.search.ranking.evaluation import metric_grades, prepare_queries
from mrvectorbeat.search.sbert.faiss import po_porodici, trazi_faiss
from .hibrid import DUBINA, RRF_K, RangListe
from .ivf import _najblizi_numpy


def _proveri_pretragu(naziv, indeks, baza, ids, porodice, upiti):
    """Meri samo pretragu istih vektora pojedinacno, bez obrade teksta."""
    baza = np.ascontiguousarray(baza, dtype=np.float32)

    def numpy_pretraga(upit):
        redovi, ocene = _najblizi_numpy(baza, upit, len(baza))
        return po_porodici(((ids[i], skor) for i, skor in zip(redovi, ocene)), porodice, 10)

    pocetak = perf_counter()
    tacni = [numpy_pretraga(v) for v in upiti]
    vreme_numpy = perf_counter() - pocetak
    pocetak = perf_counter()
    nadjeni = [trazi_faiss(indeks, v, ids, porodice, 10) for v in upiti]
    vreme_faiss = perf_counter() - pocetak
    isti = sum({i for i, _ in a} == {i for i, _ in b} for a, b in zip(tacni, nadjeni))
    broj = len(upiti)
    return {"Model": naziv, "Upita": broj, "Isti top 10": isti,
            "NumPy (ms/upit)": vreme_numpy * 1000 / broj if broj else None,
            "FAISS (ms/upit)": vreme_faiss * 1000 / broj if broj else None}


def izmeri(katalog, qrels, evaluacija, sbert, word2vec, indeks_w2v):
    porodice = word2vec.porodice
    katalog = katalog.assign(porodica=katalog["katalog_id"].map(porodice))
    upiti = prepare_queries(qrels, katalog)
    # Evaluacija iz prvog dela vec sadrzi pune BM25 liste za odabrane k1 i b.
    bm25 = {(q["skup"], q["upit"], q["tipfeler"]): q["rankings"]["bm25"]
            for q in evaluacija["queries"]}
    vektori = sbert.encode([q["upit"] for q in upiti])
    for q, vektor in zip(upiti, vektori):
        redovi = bm25[q["skup"], q["upit"], q["tipfeler"]]
        reci = po_porodici(((i, 0) for i in redovi), porodice, DUBINA)
        smisao = trazi_faiss(sbert.indeks, vektor, sbert.document_ids, porodice, DUBINA)
        liste = RangListe.iz_rezultata(reci, smisao, porodice)
        poredak, _ = liste.spoji(RRF_K)
        q["liste"] = {"BM25": list(liste.bm25), "SBERT": list(liste.sbert),
                      f"RRF (k = {RRF_K})": poredak}

    rezultati = []
    for skup in ("poznata_stavka", "tema"):
        grupa = [q for q in upiti if q["skup"] == skup]
        if not grupa:
            continue
        ocene = {q["query_id"]: metric_grades(q) for q in grupa}
        for model in grupa[0]["liste"]:
            rang = {q["query_id"]: q["liste"][model] for q in grupa}
            rezultati.append({
                "Skup": skup, "Upita": len(grupa), "Model": model, "MRR": mrr(rang, ocene),
                "P@10": np.mean([precision_at_k(rang[i], ocene[i], 10) for i in rang]),
                "nDCG@10": np.mean([ndcg_at_k(rang[i], ocene[i], 10) for i in rang]),
            })

    w2v_upiti = [v for q in upiti if (v := word2vec.vektor_upita(q["upit"])) is not None]
    provera = [
        _proveri_pretragu("Word2Vec", indeks_w2v, word2vec.vektori_pesama,
                          word2vec.katalog_ids, porodice, np.asarray(w2v_upiti, dtype=np.float32)),
        _proveri_pretragu("SBERT", sbert.indeks, sbert.vektori,
                          sbert.document_ids, porodice, vektori),
    ]
    return {"metrike": pd.DataFrame(rezultati), "provera": pd.DataFrame(provera),
            "bm25": {p: evaluacija["bm25_selected"][p] for p in ("k1", "b")}}
