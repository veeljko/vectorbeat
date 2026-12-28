from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from mrvectorbeat import pipeline
from mrvectorbeat.search.sbert import SBERT
from mrvectorbeat.search.sbert.hibrid import RangListe, rang_bm25
from mrvectorbeat.search.sbert.merenje import izmeri
from mrvectorbeat.search.sbert.faiss import napravi_faiss, trazi_faiss


class HibridTests(unittest.TestCase):
    def test_faiss_dopunjava_listu_i_razresava_iste_ocene(self):
        baza = np.array([[1, 0]] * 10 + [[0, 1], [-1, 0]], dtype=np.float32)
        ids = list(range(20, 32))
        porodice = {i: "ista" for i in ids[:10]}
        rezultati = trazi_faiss(napravi_faiss(baza), [1, 0], ids, porodice, 3)
        self.assertEqual(rezultati, [(20, 1), (30, 0), (31, -1)])

    def test_rrf_spaja_verzije_po_mestu_i_radi_bez_bm25(self):
        porodice = {7: "a", 9: "a", 10: "b", 42: "c"}
        indeks = Mock()
        indeks.rank_bm25.return_value = [(7, 900), (9, 800), (10, 700)]
        reci = rang_bm25(indeks, "Don't STOP", porodice, 2)
        self.assertEqual(reci, [(7, 900), (10, 700)])
        smisao = [(42, .95), (9, .73)]
        liste = RangListe.iz_rezultata(reci, smisao, porodice)
        rang, poeni = liste.spoji(1)
        self.assertEqual(rang, ["a", "c", "b"])
        self.assertAlmostEqual(poeni["a"], 1 / 2 + 1 / 3)
        self.assertEqual(liste.predstavnik("a"), 7)
        self.assertEqual(RangListe.iz_rezultata([], smisao, porodice).spoji()[0], ["c", "a"])

    def test_priprema_cuva_originalne_stihove_kao_vektore_bez_ponavljanja(self):
        katalog = pd.DataFrame({"katalog_id": [4, 7, 12], "lyrics": ["Don't!", "Sun", "Don't!"],
                                "track_name": ["A", "B", "A - Live"], "track_artist": "Singer"})
        with TemporaryDirectory() as d, patch.object(pipeline, "SBERT_PATH", Path(d) / "s.pkl"), \
                patch.object(pipeline, "ucitaj_katalog", return_value=katalog), \
                patch.object(SBERT, "model", Mock()) as model:
            model.get_embedding_dimension.return_value = 2
            model.encode.return_value = np.eye(2, dtype=np.float32)
            pipeline.napravi_sbert()
            pipeline.napravi_sbert()
            model.encode.assert_called_once_with(["Don't!", "Sun"], normalize_embeddings=True)
            with patch("mrvectorbeat.search.sbert.sbert.napravi_faiss", side_effect=AssertionError):
                ucitan = pipeline.ucitaj_sbert()
                self.assertEqual(ucitan.indeks.ntotal, 3)
                self.assertEqual(ucitan.document_ids, [4, 7, 12])
                self.assertEqual(ucitan.porodice[4], ucitan.porodice[12])
                np.testing.assert_array_equal(ucitan.vektori, [[1, 0], [0, 1], [1, 0]])

    def test_merenje_grupise_tipfelere_i_koristi_ocene_porodica(self):
        katalog = pd.DataFrame({"katalog_id": [7, 9, 10], "track_id": ["a", "b", "c"]})
        qrels = pd.DataFrame([
            ("poznata_stavka", "sun", "a", 2, 0), ("poznata_stavka", "sunn", "b", 2, 1),
            ("tema", "day", "a", 1, 0), ("tema", "day", "b", 2, 0),
        ], columns=["skup", "upit", "track_id", "ocena", "tipfeler"])
        evaluacija = {"bm25_selected": {"k1": 1.5, "b": .75},
                      "queries": [dict(q, rankings={"bm25": [9, 7]}) for q in qrels.to_dict("records")]}
        baza = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
        indeks = napravi_faiss(baza)
        sbert = SBERT.iz_indeksa(indeks, [7, 9, 10])
        sbert.model = Mock()
        sbert.model.encode.return_value = np.array([[1, 0]] * 3)
        w2v = Mock(vektori_pesama=baza, katalog_ids=[7, 9, 10], porodice={7: "x", 9: "x", 10: "y"})
        w2v.vektor_upita.return_value = baza[0]
        tabele = izmeri(katalog, qrels, evaluacija, sbert, w2v, indeks)
        tabela = tabele["metrike"]
        self.assertEqual(tabela["Upita"].tolist(), [2, 2, 2, 1, 1, 1])
        self.assertTrue((tabela["P@10"] == .1).all())
        self.assertTrue((tabela["MRR"] == 1).all())
        self.assertTrue((tabela["nDCG@10"] == 1).all())
        self.assertEqual(tabele["provera"]["Isti top 10"].tolist(), [3, 3])


class HibridAppTests(unittest.TestCase):
    def test_klizac_ne_pokrece_pretrage_i_ne_menja_merenje(self):
        st.cache_data.clear()
        st.cache_resource.clear()
        self.addCleanup(st.cache_data.clear)
        self.addCleanup(st.cache_resource.clear)
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15)
        app.session_state["strana"] = "Po smislu"
        app.session_state["smisao_kartica"] = "Hibridna pretraga"
        katalog = pd.DataFrame({"katalog_id": [3, 8], "track_name": ["Sun", "Night"],
                                "track_artist": "Singer", "godina": 2000, "tempo": 100,
                                "playlist_genre": "rock"})
        tabele = {"bm25": {"k1": 1.5, "b": .75},
                  "metrike": pd.DataFrame({"Model": ["RRF (k = 60)"]}),
                  "provera": pd.DataFrame({"Upita": [2]})}
        with patch.object(pipeline, "ucitaj_semantiku", side_effect=AssertionError("Word2Vec")), \
                patch.object(pipeline, "ucitaj_katalog", return_value=katalog), \
                patch.object(pipeline, "ucitaj_hibrid_evaluaciju", return_value=tabele), \
                patch.object(pipeline, "ucitaj_indeks") as indeks, \
                patch.object(pipeline, "ucitaj_sbert") as sbert:
            indeks.return_value.rank_bm25.return_value = [(3, 2)]
            sbert.return_value.porodice = {3: "x", 8: "y"}
            sbert.return_value.trazi_faiss.return_value = [(8, .9), (3, .6)]
            app.run()
            self.assertEqual([t.label for t in app.tabs],
                             ["Word2Vec", "SBERT", "Hibridna pretraga", "Merenje"])
            app.text_input(key="smisao_upit").set_value("Don't STOP!").run()
            self.assertFalse(app.exception)
            slider = app.slider(key="smisao_k")
            self.assertEqual((slider.min, slider.max, slider.value), (1, 100, 60))
            slider.set_value(1).run()
            self.assertFalse(app.exception)
            self.assertTrue(any("BM25 #1 · SBERT #2" in c.value for c in app.caption))
            self.assertTrue(any("BM25 — · SBERT #1" in c.value for c in app.caption))
            self.assertEqual(sbert.return_value.trazi_faiss.call_count, 1)
            self.assertEqual(sbert.return_value.trazi_faiss.call_args.args[0], "Don't STOP!")
            indeks.return_value.rank_bm25.assert_called_once_with("Don't STOP!", k1=1.5, b=.75)
            app.session_state["smisao_kartica"] = "Merenje"
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.dataframe[0].value["Model"].iloc[0], "RRF (k = 60)")
