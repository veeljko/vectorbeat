import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import streamlit as st
import torch
from streamlit.testing.v1 import AppTest

from mrvectorbeat import pipeline
from mrvectorbeat.suggestion.autoplay import izmeri, podeli
from mrvectorbeat.suggestion.transformer import MiniTransformer


class AutoplayTests(unittest.TestCase):
    def test_sesije_redosled_i_poslednji_validan_prelaz_po_korisniku(self):
        redovi = [
            ("u", "b", "10:01"), ("v", "x", "10:00"), ("u", "a", "10:00"),
            ("u", "c", "10:01"), ("v", "y", "10:02"), ("u", "c", "11:01"),
            ("u", "d", "12:01"), ("u", "e", "13:02"), ("u", "f", "13:05"),
            ("u", "g", "15:00"), ("w", "a", "10:00"), ("w", "a", "10:01"),
        ]
        df = pd.DataFrame(redovi, columns=["korisnik", "track_id", "vreme"])
        df["vreme"] = "2019-03-01 " + df["vreme"]
        pesme, (x, y), (xt, yt) = podeli(df, prozor=2)
        self.assertEqual(pesme, list("abcdefgxy"))
        self.assertEqual(x.tolist(), [[0, 1], [1, 2], [2, 3]])
        self.assertEqual(y.tolist(), [2, 3, 4])
        self.assertEqual(xt.tolist(), [[0, 5], [0, 8]])
        self.assertEqual(yt.tolist(), [6, 9])

    def test_paznja_ne_vidi_buducnost_ni_pad(self):
        model = MiniTransformer(24, 4)
        x = torch.tensor([[0, 0, 1, 2], [0, 0, 1, 3], [0, 0, 0, 4]])
        prikazi, tezine = model.paznja(x)
        self.assertTrue(torch.isfinite(tezine).all())
        self.assertEqual(tezine.triu(1).count_nonzero(), 0)
        self.assertEqual(tezine[:, :, :2].count_nonzero(), 0)
        torch.testing.assert_close(tezine.sum(-1), (x != 0).float())
        torch.testing.assert_close(prikazi[0, 2], prikazi[1, 2])
        ocene = model(x)
        self.assertEqual(ocene.shape, (3, 24))
        ocene.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertEqual(model.pesme.grad[0].count_nonzero(), 0)
        for red, lista in zip(x, model.predlozi(x, 20)):
            self.assertEqual(len(set(lista)), 20)
            self.assertNotIn(0, lista)
            self.assertNotIn(red[-1].item(), lista)

    def test_deset_mesta_i_promasaj(self):
        lista = list(range(1, 11))
        rezultat = izmeri([lista] * 4, [1, 5, 10, 11])
        self.assertEqual(rezultat["hit@1"], 0.25)
        self.assertEqual(rezultat["hit@5"], 0.5)
        self.assertEqual(rezultat["hit@10"], 0.75)
        self.assertAlmostEqual(rezultat["MRR"], (1 + 1/5 + 1/10) / 4)

    def test_obuka_cuvanje_i_aplikacija(self):
        ids = [f"p{i:02d}" for i in range(24)]
        df = pd.DataFrame({"track_id": ids, "korisnik": "u",
                           "vreme": pd.date_range("2019-01-01", periods=24, freq="min")})
        with TemporaryDirectory() as tmp:
            csv = Path(tmp) / "istorija.csv"
            df.to_csv(csv, index=False)
            with patch.object(pipeline, "ISTORIJA_PATH", csv), \
                    patch.object(pipeline, "AUTOPLAY_PATH", Path(tmp) / "autoplay.pkl"):
                pipeline.napravi_autoplay()
                a = pipeline.ucitaj_autoplay()
        self.assertEqual((a["obuka"], a["test"]), (22, 1))
        self.assertEqual(sum(c.total() for c in a["markov"].prelazi.values()), 22)
        self.assertNotIn(24, a["markov"].najcesce)
        self.assertNotIn(23, a["markov"].prelazi)
        self.assertFalse(a["transformer"].training)

        katalog = pd.DataFrame({"track_id": ids + ["van"], "track_name": ids + ["Van istorije"],
                                "track_artist": "Izvođač", "godina": 2019,
                                "playlist_genre": "pop", "tempo": 100})
        st.cache_data.clear()
        st.cache_resource.clear()
        self.addCleanup(st.cache_data.clear)
        self.addCleanup(st.cache_resource.clear)
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
        app.session_state["strana"] = "Autoplay"
        with patch.object(pipeline, "ucitaj_autoplay", return_value=a) as ucitaj, \
                patch.object(pipeline, "ucitaj_katalog", return_value=katalog), \
                patch.object(pipeline, "napravi_autoplay", side_effect=AssertionError("Obuka")), \
                patch.object(pipeline, "ucitaj_indeks", side_effect=AssertionError("Indeks")):
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual([t.label for t in app.tabs], ["Predviđanje", "Merenje"])
            self.assertEqual(len(app.selectbox(key="autoplay_pesma").options), 24)
            app.selectbox(key="autoplay_pesma").select(24)
            klizac = app.slider(key="autoplay_k")
            self.assertEqual((klizac.min, klizac.max), (5, 20))
            with patch.object(a["transformer"], "predlozi", wraps=a["transformer"].predlozi) as poziv:
                klizac.set_value(20).run()
                self.assertFalse(app.exception)
                poziv.assert_called_once_with([[0] * 9 + [24]], 20)
            kartice = [m.value for m in app.markdown if "class='kartica'" in m.value]
            self.assertEqual(len(kartice), 40)
            self.assertFalse(any("p23" in k for k in kartice))
            app.session_state["autoplay_kartica"] = "Merenje"
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.dataframe[0].value.set_index("Model").to_dict("index"), a["metrike"])
            ucitaj.assert_called_once()
