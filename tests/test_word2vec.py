import io
import pickle
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from mrvectorbeat import pipeline
from mrvectorbeat.word2vec import semantika
from mrvectorbeat.word2vec.word2vec import Word2Vec, _uzorak_parova


class Word2VecTests(unittest.TestCase):
    def test_ucitavanje_stare_putanje_klase_iz_sacuvanog_modela(self):
        stara_klasa = b"cmrvectorbeat.search.semantika\nSemantickaPretraga\n."
        ucitana = pipeline._Word2VecUnpickler(io.BytesIO(stara_klasa)).load()
        self.assertIs(ucitana, semantika.SemantickaPretraga)
        obican = pickle.dumps({"verzija": 3})
        self.assertEqual(pipeline._Word2VecUnpickler(io.BytesIO(obican)).load(), {"verzija": 3})

    def test_vocabulary_threshold_does_not_move_tokens_or_join_songs(self):
        tokeni = [["night", "rare", "moon"], ["moon", "night"]]
        tokeni += [["night"], ["moon"], ["rare"]] * 8
        with patch.object(semantika, "Word2Vec", wraps=Word2Vec) as konstruktor:
            pretraga = semantika.pripremi_pretragu(tokeni, range(len(tokeni)), {})
        predati_tokeni = konstruktor.call_args.args[0]
        self.assertEqual(predati_tokeni, [[rec for rec in tekst if rec != "rare"] for tekst in tokeni])
        self.assertEqual(set(pretraga.recnik), {"night", "moon"})
        self.assertIsNone(pretraga.vektor_teksta(["rare"]))

        indeksi = [np.array([pretraga.recnik.get(rec, -1) for rec in tekst]) for tekst in tokeni]
        rng = np.random.default_rng(42)
        parovi = _uzorak_parova(indeksi, prozor=1, rng=rng, maks_parova=10)
        self.assertEqual({tuple(par) for par in parovi}, {(0, 1), (1, 0)})
        self.assertEqual(len(parovi), 2)
        self.assertEqual(len(_uzorak_parova(indeksi, prozor=1, rng=rng, maks_parova=1)), 1)

    def test_rank_keeps_best_recording_and_fills_remaining_results(self):
        def postavi_vektore(model, **_):
            model.W_centar[:] = 0
            model.W_centar[:, :2] = [[1, 0], [1, 1], [1, -1]]

        with patch.object(Word2Vec, "treniraj", autospec=True, side_effect=postavi_vektore) as treniraj:
            model = semantika.pripremi_pretragu(
                [["happy"] * 10, ["happy"] * 10, ["song"] * 10, ["dance"] * 10],
                [55, 61, 66, 80], {55: "happy", 61: "happy"},
            )

        treniraj.assert_called_once()
        self.assertEqual([katalog_id for katalog_id, _ in model.trazi(["happy"], k=3)], [55, 66, 80])
        self.assertGreater(model.vektor_teksta(["happy", "song"])[1], 0.5)

    def test_preparation_reuses_token_artifact_and_saves_song_families(self):
        katalog = pd.DataFrame({
            "katalog_id": [4, 9], "track_id": ["a", "b"],
            "track_name": ['Happy - From "Despicable Me 2"', "Happy - Live at Webster Hall"],
            "track_artist": ["Pharrell Williams"] * 2,
        })
        tokeni = katalog[["katalog_id", "track_id"]].copy()
        tokeni["tokens"] = [["happy", "dance"] * 10] * 2
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.multiple(pipeline, KATALOG_PATH=root / "katalog.parquet",
                                TOKENI_PATH=root / "tokeni.parquet", SEMANTIKA_PATH=root / "word2vec.pkl"), \
                    patch.object(pipeline, "napravi_tokene", side_effect=AssertionError("Ponovna obrada tokena")):
                katalog.to_parquet(pipeline.KATALOG_PATH)
                tokeni.to_parquet(pipeline.TOKENI_PATH)
                pipeline.napravi_semantiku()
                with patch.object(Word2Vec, "treniraj", side_effect=AssertionError("Ponovna obuka")):
                    model = pipeline.napravi_semantiku()
                self.assertEqual(len(model.trazi(["happy"], k=10)), 1)
                self.assertEqual(pipeline.ucitaj_semantiku().najslicnije("happy")[0][0], "dance")


class Word2VecAppTests(unittest.TestCase):
    def test_unloaded_model_shows_message_and_is_not_cached(self):
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        model = semantika.pripremi_pretragu([["happy", "dance"] * 10], [4], {})
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        app.session_state["strana"] = "Po smislu"

        with patch.object(pipeline, "ucitaj_semantiku", side_effect=[None, None, model]) as load:
            app.run()
            app.text_input(key="smisao_upit").set_value("happy").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("Ponovo pokreni Streamlit" in info.value for info in app.info))

            app.text_input(key="smisao_upit").set_value("qzxqzx").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("Nijedna reč iz upita" in info.value for info in app.info))
            self.assertEqual(load.call_count, 3)


if __name__ == "__main__":
    unittest.main()
