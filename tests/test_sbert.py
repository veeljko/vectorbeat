import unittest
from unittest.mock import Mock

import numpy as np

from mrvectorbeat.search.sbert import IVF, SBERT, rrf, trazi_numpy


class ProbniModel:
    """Mali primer sa poznatim kosinusima, bez preuzimanja modela."""

    def get_embedding_dimension(self):
        return 2

    def encode(self, tekstovi, normalize_embeddings):
        vektori = {"sun": [2, 0], "day": [3, 4], "rain": [0, 1], "night": [-1, 0]}
        matrica = np.array([vektori[t] for t in tekstovi], dtype=np.float32)
        if normalize_embeddings:
            matrica /= np.linalg.norm(matrica, axis=1, keepdims=True)
        return matrica


class SBERTTests(unittest.TestCase):
    def setUp(self):
        self.sbert = SBERT({15: "night", 28: "day", 3: "rain"}, model=ProbniModel())

    def test_normalizacija_slicnost_i_rangiranje_po_id(self):
        s = self.sbert
        np.testing.assert_allclose(np.linalg.norm(s.vektori, axis=1), 1)
        self.assertAlmostEqual(s.slicnost("sun", "day"), 0.6)
        self.assertAlmostEqual(s.slicnost("sun", "night"), -1)
        self.assertEqual(s.encode("sun").shape, (1, 2))
        rezultati = s.trazi_sbert("sun", k=2)
        self.assertEqual([i for i, _ in rezultati], [28, 3])
        self.assertAlmostEqual(rezultati[0][1], 0.6)
        self.assertEqual(s.rang_sbert("sun"), [28, 3, 15])
        self.assertEqual(s.rang_sbert("sun", nprobe=1), [28, 3, 15])
        self.assertEqual(s.trazi_sbert("sun", k=0), [])

    def test_lista_i_prazan_korpus(self):
        s = SBERT(["rain", "day"], model=ProbniModel())
        self.assertEqual(s.rang_sbert("sun"), [1, 0])
        prazan = SBERT(model=ProbniModel())
        self.assertEqual(prazan.vektori.shape, (0, 2))
        self.assertEqual(prazan.trazi_sbert("sun"), [])
        self.assertEqual(prazan.rang_sbert("sun"), [])

    def test_rrf_sa_slajda_i_bm25_parovi(self):
        poredak, zbir = rrf(["ABCDE", "CFAEB"])
        self.assertEqual(poredak, list("ACBEFD"))
        self.assertAlmostEqual(zbir["A"], 1 / 61 + 1 / 63)
        self.assertAlmostEqual(zbir["D"], 1 / 64)
        bm25 = Mock()
        bm25.rank_bm25.return_value = [(3, 7.1), (15, 0.1)]
        rezultati = self.sbert.hibridna_pretraga("sun", bm25, k=1, dubina=2)
        self.assertEqual(rezultati, [(3, 1 / 61 + 1 / 62)])


class IVFTests(unittest.TestCase):
    def test_razliciti_nprobe_i_odziv(self):
        rng = np.random.default_rng(12)
        baza = rng.normal(size=(160, 8))
        upiti = rng.normal(size=(5, 8))
        original = baza.copy()
        ivf = IVF(baza, nlist=4)
        np.testing.assert_array_equal(baza, original)
        for upit in upiti:
            tacni = trazi_numpy(ivf.baza, upit / np.linalg.norm(upit))
            np.testing.assert_array_equal(ivf.trazi(upit, nprobe=4), tacni)
        merenja = ivf.izmeri(upiti, [1, 2, 4])
        self.assertEqual([n for n, _, _ in merenja], [1, 2, 4])
        self.assertTrue(all(ms >= 0 and 0 <= odziv <= 1 for _, ms, odziv in merenja))
        self.assertEqual(merenja[-1][2], 1.0)

    def test_manje_od_k_pogodaka_i_neispravni_parametri(self):
        baza = np.repeat([[1, 0], [-1, 0]], 40, axis=0)
        ivf = IVF(baza, nlist=2)
        self.assertEqual(set(ivf.trazi([1, 0], k=100, nprobe=1)), set(range(40)))
        self.assertEqual(len(ivf.trazi([1, 0], k=100, nprobe=2)), 80)
        for nprobe in (0, 3, 1.5):
            with self.assertRaises(ValueError):
                ivf.trazi([1, 0], nprobe=nprobe)
        for upit in ([0, 0], [1, 2, 3], [np.nan, 1]):
            with self.assertRaises(ValueError):
                ivf.trazi(upit)
        with self.assertRaises(ValueError):
            IVF(baza, nlist=81)
