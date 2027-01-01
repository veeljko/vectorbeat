import unittest
from itertools import product

from mrvectorbeat.suggestion.markovljev_lanac import MarkovljevLanac
from mrvectorbeat.search.ranking import hit_rate, mrr


class MarkovljevLanacTests(unittest.TestCase):
    def test_poslednja_rec_odredjuje_predlog(self):
        zivotinje = {"pas": "laje", "mačka": "mjauče", "krava": "muče", "ovca": "bleji"}
        primeri = []
        for prva, druga, vreme, kako in product(
            zivotinje, zivotinje, ["danas", "juče", "sutra"], ["glasno", "tiho"]
        ):
            primeri.append([prva, "pa", druga, vreme, kako, zivotinje[prva]])

        model = MarkovljevLanac(primeri)
        for kako in ("glasno", "tiho"):
            self.assertEqual(model.prelazi[kako], dict.fromkeys(zivotinje.values(), 12))
            self.assertEqual(model.predlozi(kako), list(zivotinje.values()))
        # U primeru sa recenicama ocenjuje se samo poslednja rec.
        rezultat = model.izmeri([r[-2:] for r in primeri])
        self.assertEqual(rezultat["hit-rate@1"], 0.25)
        self.assertEqual(rezultat["hit-rate@3"], 0.75)

    def test_ponavljanja_granice_i_nepoznata_pesma(self):
        model = MarkovljevLanac([[], ["a", "b"], ["a", "a", "c"], ["a", "c"], ["d"]])
        self.assertEqual(model.prelazi, {"a": {"b": 1, "a": 1, "c": 2}})
        self.assertEqual(model.predlozi("a", 2), ["c", "b"])
        self.assertEqual(model.predlozi("d"), [])
        self.assertEqual(model.izmeri([["a", "c"], ["x", "a"]])["MRR"], 0.5)

    def test_dopuna_najcescim_ciljevima_bez_ponavljanja(self):
        model = MarkovljevLanac([["a", "b"], ["c", "a"], ["d", "a"],
                                 ["x", "e"], ["x", "e"], ["x", "f"]])
        self.assertEqual(model.predlozi("a", 3), ["b", "e", "f"])
        self.assertEqual(model.predlozi("nepoznata", 3), ["a", "e", "b"])


class MerenjeTests(unittest.TestCase):
    def test_prvi_treci_i_promasaj(self):
        liste = [["a", "b", "c"], ["c", "a", "b"], ["b", "c", "d"]]
        ciljevi = ["a", "b", "a"]
        self.assertAlmostEqual(hit_rate(liste, ciljevi, 1), 1 / 3)
        self.assertAlmostEqual(hit_rate(liste, ciljevi, 3), 2 / 3)
        self.assertAlmostEqual(mrr(liste, ciljevi), 4 / 9)

    def test_mrr_za_pretragu_i_dalje_koristi_ocene(self):
        self.assertEqual(mrr({"q": ["a", "b"], "r": []}, {"q": {"a": 0, "b": 2}}), 0.25)

    def test_prazni_i_neispravni_ulazi(self):
        self.assertEqual(hit_rate([], [], 1), 0)
        self.assertEqual(mrr([], []), 0)
        self.assertEqual(mrr([[], ["a", "a"]], ["a", "a"]), 0.5)
        with self.assertRaises(ValueError):
            hit_rate([], [], 0)
        with self.assertRaises(ValueError):
            hit_rate([["a"]], [], 1)
        with self.assertRaises(ValueError):
            mrr([], ["a"])


if __name__ == "__main__":
    unittest.main()
