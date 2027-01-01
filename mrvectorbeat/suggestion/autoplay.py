"""Zajedničke sesije, podela i merenje modela za Autoplay."""

import numpy as np
import pandas as pd
import torch

from mrvectorbeat.suggestion.markovljev_lanac import MarkovljevLanac
from mrvectorbeat.search.ranking import hit_rate, mrr
from mrvectorbeat.suggestion.transformer import MiniTransformer, PAD, obuci


PROZOR = 10
EPOHE = 5
K_TEST = 10


def podeli(istorija: pd.DataFrame, prozor: int = PROZOR):
    """Vrati rečnik pesama i parove (konteksti, ciljevi) za obuku i test."""
    podaci = istorija[["korisnik", "track_id", "vreme"]].copy()
    podaci["vreme"] = pd.to_datetime(podaci["vreme"])
    if podaci.isna().any().any():
        raise ValueError("Svako slušanje mora imati korisnika, pesmu i vreme.")
    # Za jednaka vremena ostaje izvorni redosled iz CSV-a.
    podaci = podaci.sort_values(["korisnik", "vreme"]).reset_index(drop=True)
    brojevi, pesme = pd.factorize(podaci["track_id"], sort=True)
    podaci["pesma"] = brojevi + 1
    # Pauzu računamo pre spajanja ponavljanja, od poslednjeg stvarnog slušanja.
    nova = (podaci["korisnik"].ne(podaci["korisnik"].shift())
            | (podaci["vreme"].diff() > pd.Timedelta(hours=1)))
    podaci["sesija"] = nova.cumsum()
    podaci = podaci[nova | podaci["pesma"].ne(podaci["pesma"].shift())]

    # Svaki red je potencijalni cilj. Pomeranje unutar sesije nikad ne prelazi pauzu.
    grupe = podaci.groupby("sesija", sort=False)["pesma"]
    x = np.column_stack([grupe.shift(i, fill_value=PAD) for i in range(prozor, 0, -1)])
    validni = x[:, -1] != PAD  # Izostavlja i sve sesije dužine jedan.
    x = x[validni]
    y = podaci.loc[validni, "pesma"].to_numpy()
    test = ~podaci.loc[validni, "korisnik"].duplicated(keep="last").to_numpy()
    return pesme.tolist(), (x[~test], y[~test]), (x[test], y[test])


def izmeri(liste, ciljevi):
    """Oba modela ocenjujemo na prvih deset mesta, uključujući MRR."""
    if any(len(lista) != K_TEST for lista in liste):
        raise ValueError("Svaki test primer zahteva deset predloga.")
    rezultat = {f"hit@{k}": hit_rate(liste, ciljevi, k) for k in (1, 5, K_TEST)}
    rezultat["MRR"] = mrr(liste, ciljevi)
    return rezultat


def pripremi(istorija: pd.DataFrame, epohe: int = EPOHE) -> dict:
    pesme, (x, y), (x_test, y_test) = podeli(istorija)
    if not len(y) or not len(y_test):
        raise ValueError("Nema dovoljno prelaza za obuku i test.")
    print(f"Autoplay: {len(pesme)} pesama, obuka {len(y)}, test {len(y_test)}", flush=True)
    # Jedan prelaz po primeru, bez ponovnog brojanja preklopljenih prozora.
    markov = MarkovljevLanac(zip(x[:, -1].tolist(), y.tolist()))
    torch.manual_seed(0)
    transformer = MiniTransformer(len(pesme), PROZOR)
    if torch.cuda.is_available():
        transformer.cuda()
    gubici = obuci(transformer, x, y, epohe)
    transformer.cpu()

    ciljevi = y_test.tolist()
    markov_liste = [markov.predlozi(p, K_TEST) for p in x_test[:, -1].tolist()]
    transformer_liste = transformer.predlozi(x_test, K_TEST)
    return {
        "verzija": 2, "pesme": pesme, "markov": markov, "transformer": transformer,
        "obuka": len(y), "test": len(y_test), "gubici": gubici,
        "metrike": {
            "Markovljev lanac": izmeri(markov_liste, ciljevi),
            "Transformer": izmeri(transformer_liste, ciljevi),
        },
    }
