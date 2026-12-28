"""Word2Vec (skip-gram) i kosinusna pretraga nad tokenizovanim tekstovima."""

from collections.abc import Iterable, Iterator, Sequence
from itertools import islice
from typing import TypeVar

import numpy as np

from mrvectorbeat.distance.distance import cosine_similarity


DIM = 50
PROZOR = 2
EPOHE = 2
ETA = 0.025
K_LAZNIH = 5
VELICINA_BLOKA = 100_000
_Token = TypeVar("_Token")


def _uzorak_parova(tekstovi: Sequence[np.ndarray], prozor: int,
                   rng: np.random.Generator, maks_parova: int | None) -> np.ndarray:
    if not tekstovi:
        return np.empty((0, 2), dtype=np.int32)

    tokeni = np.concatenate(tekstovi)
    duzine = [len(tekst) for tekst in tekstovi]
    pesme = np.repeat(np.arange(len(duzine), dtype=np.int32), duzine)
    # Nepoznate reci zadrzavaju poziciju -1, a prozor ne prelazi granicu teksta.
    grupe = [
        np.flatnonzero((pesme[:-razmak] == pesme[razmak:])
                       & (tokeni[:-razmak] >= 0) & (tokeni[razmak:] >= 0))
        for razmak in range(1, min(prozor + 1, len(tokeni)))
    ]
    granice = np.cumsum([0, *(2 * len(levo) for levo in grupe)])
    ukupno = int(granice[-1])
    if maks_parova is None:
        izabrani = np.arange(ukupno)
    else:
        izabrani = rng.choice(ukupno, min(maks_parova, ukupno), replace=False)
        izabrani.sort()
    krajevi = np.searchsorted(izabrani, granice)
    uzorak = np.empty((len(izabrani), 2), dtype=np.int32)

    # Dva uzastopna broja predstavljaju dva smera istog para pozicija.
    for i, levo in enumerate(grupe):
        blok = slice(krajevi[i], krajevi[i + 1])
        parovi = izabrani[blok] - granice[i]
        prvi = levo[parovi // 2]
        drugi = prvi + i + 1
        obrnut = parovi % 2 != 0
        uzorak[blok, 0] = tokeni[np.where(obrnut, drugi, prvi)]
        uzorak[blok, 1] = tokeni[np.where(obrnut, prvi, drugi)]
    return uzorak


class Word2Vec:
    def __init__(self, tokeni: Iterable[Iterable[str]] | Iterable[str], *,
                 dim: int = DIM, prozor: int = PROZOR, seed: int | None = None):
        """Prima tokene jedne pesme ili po jednu listu tokena za svaku pesmu."""
        if isinstance(tokeni, str):
            raise TypeError("Word2Vec prima obradjene tokene.")
        if dim < 1 or prozor < 0:
            raise ValueError("Dimenzija mora biti pozitivna, a prozor nenegativan.")

        dokumenti = list(tokeni)
        if dokumenti and isinstance(dokumenti[0], str):
            dokumenti = [dokumenti]

        self.recnik: dict[str, int] = {}
        self._indeksi_po_tekstu = [
            np.fromiter((self.recnik.setdefault(rec, len(self.recnik)) for rec in tekst),
                        dtype=np.int32)
            for tekst in dokumenti
        ]
        self.indeks_u_rec = tuple(self.recnik)
        self.prozor = prozor
        self._rng = np.random.default_rng(seed)

        oblik = (len(self.recnik), dim)
        self.W_pocetak = (self._rng.random(oblik) - 0.5) / dim
        self.W_centar = self.W_pocetak.copy()
        self.W_sused = np.zeros(oblik)
        self.broj_parova = 0
        self.gubici: list[float] = []
        self._indeks_tekstova: tuple[list[int], np.ndarray] | None = None

    @staticmethod
    def _iter_parovi(tokeni: Sequence[_Token], prozor: int) -> Iterator[tuple[_Token, _Token]]:
        duzina = len(tokeni)
        for i, centar in enumerate(tokeni):
            levo = max(0, i - prozor)
            desno = min(duzina, i + prozor + 1)
            for j in range(levo, desno):
                if j != i:
                    yield centar, tokeni[j]

    def parovi_teksta(self, tokeni: Sequence[_Token],
                     prozor: int | None = None) -> list[tuple[_Token, _Token]]:
        """Vrati uredjene parove (centar, sused) iz jednog teksta."""
        return list(self._iter_parovi(tokeni, self.prozor if prozor is None else prozor))

    @staticmethod
    def sigmoida(x):
        """Preslikaj skalar ili niz vrednosti u verovatnoce."""
        return np.exp(-np.logaddexp(0.0, -np.asarray(x, dtype=float)))

    @staticmethod
    def korak(W_c: np.ndarray, W_s: np.ndarray, centar: int, sused: int,
              lazni: Sequence[int], eta: float) -> float:
        """Azuriraj obe tabele za jedan pozitivan par i vrati gubitak koraka."""
        indeksi = np.empty(1 + len(lazni), dtype=np.intp)
        indeksi[0] = sused
        indeksi[1:] = lazni
        return Word2Vec._korak_grupe(W_c, W_s, np.array([centar]), indeksi[None, :], eta)

    @staticmethod
    def _korak_grupe(W_c: np.ndarray, W_s: np.ndarray, centri: np.ndarray,
                     susedi: np.ndarray, eta: float) -> float:
        v = W_c[centri]
        U = W_s[susedi]
        skorovi = np.einsum("bkd,bd->bk", U, v)
        greske = Word2Vec.sigmoida(skorovi)
        greske[:, 0] -= 1.0

        # Saberi pomeranja kada se isti indeks pojavi vise puta u grupi.
        np.add.at(W_s, susedi, -eta * greske[:, :, None] * v[:, None, :])
        np.add.at(W_c, centri, -eta * np.einsum("bk,bkd->bd", greske, U))

        gubici = np.logaddexp(0.0, -skorovi[:, 0]) + np.logaddexp(0.0, skorovi[:, 1:]).sum(axis=1)
        return float(gubici.mean())

    def treniraj(self, epohe: int = EPOHE, eta: float = ETA,
                 k_laznih: int = K_LAZNIH, *, maks_parova: int | None = None,
                 velicina_grupe: int | None = None,
                 indeksi_za_parove: Sequence[np.ndarray] | None = None,
                 rng: np.random.Generator | None = None) -> list[float]:
        """Nastavi obuku, uz opcioni uzorak parova i grupna azuriranja."""
        if epohe < 0 or k_laznih < 0 or not np.isfinite(eta) or eta <= 0:
            raise ValueError("Epohe i broj laznih primera moraju biti nenegativni, a eta pozitivna.")
        if maks_parova is not None and maks_parova <= 0:
            raise ValueError("Maksimalan broj parova mora biti pozitivan.")
        if velicina_grupe is not None and velicina_grupe <= 0:
            raise ValueError("Velicina grupe mora biti pozitivna.")

        self.gubici = []
        self.broj_parova = 0
        if not epohe:
            return self.gubici

        if rng is None:
            rng = self._rng
        if maks_parova is None and indeksi_za_parove is None:
            parovi = np.fromiter(
                (par for tekst in self._indeksi_po_tekstu
                 for par in self._iter_parovi(tekst, self.prozor)),
                dtype=np.dtype((np.int32, 2)),
            )
        else:
            tekstovi = self._indeksi_po_tekstu if indeksi_za_parove is None else indeksi_za_parove
            parovi = _uzorak_parova(tekstovi, self.prozor, rng, maks_parova)
        self.broj_parova = len(parovi)
        if not self.broj_parova:
            return self.gubici

        svi_tokeni = np.concatenate(self._indeksi_po_tekstu)
        velicina_bloka = velicina_grupe or VELICINA_BLOKA
        if velicina_grupe is not None:
            if len(self.recnik) == 1:
                k_laznih = 0
            frekvencije = np.bincount(svi_tokeni, minlength=len(self.recnik))
            granice = np.r_[0.0, np.cumsum(frekvencije ** 0.75)]

        self._indeks_tekstova = None
        for _ in range(epohe):
            redosled = rng.permutation(len(parovi))
            for pocetak in range(0, len(parovi), velicina_bloka):
                blok = parovi[redosled[pocetak:pocetak + velicina_bloka]]
                if velicina_grupe is None:
                    pozicije = rng.integers(len(svi_tokeni), size=(len(blok), k_laznih))
                    lazni = svi_tokeni[pozicije]
                    gubitak = sum(self.korak(self.W_centar, self.W_sused, centar, sused, uzorak, eta)
                                  for (centar, sused), uzorak in zip(blok, lazni)) / len(blok)
                else:
                    centri, pravi = blok.T
                    donja = granice[pravi, None]
                    sirina = granice[pravi + 1, None] - donja
                    uzorci = rng.random((len(blok), k_laznih)) * (granice[-1] - sirina)
                    # Preskoci interval pravog suseda u raspodeli negativnih primera.
                    uzorci += sirina * (uzorci >= donja)
                    lazni = np.searchsorted(granice[1:], uzorci, side="right")
                    susedi = np.column_stack((pravi, lazni))
                    gubitak = self._korak_grupe(self.W_centar, self.W_sused, centri, susedi, eta)
                self.gubici.append(gubitak)
        return self.gubici

    def najslicnije(self, rec: str, k: int = 5, *,
                   vektori: np.ndarray | None = None) -> list[tuple[str, float]]:
        """Vrati (rec, kosinus) parove, po zelji iz prosledjene tabele vektora."""
        indeks = self.recnik.get(rec)
        if indeks is None or k <= 0:
            return []
        if vektori is None:
            vektori = self.W_centar

        norme = np.linalg.norm(vektori, axis=1)
        delilac = norme * norme[indeks]
        slicnosti = np.divide(vektori @ vektori[indeks], delilac,
                             out=np.zeros_like(norme), where=delilac > 0)
        slicnosti[indeks] = -np.inf
        najbolji = np.argsort(-slicnosti, kind="stable")[:min(k, len(slicnosti) - 1)]
        return [(self.indeks_u_rec[i], round(float(slicnosti[i]), 2)) for i in najbolji]

    def _prosek_vektora(self, indeksi: list[int] | np.ndarray,
                        tezine: np.ndarray | None) -> np.ndarray:
        vektori = self.W_centar[indeksi]
        return vektori.mean(axis=0) if tezine is None else np.average(vektori, axis=0, weights=tezine[indeksi])

    def vektor_teksta(self, tokeni: Iterable[str], *, tezine: np.ndarray | None = None) -> np.ndarray | None:
        """Vrati prosecni vektor poznatih tokena, ili None kada ih nema."""
        poznati = [self.recnik[rec] for rec in tokeni if rec in self.recnik]
        if not poznati:
            return None
        return self._prosek_vektora(poznati, tezine)

    kosinus = staticmethod(cosine_similarity)

    def vektori_dokumenata(self, *, tezine: np.ndarray | None = None) -> tuple[list[int], np.ndarray]:
        """Vrati pozicije dokumenata sa vektorom i njihove normalizovane proseke."""
        vektori = np.empty((len(self._indeksi_po_tekstu), self.W_centar.shape[1]))
        pozicije = []
        for i, indeksi in enumerate(self._indeksi_po_tekstu):
            if not len(indeksi):
                continue
            vektor = self._prosek_vektora(indeksi, tezine)
            norma = np.linalg.norm(vektor)
            if norma > 0:
                vektori[len(pozicije)] = vektor / norma
                pozicije.append(i)
        return pozicije, vektori[:len(pozicije)]

    def vektor_upita(self, upit: str | Iterable[str], *,
                     tezine: np.ndarray | None = None) -> np.ndarray | None:
        """Isti jedinicni vektor za NumPy i FAISS pretragu."""
        if not self.recnik:
            return None
        if isinstance(upit, str):
            from mrvectorbeat.textprocessing.text_processor import TextProcessor

            upit = TextProcessor(upit).text_tokenize(method="stem")

        vektor = self.vektor_teksta(upit, tezine=tezine)
        if vektor is None:
            return None
        norma = np.linalg.norm(vektor)
        return vektor / norma if norma else None

    def rangiraj(self, upit: str | Iterable[str], *, tezine: np.ndarray | None = None,
                 vektori: np.ndarray | None = None) -> Iterator[tuple[int, float]]:
        """Daj (pozicija, kosinus) od najvece slicnosti, uz opcione gotove vektore."""
        vektor = self.vektor_upita(upit, tezine=tezine)
        if vektor is None:
            return

        if vektori is not None:
            pozicije = range(len(vektori))
        elif tezine is not None:
            pozicije, vektori = self.vektori_dokumenata(tezine=tezine)
        else:
            if self._indeks_tekstova is None:
                self._indeks_tekstova = self.vektori_dokumenata()
            pozicije, vektori = self._indeks_tekstova
        slicnosti = np.clip(vektori @ vektor, -1.0, 1.0)
        for i in np.argsort(-slicnosti, kind="stable"):
            yield int(pozicije[i]), float(slicnosti[i])

    def trazi(self, upit: str | Iterable[str], k: int = 5) -> list[tuple[int, float]]:
        """Vrati (pozicija teksta u ulazu, kosinus) od najvece slicnosti."""
        return list(islice(self.rangiraj(upit), max(0, k)))
