"""Word2Vec (skip-gram) i kosinusna pretraga nad tokenizovanim tekstovima."""

from collections.abc import Iterable, Iterator, Sequence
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
        self.gubici: list[float] = []
        self._indeks_tekstova: tuple[np.ndarray, np.ndarray] | None = None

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

        v = W_c[centar]
        U = W_s[indeksi]
        skorovi = U @ v
        greske = Word2Vec.sigmoida(skorovi)
        greske[0] -= 1.0

        # Isti lazni sused moze biti uzorkovan vise puta. Saberi sva pomeranja.
        np.add.at(W_s, indeksi, -eta * greske[:, None] * v)
        W_c[centar] -= eta * (greske @ U)

        gubitak = np.logaddexp(0.0, -skorovi[0]) + np.logaddexp(0.0, skorovi[1:]).sum()
        return float(gubitak)

    def treniraj(self, epohe: int = EPOHE, eta: float = ETA,
                 k_laznih: int = K_LAZNIH) -> list[float]:
        """Nastavi obuku i vrati prosecne gubitke po blokovima ovog poziva."""
        if epohe < 0 or k_laznih < 0 or not np.isfinite(eta) or eta <= 0:
            raise ValueError("Epohe i broj laznih primera moraju biti nenegativni, a eta pozitivna.")

        self.gubici = []
        if not epohe:
            return self.gubici

        parovi = np.fromiter(
            (par for tekst in self._indeksi_po_tekstu
             for par in self._iter_parovi(tekst, self.prozor)),
            dtype=np.dtype((np.int32, 2)),
        )
        if not len(parovi):
            return self.gubici

        svi_tokeni = np.concatenate(self._indeksi_po_tekstu)
        self._indeks_tekstova = None
        for _ in range(epohe):
            redosled = self._rng.permutation(len(parovi))
            for pocetak in range(0, len(parovi), VELICINA_BLOKA):
                blok = parovi[redosled[pocetak:pocetak + VELICINA_BLOKA]]
                pozicije = self._rng.integers(len(svi_tokeni), size=(len(blok), k_laznih))
                lazni = svi_tokeni[pozicije]
                zbir = 0.0
                for (centar, sused), uzorak in zip(blok, lazni):
                    zbir += self.korak(self.W_centar, self.W_sused, centar, sused, uzorak, eta)
                self.gubici.append(zbir / len(blok))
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

    def vektor_teksta(self, tokeni: Iterable[str]) -> np.ndarray | None:
        """Vrati prosecni vektor poznatih tokena, ili None kada ih nema."""
        poznati = [self.recnik[rec] for rec in tokeni if rec in self.recnik]
        if not poznati:
            return None
        return self.W_centar[poznati].mean(axis=0)

    kosinus = staticmethod(cosine_similarity)

    def _vektori_dokumenata(self) -> tuple[np.ndarray, np.ndarray]:
        vektori = np.zeros((len(self._indeksi_po_tekstu), self.W_centar.shape[1]))
        for i, indeksi in enumerate(self._indeksi_po_tekstu):
            if len(indeksi):
                vektori[i] = self.W_centar[indeksi].mean(axis=0)

        norme = np.linalg.norm(vektori, axis=1)
        pozicije = np.flatnonzero(norme > 0)
        return pozicije, vektori[pozicije] / norme[pozicije, None]

    def trazi(self, upit: str | Iterable[str], k: int = 5) -> list[tuple[int, float]]:
        """Vrati (pozicija teksta u ulazu, kosinus) od najvece slicnosti."""
        if k <= 0 or not self.recnik:
            return []
        if isinstance(upit, str):
            from mrvectorbeat.textprocessing.text_processor import TextProcessor

            upit = TextProcessor(upit).text_tokenize(method="stem")

        vektor = self.vektor_teksta(upit)
        if vektor is None:
            return []
        norma = np.linalg.norm(vektor)
        if norma == 0:
            return []

        if self._indeks_tekstova is None:
            self._indeks_tekstova = self._vektori_dokumenata()
        pozicije, vektori = self._indeks_tekstova
        slicnosti = np.clip(vektori @ (vektor / norma), -1.0, 1.0)
        najbolji = np.argsort(-slicnosti, kind="stable")[:k]
        return [(int(pozicije[i]), float(slicnosti[i])) for i in najbolji]
