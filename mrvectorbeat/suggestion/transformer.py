"""Mali Transformer za sledeću pesmu, sa jednom glavom pažnje."""

import math

import torch
from torch import nn
from torch.nn import functional as F


PAD = 0  # Pesme imaju brojeve 1..N, izlazne kolone 0..N-1.


class MiniTransformer(nn.Module):
    def __init__(self, broj_pesama: int, prozor: int, d: int = 64):
        super().__init__()
        self.prozor = prozor
        self.pesme = nn.Parameter(torch.randn(broj_pesama + 1, d) * 0.1)
        self.pozicije = nn.Parameter(torch.randn(prozor, d) * 0.1)
        self.upit = nn.Linear(d, d)
        self.kljuc = nn.Linear(d, d)
        self.vrednost = nn.Linear(d, d)
        self.norma1 = nn.LayerNorm(d)
        self.skriveni = nn.Linear(d, 2 * d)
        self.aktivacija = nn.ReLU()
        self.projekcija = nn.Linear(2 * d, d)
        self.norma2 = nn.LayerNorm(d)
        self.izlaz = nn.Linear(d, broj_pesama)
        self.register_buffer("buducnost", torch.triu(
            torch.ones(prozor, prozor, dtype=torch.bool), diagonal=1))

    def paznja(self, indeksi):
        """Red i sme da gleda samo stvarne pesme na pozicijama j <= i."""
        duzina = indeksi.shape[1]
        x = self.pesme[indeksi] + self.pozicije[-duzina:]
        q, k, v = self.upit(x), self.kljuc(x), self.vrednost(x)
        ocene = q @ k.transpose(1, 2) / math.sqrt(q.shape[-1])
        pad = indeksi == PAD
        zabrana = self.buducnost[:duzina, :duzina] | pad[:, None, :]
        ocene = ocene.masked_fill(zabrana, -torch.inf)
        # Levi PAD nema nijedan dozvoljen ključ. Izbegni softmax nad samim -inf.
        ocene = ocene.masked_fill(pad[:, :, None], 0.0)
        tezine = torch.softmax(ocene, dim=-1).masked_fill(pad[:, :, None], 0.0)
        return self.norma1(x + tezine @ v), tezine

    def forward(self, indeksi):
        x, _ = self.paznja(indeksi)
        # Cilj je samo pesma posle poslednje pozicije.
        poslednji = x[:, -1]
        promena = self.projekcija(self.aktivacija(self.skriveni(poslednji)))
        return self.izlaz(self.norma2(poslednji + promena))

    @torch.no_grad()
    def predlozi(self, konteksti, k: int) -> list[list[int]]:
        """Konteksti su poravnati udesno. PAD nema izlaznu kolonu."""
        if not 1 <= k < self.izlaz.out_features:
            raise ValueError("Nema dovoljno različitih pesama za traženi broj predloga.")
        ulazi = torch.as_tensor(konteksti, dtype=torch.long, device=self.pesme.device)
        liste = []
        for serija in ulazi.split(512):
            ocene = self(serija)
            ocene.scatter_(1, serija[:, -1:] - 1, -torch.inf)
            liste.extend((ocene.topk(k).indices + 1).tolist())
        return liste


def obuci(model: MiniTransformer, konteksti, ciljevi, epohe: int) -> list[float]:
    """Adam menja parametre na osnovu gradijenata iz autograd-a."""
    model.train()
    x = torch.as_tensor(konteksti, dtype=torch.long, device=model.pesme.device)
    y = torch.as_tensor(ciljevi, dtype=torch.long, device=model.pesme.device) - 1
    adam = torch.optim.Adam(model.parameters(), lr=0.003)
    gubici = []
    for epoha in range(epohe):
        zbir = 0.0
        for redovi in torch.randperm(len(y), device=y.device).split(512):
            adam.zero_grad()
            gubitak = F.cross_entropy(model(x[redovi]), y[redovi])
            gubitak.backward()
            adam.step()
            zbir += gubitak.item() * len(redovi)
        gubici.append(zbir / len(y))
        print(f"Transformer {epoha + 1}/{epohe}  gubitak {gubici[-1]:.4f}", flush=True)
    model.eval()
    return gubici
