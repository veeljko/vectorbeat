"""Predlozi za jednu pesmu i unapred izmereni rezultati za cele sesije."""

import pandas as pd
import streamlit as st

from mrvectorbeat import prikaz
from mrvectorbeat.suggestion.transformer import PAD


def prikazi_predvidjanje(autoplay, pesme):
    markov, transformer = autoplay["markov"], autoplay["transformer"]
    izbor, broj = st.columns([3, 1])
    labele = pesme["labela"].sort_values(key=lambda s: s.str.casefold()).to_dict()
    opcije = list(labele)
    pesma = izbor.selectbox("Pesma ili izvođač", opcije, format_func=labele.__getitem__,
                           index=opcije.index(markov.najcesce[0]), key="autoplay_pesma")
    k = broj.slider("Broj predloga", 5, 20, 10, key="autoplay_k")
    st.caption("Oba modela ovde dobijaju samo izabranu pesmu. Na kartici Merenje "
               "Transformer koristi i ranije pesme iz iste sesije.")
    kontekst = [PAD] * (transformer.prozor - 1) + [pesma]
    predlozi = [
        ("Markovljev lanac", markov.predlozi(pesma, k)),
        ("Transformer", transformer.predlozi([kontekst], k)[0]),
    ]
    for kolona, (naziv, lista) in zip(st.columns(2), predlozi):
        with kolona:
            st.subheader(naziv)
            for mesto, broj_pesme in enumerate(lista, 1):
                prikaz.kartica(mesto, pesme.loc[broj_pesme])


def prikazi_merenje(autoplay):
    prozor = autoplay["transformer"].prozor
    st.subheader("Koliko često modeli pogode sledeću pesmu?")
    st.write(f"Za svakog od {autoplay['test']:,} korisnika izdvojili smo poslednji prelaz "
             f"za test. Oba modela su učila na preostalih {autoplay['obuka']:,} prelaza.")
    tabela = pd.DataFrame.from_dict(autoplay["metrike"], orient="index")
    st.dataframe(tabela.rename_axis("Model").reset_index(), hide_index=True, width="stretch",
                 column_config={ime: st.column_config.NumberColumn(format="%.4f")
                                for ime in tabela.columns})
    st.caption(f"Markov koristi poslednju pesmu, a Transformer do {prozor} poslednjih pesama "
               "iz iste sesije. Oba daju po 10 predloga, bez trenutne pesme.")
    st.markdown("**hit@k** je udeo primera u kojima je tačna pesma među prvih k predloga. "
                "**MRR** je prosek recipročnih mesta tačne pesme. Prvo mesto donosi 1, "
                "drugo 0,5, a izostanak iz prvih 10 donosi 0.")
    with st.expander("Kako su pripremljene sesije i čemu služi maska?"):
        st.write("Pauza duža od sat vremena počinje novu sesiju. Uzastopna ponavljanja "
                 "iste pesme spajamo, a sesije sa samo jednom pesmom odbacujemo.")
        st.write("Kauzalna maska sprečava svaku poziciju da vidi kasnije pesme. "
                 "To je važno kada se sledeća pesma predviđa na više pozicija odjednom. "
                 "Ovde čitamo samo poslednju poziciju, a oznake za prazna mesta "
                 "uvek imaju težinu nula.")
