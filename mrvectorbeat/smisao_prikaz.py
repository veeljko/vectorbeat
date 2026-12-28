"""Kartice sa rezultatima pretrage po smislu i sacuvanim merenjima."""

import streamlit as st

from mrvectorbeat import prikaz
from mrvectorbeat.search.sbert.hibrid import RRF_K, RangListe


def prikazi_slicnosti(katalog, rezultati, naziv):
    for mesto, (doc_id, skor) in enumerate(rezultati[:10], 1):
        prikaz.kartica_smisao(mesto, katalog.loc[doc_id], skor, naziv)


def prikazi_hibrid(katalog, liste: RangListe, k: int):
    poredak, _ = liste.spoji(k)
    kolone = st.columns(3)
    mesta = []
    for kolona, naziv, rang in zip(kolone, ("BM25", "SBERT"), (liste.bm25, liste.sbert)):
        mesta.append({p: i for i, p in enumerate(rang, 1)})
        with kolona:
            st.subheader(naziv)
            if not rang:
                st.info("Nema podudaranja po rečima. RRF koristi samo SBERT.")
            for mesto, doc_id in enumerate(list(rang.values())[:10], 1):
                prikaz.kartica(mesto, katalog.loc[doc_id])

    with kolone[2]:
        st.subheader(f"RRF (k = {k})")
        for mesto, porodica in enumerate(poredak[:10], 1):
            prikaz.kartica(mesto, katalog.loc[liste.predstavnik(porodica)])
            izvori = [f"#{rang[porodica]}" if porodica in rang else "—" for rang in mesta]
            st.caption(f"BM25 {izvori[0]} · SBERT {izvori[1]}")


def prikazi_merenje(tabele):
    st.subheader("Kvalitet pretrage")
    st.caption(f"Svaka porodica pesama računa se jednom. RRF je izmeren za k = {RRF_K}, "
               "nezavisno od klizača u hibridnoj pretrazi.")
    st.dataframe(tabele["metrike"], hide_index=True, width="stretch", column_config={
        naziv: st.column_config.NumberColumn(format="%.4f")
        for naziv in ("MRR", "P@10", "nDCG@10")
    })
    st.subheader("FAISS i NumPy")
    st.caption("„Isti top 10“ je broj upita za koje su obe pretrage vratile istih deset "
               "pesama. Vreme pretrage ne uključuje kodiranje upita.")
    st.dataframe(tabele["provera"], hide_index=True, width="stretch", column_config={
        naziv: st.column_config.NumberColumn(format="%.3f")
        for naziv in ("NumPy (ms/upit)", "FAISS (ms/upit)")
    })
