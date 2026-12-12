"""Display song recommendations and search measurements on the Radio page."""

import streamlit as st

from mrvectorbeat.search.radio import compare_song_searches


def prikazi_radio(artifact):
    songs = artifact["songs"]
    labels = songs["track_name"] + " — " + songs["track_artist"]
    repeated = labels.duplicated(keep=False)
    labels.loc[repeated] += " [" + songs.loc[repeated, "track_id"] + "]"
    query_index = st.selectbox(
        "Pesma ili izvođač", range(len(songs)), index=None,
        format_func=labels.__getitem__, placeholder="Ukucajte naziv pesme ili izvođača",
        key="radio_pesma",
    )
    k = st.slider("Broj sličnih pesama", 5, 30, 10, key="radio_k")

    comparison = None
    if query_index is not None:
        comparison = compare_song_searches(artifact, query_index, k)
        rows = []
        for index, distance in comparison["neighbors"]:
            song = songs.iloc[index]
            rows.append({
                "Pesma": song["track_name"],
                "Izvođač": song["track_artist"],
                "Rastojanje": distance,
                "Sličnost (%)": 100 / (1 + distance),
            })
        st.subheader("Slične pesme")
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch", column_config={
                "Rastojanje": st.column_config.NumberColumn(format="%.3f"),
                "Sličnost (%)": st.column_config.NumberColumn(format="%.1f"),
            })
            st.caption("Sličnost se računa kao 100 / (1 + euklidsko rastojanje).")
        if len(rows) < k:
            st.info(f"Dostupno je {len(rows)} pesama iz različitih porodica.")

    st.subheader("Efikasnost pretrage")
    if comparison is not None:
        st.dataframe([
            {"Pretraga": "K-d stablo", "Vreme (ms)": comparison["tree_ms"],
             "Izračunatih rastojanja": comparison["visited"]},
            {"Pretraga": "Linearna", "Vreme (ms)": comparison["linear_ms"],
             "Izračunatih rastojanja": comparison["compared"]},
        ], hide_index=True, width="stretch", column_config={
            "Vreme (ms)": st.column_config.NumberColumn(format="%.3f"),
        })
        if comparison["same"]:
            st.success("Obe pretrage vraćaju iste pesme istim redosledom.")
        else:
            st.error("Rezultati stabla i linearne pretrage se razlikuju.")

    benchmark = artifact["benchmark"]
    st.caption(f"Prosek preko {benchmark[0]['queries']} upita pri pripremi artefakta. "
               "Ubrzanje je odnos vremena linearne pretrage i vremena stabla.")
    st.dataframe([
        {"k": row["k"], "K-d stablo (ms)": row["tree_ms"], "Linearna (ms)": row["linear_ms"],
         "Posećeni čvorovi": row["visited"], "Pesme linearno": int(row["compared"]),
         "Ubrzanje (×)": row["speedup"]}
        for row in benchmark
    ], hide_index=True, width="stretch", column_config={
        "K-d stablo (ms)": st.column_config.NumberColumn(format="%.3f"),
        "Linearna (ms)": st.column_config.NumberColumn(format="%.3f"),
        "Posećeni čvorovi": st.column_config.NumberColumn(format="%.0f"),
        "Ubrzanje (×)": st.column_config.NumberColumn(format="%.3f"),
    })
