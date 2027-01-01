# app.py
#
# SABLON aplikacije. Bocna traka i sve strane vec postoje, ali su strane
# prazne - na svakoj je samo naslov i komentar koje gotove funkcije tu
# mozete koristiti.
#
# Funkcije za ucitavanje (ucitaj_X ispod) pozivaju pipeline.ucitaj_X().
# Dok su one u pipeline.py prazne, vracaju None - aplikacija se pokrece
# bez greske, samo jos nema sta da prikaze.
#
# VAZNO: ovo nije fiksno - imena funkcija, sta primaju i sta vracaju su
# samo PREDLOG, menjajte ih kako vam odgovara.
#
# Pokretanje iz korena projekta:
#   streamlit run app.py

import streamlit as st
from st_keyup import st_keyup

from mrvectorbeat import pipeline, prikaz
from mrvectorbeat.feedback_prikaz import prikazi_oznaku_pesme
from mrvectorbeat.plejlista_prikaz import prikazi_plejlistu
from mrvectorbeat.search.ranking.qlm import QLM

# OVDE IDU importi vasih modula, npr.:
#   from mrvectorbeat import tekst, upit, indeks, tfidf, bm25, ...

st.set_page_config(page_title="Mr Vectorbeat", layout="wide")
st.markdown(prikaz.CSS, unsafe_allow_html=True)


# --- Ucitavanje modela ---------------------------------------------------
#
# Svaka funkcija je obavijena dekoratorom da se ucita SAMO JEDNOM, a ne
# pri svakom kliku:
#   @st.cache_data      - za tabele i recnike (pandas DataFrame, dict)
#   @st.cache_resource  - za modele (objekti klasa, FAISS indeks, ...)

@st.cache_resource
def ucitaj_indeks():
    return pipeline.ucitaj_indeks()


@st.cache_resource
def ucitaj_trie():
    return pipeline.ucitaj_trie()


@st.cache_data
def ucitaj_katalog():
    return pipeline.ucitaj_katalog()


@st.cache_data
def ucitaj_izvodjace():
    pass


@st.cache_data
def broj_reci():
    pass


@st.cache_resource
def ucitaj_tfidf():
    return pipeline.ucitaj_tfidf()


@st.cache_data
def ucitaj_evaluaciju():
    return pipeline.ucitaj_evaluaciju()


@st.cache_data
def ucitaj_qrels():
    return pipeline.ucitaj_qrels()


@st.cache_data
def ucitaj_graf():
    return pipeline.ucitaj_graf()


@st.cache_data
def ucitaj_rangove():
    return pipeline.ucitaj_rangove()


@st.cache_resource
def ucitaj_slicne_izvodjace():
    return pipeline.ucitaj_slicne_izvodjace()


@st.cache_data
def ucitaj_porodice():
    return pipeline.ucitaj_porodice()


@st.cache_data
def ucitaj_popularnost():
    return pipeline.ucitaj_popularnost()


@st.cache_resource
def ucitaj_kdrvo():
    return pipeline.ucitaj_kdrvo()


@st.cache_resource
def ucitaj_semantiku():
    model = pipeline.ucitaj_semantiku()
    if model is None:
        raise ValueError("Word2Vec model nije učitan. Ponovo pokreni Streamlit aplikaciju.")
    return model


@st.cache_resource
def ucitaj_rag_korpus():
    return pipeline.ucitaj_rag_korpus()


@st.cache_resource
def ucitaj_autoplay():
    return pipeline.ucitaj_autoplay()


@st.cache_data
def ucitaj_hibrid_evaluaciju():
    return pipeline.ucitaj_hibrid_evaluaciju()


@st.cache_resource
def ucitaj_sbert():
    return pipeline.ucitaj_sbert()


@st.cache_resource
def ucitaj_faiss_word2vec():
    return pipeline.ucitaj_faiss_word2vec()


@st.cache_data(max_entries=50)
def pretrazi_sbert(upit):
    from mrvectorbeat.search.sbert.hibrid import DUBINA
    return ucitaj_sbert().trazi_faiss(upit, k=DUBINA)


@st.cache_data(max_entries=50)
def hibridne_liste(upit):
    from mrvectorbeat.search.sbert.hibrid import RangListe, rang_bm25

    porodice = ucitaj_sbert().porodice
    parametri = ucitaj_hibrid_evaluaciju()["bm25"]
    reci = rang_bm25(ucitaj_indeks(), upit, porodice, **parametri)
    return RangListe.iz_rezultata(reci, pretrazi_sbert(upit), porodice)


@st.cache_resource
def zagrej_ollama():
    pass


@st.cache_data
def ucitaj_labele_pesama():
    pass


@st.cache_data
def ucitaj_labele_autoplay():
    pesme = ucitaj_autoplay()["pesme"]
    kolone = ["track_id", "track_name", "track_artist", "godina", "playlist_genre", "tempo"]
    katalog = ucitaj_katalog()[kolone].drop_duplicates("track_id").set_index("track_id")
    if not set(pesme).issubset(katalog.index):
        raise ValueError("Katalog ne sadrži sve pesme iz istorije slušanja.")
    izbor = katalog.loc[pesme].reset_index()
    izbor.index += 1  # Brojevi pesama u oba modela počinju od 1.
    izbor["labela"] = izbor["track_name"] + " — " + izbor["track_artist"]
    isti = izbor["labela"].duplicated(keep=False)
    izbor.loc[isti, "labela"] += " [" + izbor.loc[isti, "track_id"] + "]"
    return izbor


@st.cache_data
def ucitaj_katalog_po_id():
    return ucitaj_katalog().set_index("katalog_id", drop=False)


@st.cache_data
def ucitaj_porodice_po_id():
    return ucitaj_katalog_po_id()["porodica"].to_dict()


@st.cache_data(max_entries=200)
def napravi_isecke(lyrics, hits):
    from mrvectorbeat.search.lyrics_search import make_snippets
    return make_snippets(lyrics, hits)


@st.cache_data(max_entries=50)
def pretrazi_stihove(query, mode, operator, distance, measure, k1=1.5, b=0.75):
    """Sacuvaj rezultate upita i tokom izbora slicne pesme ili poredjenja."""
    from mrvectorbeat.search.lyrics_search import search_lyrics
    return search_lyrics(ucitaj_indeks(), query, mode, operator, distance, measure,
                         ucitaj_porodice_po_id() if mode == "ranked" else None, k1=k1, b=b)


@st.cache_data(max_entries=20)
def pronadji_slicne_pesme(doc_id):
    from mrvectorbeat.search.lyrics_search import search_similar_lyrics
    return search_similar_lyrics(ucitaj_indeks(), doc_id, measure="cosine",
                                families=ucitaj_porodice_po_id(), include_hits=False)


@st.cache_data(max_entries=50)
def uporedi_tekstove(source_id, target_id):
    from mrvectorbeat.search.lyrics_search import compare_lyrics
    catalog = ucitaj_katalog_po_id()
    return compare_lyrics(ucitaj_indeks(), source_id, target_id,
                          catalog.loc[source_id, "lyrics"], catalog.loc[target_id, "lyrics"])


def prikazi_slicne_pesme(source_id):
    catalog = ucitaj_katalog_po_id()
    source = catalog.loc[source_id]
    st.divider()
    st.subheader("Slične pesme")
    st.text(f"Izabrana pesma: {source['track_name']} — {source['track_artist']}")
    st.caption("Redosled je po kosinusnoj sličnosti (lnc.ltc), nezavisno od mere za početni upit. "
               "Verzije izabrane pesme su izostavljene; svaka druga porodica prikazana je jednom.")
    similar = pronadji_slicne_pesme(source_id)
    if not similar.scores:
        st.info("Nema drugih pesama sa zajedničkim rečima izvan porodice izabrane pesme.")
        return
    page_size = st.selectbox("Sličnih pesama po strani", [5, 10, 20], key="slicne_velicina")
    selection = (source_id, page_size)
    if st.session_state.get("slicne_izbor") != selection:
        st.session_state["slicne_strana"] = 1
        st.session_state["slicne_izbor"] = selection
    pages = (len(similar.scores) + page_size - 1) // page_size
    page = st.number_input("Strana sličnih pesama", min_value=1, max_value=pages,
                           step=1, key="slicne_strana")
    st.caption(f"Ukupno sličnih pesama: {len(similar.scores):,}")
    start = (page - 1) * page_size
    for other_id in list(similar.scores)[start:start + page_size]:
        other = catalog.loc[other_id]
        with st.container(border=True):
            st.text(f"{other['track_name']} — {other['track_artist']}")
            st.caption(f"Kosinusna sličnost: {similar.scores[other_id]:.6f}")
            if st.button("Uporedi tekstove", key=f"uporedi_{source_id}_{other_id}"):
                st.session_state["stihovi_poredjenje"] = other_id
    target_id = st.session_state.get("stihovi_poredjenje")
    if target_id not in similar.scores:
        return
    target = catalog.loc[target_id]
    comparison = uporedi_tekstove(source_id, target_id)
    st.subheader("Poređenje tekstova")
    st.caption(f"Kosinusna sličnost para: {comparison.similarity:.6f}")
    columns = st.columns(2)
    for column, song, html in zip(columns, (source, target),
                                  (comparison.source_html, comparison.target_html)):
        with column:
            st.text(f"{song['track_name']} — {song['track_artist']}")
            with st.container(height=500, border=True):
                st.markdown('<div style="white-space: pre-wrap">' + html + '</div>',
                            unsafe_allow_html=True)
    st.subheader("Reči koje najviše doprinose sličnosti")
    st.caption("Do deset obrađenih termina, sa svim njihovim oblicima istaknutim u oba teksta. "
               "Udeo se računa u odnosu na ukupan doprinos svih zajedničkih termina.")
    if not comparison.terms:
        st.info("Ovaj par nema termine sa pozitivnim doprinosom; kosinusna sličnost je 0.")
        return
    rows = [{"Reč / osnova": item.term,
             "Broj u izabranoj pesmi": item.source_count,
             "Broj u sličnoj pesmi": item.target_count,
             "Doprinos sličnosti": item.contribution,
             "Udeo ukupne sličnosti (%)": 100 * item.share}
            for item in comparison.terms]
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        "Doprinos sličnosti": st.column_config.NumberColumn(format="%.6f"),
        "Udeo ukupne sličnosti (%)": st.column_config.NumberColumn(format="%.2f"),
    })
    coverage = sum(item.share for item in comparison.terms)
    st.caption(f"Prikazanih {len(rows)} termina objašnjava {coverage:.1%} ukupne sličnosti.")


@st.cache_resource
def ucitaj_jezicki(mu=1500.0):
    return QLM(ucitaj_indeks(), mu=mu)


@st.cache_data(max_entries=50)
def pretrazi_jezicki(query, mu=1500.0):
    from mrvectorbeat.search.lyrics_search import search_lyrics_with_synonyms
    return search_lyrics_with_synonyms(ucitaj_jezicki(mu), query, ucitaj_porodice_po_id())


@st.cache_data
def ucitaj_tokene_po_pesmi():
    pass


@st.cache_data
def ucitaj_audio_vektore():
    pass


@st.cache_data
def ucitaj_sbert_vektore():
    return ucitaj_sbert().vektori


# --- Bocna traka -------------------------------------------------------

with st.sidebar:
    st.markdown(prikaz.LOGO, unsafe_allow_html=True)

    strana = st.radio("Izaberite stranu", ["Obrada teksta", "Pretraga", "Stihovi", "Jezicki model", "Evaluacija",
                                           "Izvodjaci", "Katalog", "Radio", "Po smislu", "AI DJ Bot",
                                           "Klasteri", "Autoplay"], key="strana")

    st.divider()
    st.caption("Ucitani indeksi")
    # OVDE IDE statistika preko prikaz.statistika(labela, broj):
    #   prikaz.statistika("Pesama", len(df))
    #   prikaz.statistika("Izvodjaca", len(izvodjaci))
    #   prikaz.statistika("Reci u indeksu", broj_reci())


if strana not in ("Obrada teksta", "Evaluacija", "Izvodjaci", "Radio", "Po smislu", "Autoplay"):
    porodice = ucitaj_porodice()
    try:
        df = ucitaj_katalog()
    except FileNotFoundError:
        df = None
    try:
        ind = ucitaj_indeks() if df is not None else None
        index_error = ""
    except (FileNotFoundError, ValueError) as error:
        ind = None
        index_error = str(error)
    stablo = ucitaj_trie() if df is not None else None
    izvodjaci = ucitaj_izvodjace()


# --- Pretraga ----------------------------------------------------------

if strana == "Pretraga":
    st.title("Pretraga")
    st.caption("Kucajte naziv pesme ili izvodjaca.")

    if stablo is None:
        st.info("Prvo pripremi katalog: python -m scripts.pripremi")
    else:
        query = st_keyup("Ime pesme ili izvodjaca", debounce=200, key="pretraga_imena") or ""
        limit = st.selectbox("Broj predloga", [5, 10, 20], index=1)
        if query:
            suggestions = stablo.suggest(query, k=limit)
            if not suggestions:
                st.info("Nema predloga za ovaj unos.")
            if suggestions and "*" not in query and not suggestions[0].casefold().startswith(query.casefold()):
                st.info("Nema dopune za ovaj unos. Da li ste mislili:")
            for name in suggestions:
                # st.text cuva originalni naziv bez tumacenja HTML-a iz kataloga.
                st.text(name)
                st.caption(f"Pojavljivanja: {stablo.forward.get_frequency(name)}")


# --- Katalog -----------------------------------------------------------

elif strana == "Katalog":
    st.title("Katalog")

    if df is None:
        st.info("Katalog jos nije pripremljen.")
        st.code("python -m scripts.pripremi", language="bash")
    else:
        controls = st.columns(4)
        genre = controls[0].selectbox("Zanr", ["Svi zanrovi"] + sorted(df["playlist_genre"].unique()))
        sort_label = controls[1].selectbox("Sortiraj po", ["Popularnost", "Godina izdanja", "Tempo"])
        direction = controls[2].selectbox("Redosled", ["Opadajuce", "Rastuce"])
        page_size = controls[3].selectbox("Pesama po strani", [12, 24, 48], index=1)
        selected = df if genre == "Svi zanrovi" else df[df["playlist_genre"] == genre]
        sort_column = {"Popularnost": "track_popularity", "Godina izdanja": "godina", "Tempo": "tempo"}[sort_label]
        selected = selected.sort_values(sort_column, ascending=direction == "Rastuce",
                                        na_position="last", kind="stable")
        total = len(selected)
        pages = max(1, (total + page_size - 1) // page_size)
        selection = (genre, sort_label, direction, page_size)
        if st.session_state.get("katalog_izbor") != selection:
            st.session_state["katalog_strana"] = 1
            st.session_state["katalog_izbor"] = selection
        page = st.number_input("Strana", min_value=1, max_value=pages, step=1,
                               key="katalog_strana")
        st.caption(f"Ukupno pesama: {total:,} | Strana {page} od {pages}")
        if total == 0:
            st.info("Nema pesama za izabrane filtere.")
        start = (page - 1) * page_size
        visible = selected.iloc[start:start + page_size]
        for offset in range(0, len(visible), 4):
            columns = st.columns(4)
            for column, (_, row) in zip(columns, visible.iloc[offset:offset + 4].iterrows()):
                with column:
                    card = row.copy()
                    card["godina"] = "Nepoznato" if row["godina"] is None or str(row["godina"]) == "<NA>" else str(int(row["godina"]))
                    prikaz.plocica(card)


# --- Stihovi -----------------------------------------------------------

elif strana == "Stihovi":
    st.title("Pretraga po stihovima")
    st.caption("Pretrazuje sadrzaj pesama, ne naslove.")

    if ind is None:
        st.info(index_error or "Prvo pripremite katalog i indeks: python -m scripts.pripremi")
    else:
        mode_label = st.radio("Rezim pretrage", ["Bulova", "Frazna", "Blizina", "Rangirano"], horizontal=True)
        mode = {"Bulova": "boolean", "Frazna": "phrase", "Blizina": "proximity",
                "Rangirano": "ranked"}[mode_label]
        operator = "AND"
        distance = 3
        measure = "tfidf"
        k1, b = 1.5, 0.75
        bm25_error = ""
        if mode == "boolean":
            operator = st.selectbox("Operator", ["AND", "OR", "DIFFERENCE"])
            st.caption({"AND": "Pesma mora sadrzati sve unete termine.",
                        "OR": "Pesma mora sadrzati bar jedan uneti termin.",
                        "DIFFERENCE": "Pesma sadrzi prvi termin, a ne sadrzi nijedan od ostalih."}[operator])
        elif mode == "proximity":
            distance = st.number_input("Rastojanje manje od", min_value=1, value=3, step=1)
            st.caption("Unesite dva termina. Redosled nije bitan; susedni tokeni imaju rastojanje 1.")
        elif mode == "ranked":
            measure_label = st.selectbox("Mera slicnosti", ["TF-IDF", "Kosinusna (lnc.ltc)", "BM25"])
            measure = {"TF-IDF": "tfidf", "Kosinusna (lnc.ltc)": "cosine", "BM25": "bm25"}[measure_label]
            if measure == "bm25":
                try:
                    selected = ucitaj_evaluaciju()["bm25_selected"]
                except (FileNotFoundError, ValueError) as error:
                    bm25_error = str(error)
                    st.info(bm25_error)
                else:
                    k1, b = selected["k1"], selected["b"]
                    st.caption(f"Parametri iz evaluacije: k1={k1:g}, b={b:g}.")
                parameters = st.columns(2)
                k1 = parameters[0].number_input("k1", min_value=0.0, value=float(k1), step=0.1,
                                                help="Veca vrednost pojacava uticaj ponavljanja reci.")
                b = parameters[1].number_input("b", min_value=0.0, max_value=1.0, value=float(b), step=0.05,
                                               help="0 iskljucuje korekciju po duzini pesme, a 1 je primenjuje u potpunosti.")
            st.caption("Pesme su poredjane od najvece ocene. Prikazuje se najbolje ocenjena verzija svake pesme.")
        st.caption("Upit i stihovi se obradjuju isto: mala slova, tokenizacija, stop-reci, stemovanje. "
                   "Fraza i rastojanje proveravaju se nad tako obradjenim tokenima.")
        query = st.text_input("Unesite deo stihova", key="stihovi_upit")
        context = (query, mode, operator, distance, measure, k1, b)
        if st.session_state.get("stihovi_kontekst") != context:
            st.session_state.pop("stihovi_slicne_izvor", None)
            st.session_state.pop("stihovi_poredjenje", None)
            st.session_state["stihovi_kontekst"] = context
        if query.strip() and not bm25_error:
            try:
                results = pretrazi_stihove(query, mode, operator, distance, measure, k1, b)
            except ValueError as error:
                st.info(str(error))
            else:
                if not results.terms:
                    st.info("Posle obrade upita nije ostao nijedan termin.")
                elif not results.hits:
                    st.info("Nema pesama koje odgovaraju upitu.")
                else:
                    st.caption("Obradjeni termini: " + ", ".join(results.terms))
                    page_size = st.selectbox("Rezultata po strani", [10, 20, 50])
                    total = len(results.hits)
                    pages = (total + page_size - 1) // page_size
                    selection = (query, mode, operator, distance, measure, k1, b, page_size)
                    if st.session_state.get("stihovi_izbor") != selection:
                        st.session_state["stihovi_strana"] = 1
                        st.session_state["stihovi_izbor"] = selection
                    page = st.number_input("Strana rezultata", min_value=1, max_value=pages,
                                           step=1, key="stihovi_strana")
                    st.caption(f"Ukupno pesama: {total:,} | Strana {page} od {pages}")
                    catalog_by_id = ucitaj_katalog_po_id()
                    start = (page - 1) * page_size
                    visible_ids = list(results.hits)[start:start + page_size]
                    for doc_id in visible_ids:
                        song = catalog_by_id.loc[doc_id]
                        with st.container(border=True):
                            st.text(f"{song['track_name']} — {song['track_artist']}")
                            st.caption(f"Godina: {song['godina']} | Zanr: {song['playlist_genre']}")
                            if doc_id in results.scores:
                                st.caption(f"Ocena ({measure_label}): {results.scores[doc_id]:.6f}")
                            for snippet in napravi_isecke(song["lyrics"], results.hits[doc_id]):
                                st.markdown('<div style="white-space: pre-wrap">' + snippet + '</div>',
                                            unsafe_allow_html=True)
                            prikazi_oznaku_pesme(doc_id, ("stihovi",) + context)
                            if st.button("Slične pesme", key=f"slicne_{doc_id}"):
                                st.session_state["stihovi_slicne_izvor"] = doc_id
                                st.session_state.pop("stihovi_poredjenje", None)
                    prikazi_plejlistu(ind, catalog_by_id, query, ("stihovi",) + context,
                                     list(results.hits), visible_ids)
                    source_id = st.session_state.get("stihovi_slicne_izvor")
                    if source_id is not None:
                        prikazi_slicne_pesme(source_id)


# --- Jezicki model -----------------------------------------------------

elif strana == "Jezicki model":
    st.title("Koja je ovo pesma?")
    st.caption("QLM sa Dirichlet ublažavanjem (μ=1500). Pesma može biti u rezultatima "
               "i kada joj nedostaju reči iz upita.")

    query = st.text_input(
        "Unesite deo stiha kojeg se sećate",
        placeholder="found love in a place without hope",
        key="jezicki_upit",
    )
    if ind is None:
        st.info(index_error or "Prvo pripremite katalog i indeks: python -m scripts.pripremi")
    elif query.strip():
        results = pretrazi_jezicki(query)
        if results.expansion_warning:
            st.warning(results.expansion_warning)
        if results.added_words:
            st.markdown("Uključeni su i rezultati za: "
                        + ", ".join(f"*{word}*" for word in results.added_words))
        if not results.terms:
            st.info("Posle obrade upita nije ostao nijedan termin.")
        elif not results.scores:
            st.info("Nijedna obrađena reč upita ne postoji u katalogu.")
        else:
            from mrvectorbeat.search.lyrics_search import query_word_coverage

            page_size = st.selectbox("Rezultata po strani", [10, 20, 50], key="jezicki_velicina")
            total = len(results.scores)
            pages = (total + page_size - 1) // page_size
            selection = (query, page_size)
            if st.session_state.get("jezicki_izbor") != selection:
                st.session_state["jezicki_strana"] = 1
                st.session_state["jezicki_izbor"] = selection
            page = st.number_input("Strana rezultata", min_value=1, max_value=pages,
                                   step=1, key="jezicki_strana")
            st.caption(f"Ukupno pesama: {total:,} | Strana {page} od {pages}")
            st.caption("Prikazana je najbolje ocenjena verzija svake pesme. "
                       "Prisustvo reči proverava se u izvornom tekstu, bez stemovanja. "
                       "Reči van rečnika kataloga ne utiču na ocenu.")
            catalog_by_id = ucitaj_katalog_po_id()
            start = (page - 1) * page_size
            visible_ids = list(results.scores)[start:start + page_size]
            for doc_id in visible_ids:
                song = catalog_by_id.loc[doc_id]
                present, missing = query_word_coverage(query, song["lyrics"])
                with st.container(border=True):
                    st.text(f"{song['track_name']} — {song['track_artist']}")
                    st.caption(f"QLM ocena (log-verovatnoća): {results.scores[doc_id]:.6f}")
                    st.markdown("Sadrži: " + (", ".join(f"*{word}*" for word in present) or "—"))
                    st.markdown("Nedostaje: " + (", ".join(f"*{word}*" for word in missing) or "—"))
                    prikazi_oznaku_pesme(doc_id, ("jezicki", query))
            prikazi_plejlistu(ind, catalog_by_id, query, ("jezicki", query),
                             list(results.scores), visible_ids)


# --- Evaluacija --------------------------------------------------------

elif strana == "Evaluacija":
    st.title("Evaluacija pretrage")
    try:
        evaluation = ucitaj_evaluaciju()
    except (FileNotFoundError, ValueError) as error:
        st.info(str(error))
    else:
        from mrvectorbeat.evaluacija_prikaz import prikazi_evaluaciju
        prikazi_evaluaciju(evaluation)


# --- Izvodjaci ---------------------------------------------------------

elif strana == "Izvodjaci":
    st.title("Najuticajniji izvođači")
    try:
        influence = ucitaj_rangove()
    except (FileNotFoundError, ValueError) as error:
        st.info(str(error))
    else:
        from mrvectorbeat.izvodjaci_prikaz import prikazi_uticaj
        prikazi_uticaj(influence)

    st.subheader("Slični izvođači")
    try:
        similar_artists = ucitaj_slicne_izvodjace()
    except (FileNotFoundError, ValueError) as error:
        st.info(str(error))
    else:
        from mrvectorbeat.izvodjaci_prikaz import prikazi_slicne_izvodjace
        prikazi_slicne_izvodjace(similar_artists)


# --- Radio -------------------------------------------------------------

elif strana == "Radio":
    st.title("Radio — slične pesme po zvuku")
    try:
        radio = ucitaj_kdrvo()
    except (FileNotFoundError, ValueError) as error:
        st.info(str(error))
    else:
        from mrvectorbeat.radio_prikaz import prikazi_radio
        prikazi_radio(radio)


# --- Po smislu ---------------------------------------------------------

elif strana == "Po smislu":
    from importlib.util import find_spec

    if find_spec("faiss") is None:
        import sys
        st.error(f"Python koji je pokrenuo Streamlit nema paket faiss-cpu ({sys.executable}).")
        st.info("Instaliraj zavisnosti u tom okruženju, pa ponovo pokreni Streamlit.")
        st.code(f'& "{sys.executable}" -m pip install -r requirements.txt\nstreamlit run app.py',
                language="powershell")
        st.stop()

    from mrvectorbeat.search.sbert.hibrid import RRF_K
    from mrvectorbeat.search.sbert.faiss import trazi_faiss
    from mrvectorbeat.smisao_prikaz import prikazi_hibrid, prikazi_merenje, prikazi_slicnosti

    st.title("Pretraga po smislu")
    upit = st.text_input("Unesi stih ili opiši raspoloženje na engleskom",
                         placeholder="sad song for a rainy day", key="smisao_upit")
    word2vec, sbert, hibrid, merenje = st.tabs(
        ["Word2Vec", "SBERT", "Hibridna pretraga", "Merenje"],
        key="smisao_kartica", on_change="rerun",
    )
    try:
        if word2vec.open:
            with word2vec:
                st.caption("Word2Vec poredi reči iz upita sa rečima koje je naučio iz stihova.")
                model = ucitaj_semantiku()
                if upit.strip():
                    vektor = model.vektor_upita(upit)
                    if vektor is None:
                        st.info("Nijedna reč iz upita nije u rečniku modela.")
                    else:
                        rezultati = trazi_faiss(ucitaj_faiss_word2vec(), vektor,
                                                 model.katalog_ids, model.porodice)
                        prikazi_slicnosti(ucitaj_katalog_po_id(), rezultati, "Word2Vec")
        elif sbert.open:
            with sbert:
                st.caption("SBERT poredi smisao upita sa početkom stihova svake pesme.")
                if upit.strip():
                    prikazi_slicnosti(ucitaj_katalog_po_id(), pretrazi_sbert(upit), "SBERT")
        elif hibrid.open:
            with hibrid:
                st.caption("RRF sabira 1 / (k + mesto) za svaku listu na kojoj se pesma nalazi. "
                           "U obračun ulazi do 100 pesama iz svake liste.")
                k = st.slider("RRF konstanta k", 1, 100, RRF_K, key="smisao_k",
                              help="Malo k daje veću težinu vrhu svake liste. Veliko k više "
                                   "nagrađuje pesme koje se nalaze u obe liste.")
                if upit.strip():
                    prikazi_hibrid(ucitaj_katalog_po_id(), hibridne_liste(upit), k)
        elif merenje.open:
            with merenje:
                prikazi_merenje(ucitaj_hibrid_evaluaciju())
    except (FileNotFoundError, ValueError) as error:
        st.info(str(error))


# --- AI DJ Bot ---------------------------------------------------------

elif strana == "AI DJ Bot":
    st.title("AI DJ Bot")
    st.caption("Pitaj o izvodjacima - bot odgovara na osnovu Wikipedia "
               "clanaka i pokazuje odakle je uzeo odgovor.")

    # Koristi: ucitaj_rag_korpus(), ucitaj_sbert()


# --- Klasteri ----------------------------------------------------------

elif strana == "Klasteri":
    st.title("Klasteri — grupisanje bez unapred poznatih oznaka")
    st.caption("K-means nad dva razlicita prostora: zvuk (9 audio-osobina) "
               "naspram smisla teksta (SBERT).")

    # Koristi: ucitaj_audio_vektore(), ucitaj_sbert_vektore(), df


# --- Autoplay ----------------------------------------------------------

elif strana == "Autoplay":
    from mrvectorbeat.autoplay_prikaz import prikazi_merenje, prikazi_predvidjanje

    st.title("Autoplay — predviđanje sledeće pesme")
    predvidjanje, merenje = st.tabs(["Predviđanje", "Merenje"],
                                    key="autoplay_kartica", on_change="rerun")
    try:
        autoplay = ucitaj_autoplay()
        if predvidjanje.open:
            with predvidjanje:
                prikazi_predvidjanje(autoplay, ucitaj_labele_autoplay())
        elif merenje.open:
            with merenje:
                prikazi_merenje(autoplay)
    except (FileNotFoundError, ValueError) as error:
        st.info(str(error))


# --- Obrada teksta -----------------------------------------------------

else:
    st.title("Obrada teksta")
    st.caption("Unesi proizvoljan tekst i prati rezultat svakog koraka obrade.")

    from mrvectorbeat.textprocessing.text_processor import TextProcessor, stop_words

    text = st.text_area(
        "Tekst za obradu",
        placeholder="I'm RUNNING through the night! Don't stop, nothin’ can hold me down.",
        height=150,
        key="obrada_tekst",
    )
    if not text.strip():
        st.info("Unesi tekst da bi video međurezultate obrade.")
    else:
        processor = TextProcessor(text)

        lower = processor.to_lower(text)
        st.subheader("1. Pretvaranje u mala slova")
        st.code(lower, language=None)

        tokens = processor.extract_words(lower)
        st.subheader("2. Izdvajanje reči")
        st.caption("Apostrofi se uklanjaju, pa don’t i dont daju isti token. "
                   "Crtice i kose crte razdvajaju reči.")
        st.json(tokens, expanded=True)
        st.caption(f"Broj izdvojenih tokena: {len(tokens)}")

        filtered = processor.remove_stop_words(tokens, stop_words)
        st.subheader("3. Uklanjanje stop-reči")
        st.json(filtered, expanded=True)
        st.caption(f"Preostalo tokena: {len(filtered)}; uklonjeno: {len(tokens) - len(filtered)}. "
                   "Koristi se ista lista stop-reči kao pri obradi stihova i upita.")

        stems = processor.word_stem(filtered)
        st.subheader("4. Svođenje reči na koren — konačni tokeni")
        st.json(stems, expanded=True)
        st.caption(f"Broj konačnih tokena: {len(stems)} | Različitih korena: {len(set(stems))}")
