# scripts/pripremi.py
#
# SABLON. Skripta koja JEDNOM gradi sve modele i cuva ih u artifacts/,
# pre pokretanja aplikacije - app.py posle samo ucitava gotove fajlove.
#
# Pokretanje iz korena projekta:
#   python -m scripts.pripremi
#
# Poziva funkcije napravi_X() iz mrvectorbeat/pipeline.py. Dok su one
# prazne, skripta prolazi bez greske, ali nista ne gradi. Kad napisete
# neku funkciju, ispod njenog poziva dodajte ispis (sta je napravljeno,
# koliko cega) - tako odmah vidite da li radi.
#
# VAZNO: ovo nije fiksno - koraci i funkcije su samo PREDLOG, menjajte
# ih kako vam odgovara. Redosled je ipak bitan: kasniji koraci koriste
# ono sto su napravili raniji (indeks se gradi iz tokena, TF-IDF i BM25
# iz indeksa...).

from mrvectorbeat import pipeline


def _pripremi_graf_seed(*, retry_unresolved: bool = False):
    seedovi = pipeline.napravi_seed(retry_unresolved=retry_unresolved)
    print(f"Seedovi: {seedovi['seed'].notna().sum():,}/{len(seedovi):,} izvodjaca", flush=True)
    graf, artist_nodes = pipeline.napravi_graf()
    print(f"Graf: {len(graf):,} cvorova, {len(artist_nodes):,} izvodjaca", flush=True)


def _pripremi_kdrvo():
    radio = pipeline.napravi_kdrvo()
    print(f"Radio: {len(radio['songs']):,} pesama u k-d stablu, merenja sacuvana", flush=True)


def _pripremi_autoplay():
    autoplay = pipeline.napravi_autoplay()
    print(f"Markovljev lanac na celoj istoriji ({autoplay['broj_prelaza']:,} prelaza)")
    for naziv, vrednost in autoplay["metrike"].items():
        print(f"{naziv} = {vrednost:.3f}")


def _pripremi_hibrid():
    w2v = pipeline.napravi_faiss_word2vec()
    print(f"Word2Vec FAISS: {w2v.ntotal} pesama", flush=True)
    sbert = pipeline.napravi_sbert()
    print(f"SBERT FAISS: {len(sbert['ids'])} pesama", flush=True)
    tabele = pipeline.napravi_hibrid_evaluaciju()
    print(tabele["metrike"].to_string(index=False), flush=True)
    print(tabele["provera"].to_string(index=False), flush=True)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Priprema modela i evaluacije.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--samo-evaluacija", action="store_true",
                       help="Koristi gotov katalog i indeks; pripremi rang-liste i BM25 graf.")
    modes.add_argument("--samo-graf-seed", action="store_true",
                       help="Koristi gotov katalog; pripremi seedove i graf, ponovi neresene seedove.")
    modes.add_argument("--samo-rangovi", action="store_true",
                       help="Koristi gotov katalog i graf; pripremi PageRank uticaj izvodjaca.")
    modes.add_argument("--samo-slicni-izvodjaci", action="store_true",
                       help="Iz gotovog grafa i artist_nodes pripremi indeks slicnih izvodjaca.")
    modes.add_argument("--samo-kdrvo", action="store_true",
                       help="Pripremi Radio k-d stablo i merenja iz CSV kataloga.")
    modes.add_argument("--samo-semantiku", action="store_true",
                       help="Pripremi Word2Vec model iz vec obradjenih tokena kataloga.")
    modes.add_argument("--samo-sbert", action="store_true",
                       help="Kodiraj stihove iz gotovog kataloga i sacuvaj SBERT FAISS indeks.")
    modes.add_argument("--samo-hibrid", action="store_true",
                       help="Pripremi FAISS indekse i merenje za Po smislu iz postojece evaluacije.")
    modes.add_argument("--samo-autoplay", action="store_true",
                       help="Pripremi Markovljev lanac i izmeri ga na celoj istoriji slusanja.")
    args = parser.parse_args()
    if args.samo_evaluacija:
        pipeline.napravi_evaluaciju()
        print("Evaluacija: gotovo", flush=True)
        return
    if args.samo_graf_seed:
        _pripremi_graf_seed(retry_unresolved=True)
        print("Seedovi i graf: gotovo", flush=True)
        return
    if args.samo_rangovi:
        rangovi = pipeline.napravi_rangove()
        print(f"PageRank: {len(rangovi['artists']):,} izvodjaca, d={rangovi['d']:g}", flush=True)
        return
    if args.samo_slicni_izvodjaci:
        slicni = pipeline.napravi_slicne_izvodjace()
        print(f"Slicni izvodjaci: {len(slicni['node_artists']):,} cvorova izvodjaca", flush=True)
        return
    if args.samo_kdrvo:
        _pripremi_kdrvo()
        return
    if args.samo_semantiku:
        pipeline.napravi_faiss_word2vec()
        return
    if args.samo_sbert:
        pipeline.napravi_sbert()
        return
    if args.samo_hibrid:
        _pripremi_hibrid()
        return
    if args.samo_autoplay:
        _pripremi_autoplay()
        return

    # Katalog
    katalog = pipeline.napravi_katalog()
    print(f"Katalog: {len(katalog):,} pesama", flush=True)

    # Tokeni
    tokeni = pipeline.napravi_tokene()
    print(f"Tokeni: {sum(map(len, tokeni['tokens'])):,} pojavljivanja", flush=True)

    # Trie
    pipeline.napravi_trie()

    # K-gramski indeks ostaje za kasnije.

    # Invertovani indeks
    indeks = pipeline.napravi_indeks()
    print(f"Pozicioni indeks: {len(indeks.index):,} termina", flush=True)

    # TF-IDF model
    pipeline.napravi_tfidf()

    # BM25 i evaluacija
    pipeline.napravi_bm25()
    pipeline.napravi_evaluaciju()

    # Jezicki model
    pipeline.napravi_jezicki()

    # Seedovi i graf: postojeci artefakti se ucitavaju, nedostajuci se pripremaju.
    _pripremi_graf_seed()

    # PageRank nad grafom izvodjaca
    rangovi = pipeline.napravi_rangove()
    print(f"PageRank: {len(rangovi['artists']):,} izvodjaca, d={rangovi['d']:g}", flush=True)

    # Indeks slicnosti iz istog, vec pripremljenog grafa i mape izvodjaca.
    slicni = pipeline.napravi_slicne_izvodjace()
    print(f"Slicni izvodjaci: {len(slicni['node_artists']):,} cvorova izvodjaca", flush=True)

    # k-d stablo
    _pripremi_kdrvo()

    # Po smislu: Word2Vec, SBERT, FAISS i hibridna pretraga
    _pripremi_hibrid()

    # RAG korpus
    pipeline.napravi_rag_korpus()

    # Autoplay
    _pripremi_autoplay()

    print("Priprema: gotovo")


if __name__ == "__main__":
    main()
