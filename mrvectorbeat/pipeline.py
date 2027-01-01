# mrvectorbeat/pipeline.py
#
# SABLON. Ovde su samo IMENA funkcija i opis sta svaka treba da radi -
# tela su prazna (pass), pa se svaka funkcija moze pozvati bez greske,
# ali jos nista ne radi.
#
# VAZNO: ovo NISU fiksne funkcije. Imena, parametri i ono sto funkcija
# vraca su samo PREDLOG - slobodno ih menjajte, dodajte nove ili
# izbacite one koje vam ne trebaju, kako vam odgovara.
#
# Ideja ovog fajla: za svaki model postoji par funkcija
#   napravi_X() - gradi model JEDNOM i cuva ga u artifacts/
#                 (poziva je scripts/pripremi.py)
#   ucitaj_X()  - cita vec sacuvan model iz artifacts/
#                 (poziva je app.py)
# Tako aplikacija nikad ne gradi nista iznova pri svakom kliku.

import hashlib
import re
import pickle
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import pandas as pd
from mrvectorbeat.search.name_search import NameSearch
from mrvectorbeat.search.indexes.position_index import PositionIndex

if TYPE_CHECKING:
    from mrvectorbeat.search.sbert import SBERT
    from mrvectorbeat.word2vec.semantika import SemantickaPretraga


ROOT: Path = Path(__file__).resolve().parents[1]
ARTIFACTS: Path = ROOT / "artifacts"
CSV_PATH: Path = ROOT / "data" / "spotify_songs.csv"
KATALOG_PATH: Path = ARTIFACTS / "katalog.parquet"
TOKENI_PATH: Path = ARTIFACTS / "tokeni.parquet"
INDEKS_PATH: Path = ARTIFACTS / "pozicioni_indeks.pkl"
QRELS_PATH: Path = ROOT / "data" / "qrels.csv"
ISTORIJA_PATH = ROOT / "data" / "music4all_istorija.csv"
AUTOPLAY_PATH = ARTIFACTS / "autoplay.pkl"
EVALUACIJA_PATH: Path = ARTIFACTS / "evaluacija.pkl"
SEED_PATH: Path = ARTIFACTS / "seed.parquet"
GRAF_PATH: Path = ARTIFACTS / "graf.pkl"
ARTIST_NODES_PATH: Path = ARTIFACTS / "artist_nodes.pkl"
RANGOVI_PATH: Path = ARTIFACTS / "rangovi.pkl"
SLICNI_IZVODJACI_PATH: Path = ARTIFACTS / "slicni_izvodjaci.pkl"
KDRVO_PATH: Path = ARTIFACTS / "kdrvo.pkl"
SEMANTIKA_PATH: Path = ARTIFACTS / "word2vec.pkl"
SEMANTIKA_VERZIJA = 3
SBERT_PATH = ARTIFACTS / "sbert_faiss.pkl"
W2V_FAISS_PATH = ARTIFACTS / "word2vec_faiss.pkl"
HIBRID_PATH = ARTIFACTS / "hibrid_evaluacija.pkl"
PRIPREMI_HIBRID = "Pokreni: python -m scripts.pripremi --samo-hibrid"


# Kolone koje zadrzavamo u katalogu. Sve ostalo iz CSV-a nam ne treba.
# Kartice u prikaz.py ocekuju bar: track_name, track_artist, godina,
# playlist_genre, tempo.
KOLONE: list[str] = [
    "katalog_id",         # indeks izvornog reda; cuva i ponovljene track_id
    "track_id",
    "track_name",
    "track_artist",
    "lyrics",
    "track_album_name",
    "godina",             # ovu kolonu pravimo mi
    "playlist_genre",
    "playlist_subgenre",
    "track_popularity",
    "duration_ms",
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "porodica",           # ovu kolonu pravimo mi - isti kljuc za razlicite
                          # verzije iste pesme
]

_VERSION: re.Pattern[str] = re.compile(
    r"\b(?:remix(?:ed)?|remaster(?:ed)?|live|feat\.?|ft\.?|featuring)\b",
    re.IGNORECASE,
)
_IZDANJE: re.Pattern[str] = re.compile(
    r"""^(?:from\s+(?:['"“]|.*\b(?:soundtrack|film)\b)|original recording\b)""",
    re.IGNORECASE,
)
_BRACKETS: re.Pattern[str] = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")


def _normalizuj_ime(value: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", str(value).casefold()))


def kljuc_porodice(naslov: str, izvodjac: str) -> str:
    """Heuristika: ukloni oznake verzije, zadrzi ostale delove naslova."""
    #Izbacuje Remix, Live i slicno i ostavlja samo ime pesme
    #Song - 2004 Remaster → Song
    #Song - DJ Remix     → Song
    #Song - Live at Wembley → Song
    title: str = str(naslov)
    while True:
        cleaned: str = _BRACKETS.sub(
            lambda match: " " if _VERSION.search(match.group()) else match.group(), title
        )
        if cleaned == title:
            break
        title = cleaned
    # Izbacuje dodatak iza razdvojne crtice, npr. Song - 2004 Remaster.
    parts: list[str] = re.split(r"\s+[-\u2013\u2014]\s+", title)
    for index, part in enumerate(parts[1:], 1):
        if _VERSION.search(part) or _IZDANJE.match(part):
            title = " - ".join(parts[:index])
            break
    title = re.split(r"\s+(?:feat\.?|ft\.?|featuring)\s+", title, flags=re.I)[0]
    title = re.sub(r"\s+(?:\d{4}\s+)?remaster(?:ed)?(?:\s+\d{4})?\s*$", "", title, flags=re.I)
    #Normalizuje imena
    #"  ARTIST! " → "artist"
    #"Song (Part Two)" → "song part two"
    base: str = _normalizuj_ime(title) or _normalizuj_ime(naslov)
    #Spaja artist::song kao identifikator
    return _normalizuj_ime(izvodjac) + "::" + base


def _snimi_tabelu(tabela: pd.DataFrame, putanja: Path) -> None:
    putanja.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = putanja.with_suffix(".tmp.parquet")
    tabela.to_parquet(temporary, index=False)
    temporary.replace(putanja)


def napravi_katalog() -> pd.DataFrame:
    """Procisti sirovi CSV, sacuvaj sve odgovarajuce redove i vrati DataFrame."""
    raw: pd.DataFrame = pd.read_csv(CSV_PATH, dtype={"track_id": "string"})

    #Boolean niz, True ako ta pesma ima language: en
    english: pd.Series = raw["language"].astype("string").str.strip().str.lower().eq("en")
    #Tekstovi pesama
    lyrics: pd.Series = raw["lyrics"].astype("string").str.strip()
    #Uzima samo podatke koji imaju language: en i cija pesma ima tekst
    catalog: pd.DataFrame = raw.loc[english.fillna(False) & lyrics.notna() & lyrics.ne("")].copy()

    catalog["lyrics"] = lyrics.loc[catalog.index]
    catalog["katalog_id"] = catalog.index

    #izvlaci datum i godinu
    dates: pd.Series = catalog["track_album_release_date"].astype("string").str.strip()
    years: pd.Series = dates.str.extract(r"^(\d{4})(?:-\d{2})?(?:-\d{2})?$", expand=False)
    catalog["godina"] = pd.to_numeric(years, errors="coerce").astype("Int64")

    #Ova petlja osigurava da naslov, izvođač i žanr postoje i imaju tekstualnu vrednost, kako bi kartice mogle da ih prikažu.
    for column in ["track_name", "track_artist", "playlist_genre"]:
        if column not in catalog:
            catalog[column] = pd.NA
        catalog[column] = catalog[column].fillna("Nepoznato").astype(str)
    
    catalog["porodica"] = [kljuc_porodice(name, artist) for name, artist in
                            zip(catalog["track_name"], catalog["track_artist"])]

    #Setuje odgovarajuci tip za svaku kolonu
    text_columns: set[str] = {"track_id", "track_name", "track_artist", "lyrics",
                    "track_album_name", "playlist_genre", "playlist_subgenre", "porodica"}
    for column in KOLONE:
        if column in text_columns:
            catalog[column] = catalog[column].astype("string")
        elif column not in {"katalog_id", "godina"}:
            catalog[column] = pd.to_numeric(catalog[column], errors="coerce").astype("Float64")

    catalog = catalog[KOLONE].reset_index(drop=True)
    _snimi_tabelu(catalog, KATALOG_PATH)
    return catalog


def ucitaj_katalog() -> pd.DataFrame:
    """Ucitaj iskljucivo gotov artefakt, bez pristupa sirovom CSV-u."""
    if not KATALOG_PATH.exists():
        raise FileNotFoundError("Katalog nije pripremljen. Pokreni: python -m scripts.pripremi")
    return pd.read_parquet(KATALOG_PATH)


def napravi_tokene() -> pd.DataFrame:
    """Vrati i sacuvaj tabelu katalog_id, track_id, tokens (lista stringova)."""
    # Lazy import: citanje kataloga u aplikaciji ne zahteva NLTK korpuse.
    from mrvectorbeat.textprocessing.text_processor import TextProcessor

    catalog: pd.DataFrame = ucitaj_katalog()
    tokens: pd.DataFrame = catalog[["katalog_id", "track_id"]].copy()
    # Sve instance koriste isti klasni kes; ne prazni se izmedju pesama.
    tokens["tokens"] = [TextProcessor(lyrics).text_tokenize(method="stem")
                        for lyrics in catalog["lyrics"]]
    _snimi_tabelu(tokens, TOKENI_PATH)
    print(tokens["tokens"])
    return tokens


def ucitaj_tokene() -> pd.DataFrame:
    """Ucitaj tabelu tokena iz artefakta; ne pokrece obradu teksta."""
    if not TOKENI_PATH.exists():
        raise FileNotFoundError("Tokeni nisu pripremljeni. Pokreni: python -m scripts.pripremi")
    tokens: pd.DataFrame = pd.read_parquet(TOKENI_PATH)
    tokens["tokens"] = tokens["tokens"].map(list)
    
    return tokens


def napravi_trie() -> None:
    """Gradi trie nad imenima pesama i izvodjaca i snima ga u artifacts/."""
    pass


def ucitaj_trie() -> NameSearch:
    """Ucitaj katalog iz artefakta i izgradi stabla za predloge imena.

    Aplikacija kesira rezultat pomocu st.cache_resource.
    """
    catalog: pd.DataFrame = ucitaj_katalog()
    names: Iterator[tuple[str, str]] = (
        (name, kind)
        for column, kind in [("track_name", "Pesma"), ("track_artist", "Izvodjac")]
        for name in catalog[column]
    )
    return NameSearch(names)


def ucitaj_porodice() -> None:
    """Vraca recnik track_id -> porodica."""
    pass


def ucitaj_popularnost() -> None:
    """Vraca recnik ime (pesma ili izvodjac) -> popularnost."""
    pass


def napravi_kgram() -> None:
    """Gradi k-gramski indeks nad imenima pesama i izvodjaca i snima ga u
    artifacts/."""
    pass


def ucitaj_kgram() -> None:
    """Cita gotov k-gramski indeks iz artifacts/."""
    pass


def _ucitaj_uskladjen_katalog_i_tokene() -> tuple[pd.DataFrame, pd.DataFrame]:
    catalog: pd.DataFrame = ucitaj_katalog().sort_values("katalog_id")
    tokens: pd.DataFrame = ucitaj_tokene().sort_values("katalog_id")
    if (catalog["katalog_id"].duplicated().any()
            or tokens["katalog_id"].duplicated().any()
            or catalog["katalog_id"].tolist() != tokens["katalog_id"].tolist()
            or catalog["track_id"].tolist() != tokens["track_id"].tolist()):
        raise ValueError("Katalog i tokeni nisu uskladjeni. Pokreni: python -m scripts.pripremi")
    return catalog, tokens


def napravi_indeks() -> PositionIndex:
    """Iz svih obradjenih stihova napravi jedan indeks za sve tipove upita."""
    _, tokens = _ucitaj_uskladjen_katalog_i_tokene()
    index: PositionIndex = PositionIndex(
        tokens["tokens"].tolist(), [int(value) for value in tokens["katalog_id"]]
    )
    INDEKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = INDEKS_PATH.with_suffix(".tmp.pkl")
    with temporary.open("wb") as output:
        pickle.dump(index, output, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(INDEKS_PATH)
    return index


def ucitaj_indeks() -> PositionIndex:
    """Cita pripremljen indeks; aplikacija ga kesira pomocu cache_resource."""
    if not INDEKS_PATH.exists():
        raise FileNotFoundError("Indeks nije pripremljen. Pokreni: python -m scripts.pripremi")
    for source in (KATALOG_PATH, TOKENI_PATH):
        if source.exists() and source.stat().st_mtime_ns > INDEKS_PATH.stat().st_mtime_ns:
            raise ValueError("Indeks je zastareo. Pokreni: python -m scripts.pripremi")
    with INDEKS_PATH.open("rb") as source:
        index = pickle.load(source)
    if getattr(index, "ranking_version", None) != 2:
        raise ValueError("Indeks nema pripremljene tezine za rangiranje. Pokreni: python -m scripts.pripremi")
    return index


def napravi_tfidf() -> PositionIndex:
    """Tezine i norme vec su izgradjene i sacuvane u pozicionom indeksu."""
    return ucitaj_indeks()


def ucitaj_tfidf() -> PositionIndex:
    """Cita zajednicki artefakt za TF-IDF, kosinusnu i pozicionu pretragu."""
    return ucitaj_indeks()


def napravi_bm25() -> PositionIndex:
    """BM25 IDF i duzine vec su sacuvani pri gradnji pozicionog indeksa."""
    return ucitaj_indeks()


def ucitaj_bm25() -> PositionIndex:
    """Cita zajednicki artefakt sa pripremljenim BM25 statistikama."""
    return ucitaj_indeks()


def ucitaj_qrels(skup: str | None = None) -> pd.DataFrame:
    """Cita test upite iz data/qrels.csv.

    skup - "poznata_stavka", "tema", ili None za oba.
    Vraca: tabelu (skup, upit, track_id, ocena, tipfeler)."""
    qrels = pd.read_csv(QRELS_PATH, dtype={"track_id": "string", "upit": "string"})
    columns = ["skup", "upit", "track_id", "ocena", "tipfeler"]
    if not set(columns).issubset(qrels.columns) or qrels[columns].isna().any().any():
        raise ValueError("Qrels mora imati popunjene kolone skup, upit, track_id, ocena i tipfeler.")
    if (not qrels["skup"].isin(["poznata_stavka", "tema"]).all()
            or not qrels["ocena"].isin([0, 1, 2]).all()
            or not qrels["tipfeler"].isin([0, 1]).all()):
        raise ValueError("Qrels sadrzi nepoznatu grupu, ocenu ili oznaku tipfelera.")
    if skup is not None:
        if skup not in ("poznata_stavka", "tema"):
            raise ValueError("skup mora biti poznata_stavka ili tema.")
        qrels = qrels.loc[qrels["skup"] == skup]
    return qrels[columns].reset_index(drop=True)


def napravi_evaluaciju() -> dict:
    """Pripremi rang-liste tri modela i BM25 graf; aplikacija ih samo cita."""
    from mrvectorbeat.search.ranking.evaluation import build_evaluation

    artifact = build_evaluation(ucitaj_indeks(), ucitaj_katalog(), ucitaj_qrels(),
                                progress=lambda message: print(message, flush=True))
    EVALUACIJA_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = EVALUACIJA_PATH.with_suffix(".tmp.pkl")
    with temporary.open("wb") as output:
        pickle.dump(artifact, output, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(EVALUACIJA_PATH)
    return artifact


def ucitaj_evaluaciju() -> dict:
    """Cita gotove rang-liste, ocene porodica i BM25 podatke, bez rangiranja."""
    if not EVALUACIJA_PATH.exists():
        raise FileNotFoundError("Evaluacija nije pripremljena. Pokreni: python -m scripts.pripremi --samo-evaluacija")
    for source in (QRELS_PATH, KATALOG_PATH, INDEKS_PATH):
        if source.exists() and source.stat().st_mtime_ns > EVALUACIJA_PATH.stat().st_mtime_ns:
            raise ValueError("Evaluacija je zastarela. Pokreni: python -m scripts.pripremi --samo-evaluacija")
    with EVALUACIJA_PATH.open("rb") as source:
        artifact = pickle.load(source)
    if artifact.get("version") != 1:
        raise ValueError("Format evaluacije nije podrzan. Ponovo pokreni scripts.pripremi.")
    return artifact


def napravi_jezicki(mu: float = 1000.0) -> None:
    """Gradi jezicki model i snima ga u artifacts/."""
    pass


def ucitaj_jezicki() -> None:
    """Cita gotov jezicki model iz artifacts/."""
    pass


def napravi_seed(*, retry_unresolved: bool = False) -> pd.DataFrame:
    """Ucitaj/napravi seedove, nastavi prekinut rad ili ponovi neresena imena."""
    existing = None
    if SEED_PATH.exists():
        existing = ucitaj_seed()
        progress_path = SEED_PATH.with_name(SEED_PATH.stem + ".progress.parquet")
        unfinished = (progress_path.exists()
                      and progress_path.stat().st_mtime_ns >= SEED_PATH.stat().st_mtime_ns)
        if not unfinished and (not retry_unresolved
                               or not (existing["seed"].isna() | existing["seed"].eq("")).any()):
            return existing
    from mrvectorbeat.crawler.generate_seed import generate_seed

    return generate_seed(ucitaj_katalog(), SEED_PATH, existing=existing)


def ucitaj_seed() -> pd.DataFrame:
    """Cita samo pripremljene kolone artist_name i seed, bez HTTP zahteva."""
    if not SEED_PATH.exists():
        raise FileNotFoundError("Seedovi nisu pripremljeni. Pokreni: python -m scripts.pripremi")
    table = pd.read_parquet(SEED_PATH)
    if (list(table.columns) != ["artist_name", "seed"]
            or table["artist_name"].isna().any()
            or table["artist_name"].duplicated().any()):
        raise ValueError("Seed artefakt mora imati jedinstven artist_name i kolonu seed.")
    return table


def _snimi_pickle(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", delete=False)
    temporary = Path(output.name)
    try:
        with output:
            pickle.dump(value, output, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def napravi_graf(max_pages: int = 10, threshold: float = 2, *,
                 cache_only: bool = False) -> tuple[dict, dict]:
    """Vrati (graf, artist_nodes); nedostajuce artefakte izgradi i sacuvaj.

    Prva gradnja obilazi svakog izvodjaca sa pronadjenim seedom, zatim gradi graf
    preuzetih clanaka iz kesa. Izvodjaci se obilaze redom, sa jednim HTTP zahtevom
    u trenutku i pauzom od najmanje sekunde. Sledeci pozivi citaju artefakte.
    cache_only=True ponovo gradi graf iz svih lokalnih HTML stranica, jednu po
    jednu, bez HTTP zahteva ili ponovnog trazenja seedova.
    """
    from mrvectorbeat.crawler.crawler import Crawler

    if cache_only:
        seeds = ucitaj_seed()
        artist_seeds = {artist: seed if isinstance(seed, str) and seed else None
                        for artist, seed in seeds.itertuples(index=False, name=None)}
        graph = Crawler.build_graph_from_cache()
        artist_nodes = Crawler.build_artist_nodes(artist_seeds, graph, artist_seeds=artist_seeds)
        _snimi_pickle(graph, GRAF_PATH)
        _snimi_pickle(artist_nodes, ARTIST_NODES_PATH)
        print(f"Graf iz kesa: {len(graph)} cvorova, {len(artist_nodes)} izvodjaca.", flush=True)
        return graph, artist_nodes

    Crawler.migrate_cached_aliases()
    seed_updated = SEED_PATH.stat().st_mtime_ns if SEED_PATH.exists() else 0
    graph_outdated = GRAF_PATH.exists() and seed_updated > GRAF_PATH.stat().st_mtime_ns
    nodes_outdated = ARTIST_NODES_PATH.exists() and seed_updated > ARTIST_NODES_PATH.stat().st_mtime_ns
    if (GRAF_PATH.exists() and ARTIST_NODES_PATH.exists()
            and not graph_outdated and not nodes_outdated):
        graph, artist_nodes = ucitaj_graf()
        if Crawler.canonicalize_graph(graph):
            _snimi_pickle(graph, GRAF_PATH)
        canonical_nodes = Crawler.build_artist_nodes(artist_nodes, graph, artist_seeds=artist_nodes)
        if canonical_nodes != artist_nodes:
            _snimi_pickle(canonical_nodes, ARTIST_NODES_PATH)
        return graph, canonical_nodes

    seeds = napravi_seed()
    artist_seeds = {artist: seed if isinstance(seed, str) and seed else None
                    for artist, seed in seeds.itertuples(index=False, name=None)}
    artists = list(artist_seeds)
    if GRAF_PATH.exists() and not graph_outdated:
        # A missing lookup can be rebuilt without downloading the graph again.
        with GRAF_PATH.open("rb") as source:
            graph = pickle.load(source)
        changed = Crawler.canonicalize_graph(graph)
    else:
        crawler = Crawler()
        print("HTML preuzimanje: serijski obilazak izvodjaca.", flush=True)
        for artist, seed in artist_seeds.items():
            if seed is None:
                print(f"Preskacem izvodjaca bez potvrdjenog seeda: {artist}", flush=True)
                continue
            # Discovery graphs are temporary. Persist only the graph induced
            # by all downloaded pages after the serial crawl has completed.
            crawler.crawl_into_graph(
                artist, {}, max_pages=max_pages, threshold=threshold,
                seed=seed, canonicalize=False,
            )
        graph = Crawler.build_graph_from_cache()
        changed = True
    if changed or graph_outdated or not GRAF_PATH.exists():
        _snimi_pickle(graph, GRAF_PATH)
    artist_nodes = Crawler.build_artist_nodes(artists, graph, artist_seeds=artist_seeds)
    _snimi_pickle(artist_nodes, ARTIST_NODES_PATH)
    return graph, artist_nodes


def ucitaj_graf() -> tuple[dict, dict]:
    """Ucitaj pripremljeni graf i mapu izvodjaca, bez gradnje ili HTTP zahteva."""
    if not GRAF_PATH.exists():
        raise FileNotFoundError("Graf nije pripremljen. Pokreni: python -m scripts.pripremi")
    if not ARTIST_NODES_PATH.exists():
        raise FileNotFoundError("Mapa izvodjaca nije pripremljena. Pokreni: python -m scripts.pripremi")
    with GRAF_PATH.open("rb") as source:
        graph = pickle.load(source)
    with ARTIST_NODES_PATH.open("rb") as source:
        artist_nodes = pickle.load(source)
    return graph, artist_nodes


def napravi_rangove(d: float = 0.85) -> dict:
    """Pripremi uticaj nad celim grafom i rang-listu izvodjaca iz kataloga."""
    if RANGOVI_PATH.exists():
        try:
            artifact = ucitaj_rangove()
        except ValueError:
            pass
        else:
            if artifact["d"] == d:
                return artifact
    from mrvectorbeat.search.ranking.artist_influence import build_artist_influence

    graph, artist_nodes = ucitaj_graf()
    if SEED_PATH.exists() and any(
        SEED_PATH.stat().st_mtime_ns > source.stat().st_mtime_ns
        for source in (GRAF_PATH, ARTIST_NODES_PATH)
    ):
        raise ValueError("Graf izvodjaca je zastareo u odnosu na seedove. "
                         "Pokreni: python -m scripts.pripremi --samo-graf-seed, "
                         "zatim python -m scripts.pripremi --samo-rangovi")
    catalog = ucitaj_katalog()
    artifact = build_artist_influence(graph, artist_nodes, catalog["track_artist"], d=d)
    _snimi_pickle(artifact, RANGOVI_PATH)
    return artifact


def ucitaj_rangove() -> dict:
    """Cita tabelu izvodjaca i metapodatke, bez recnika ocena svih cvorova."""
    command = "Pokreni: python -m scripts.pripremi --samo-rangovi"
    if not RANGOVI_PATH.exists():
        raise FileNotFoundError("Uticaj izvodjaca nije pripremljen. " + command)
    for source in (GRAF_PATH, ARTIST_NODES_PATH, KATALOG_PATH, SEED_PATH):
        if source.exists() and source.stat().st_mtime_ns > RANGOVI_PATH.stat().st_mtime_ns:
            raise ValueError("Rangovi izvodjaca su zastareli. " + command)
    with RANGOVI_PATH.open("rb") as source:
        artifact = pickle.load(source)
    if not isinstance(artifact, dict) or artifact.get("version") != 2:
        raise ValueError("Format rangova izvodjaca nije podrzan. " + command)
    return artifact


def napravi_slicne_izvodjace() -> dict:
    """Iz postojecih graf i artist_nodes artefakata izvedi indeks slicnosti."""
    if SLICNI_IZVODJACI_PATH.exists():
        try:
            return ucitaj_slicne_izvodjace()
        except ValueError:
            pass
    from mrvectorbeat.search.ranking.similar_artists import build_similarity_index

    graph, artist_nodes = ucitaj_graf()
    if SEED_PATH.exists() and any(
        SEED_PATH.stat().st_mtime_ns > source.stat().st_mtime_ns
        for source in (GRAF_PATH, ARTIST_NODES_PATH)
    ):
        raise ValueError("Graf izvodjaca je zastareo u odnosu na seedove. "
                         "Pokreni: python -m scripts.pripremi --samo-graf-seed, "
                         "zatim python -m scripts.pripremi --samo-slicni-izvodjaci")
    artifact = build_similarity_index(graph, artist_nodes)
    _snimi_pickle(artifact, SLICNI_IZVODJACI_PATH)
    return artifact


def ucitaj_slicne_izvodjace() -> dict:
    """Ucitaj pripremljene ulazne veze i tezine, bez obrade grafa ili HTTP-a."""
    command = "Pokreni: python -m scripts.pripremi --samo-slicni-izvodjaci"
    if not SLICNI_IZVODJACI_PATH.exists():
        raise FileNotFoundError("Indeks slicnih izvodjaca nije pripremljen. " + command)
    for source in (GRAF_PATH, ARTIST_NODES_PATH, SEED_PATH):
        if source.exists() and source.stat().st_mtime_ns > SLICNI_IZVODJACI_PATH.stat().st_mtime_ns:
            raise ValueError("Indeks slicnih izvodjaca je zastareo. " + command)
    with SLICNI_IZVODJACI_PATH.open("rb") as source:
        artifact = pickle.load(source)
    if not isinstance(artifact, dict) or artifact.get("version") != 1:
        raise ValueError("Format indeksa slicnih izvodjaca nije podrzan. " + command)
    return artifact


def napravi_kdrvo() -> dict:
    """Gradi Radio artefakt direktno iz audio-osobina svih redova u CSV-u."""
    from mrvectorbeat.search.radio import AUDIO_FEATURES, SONG_COLUMNS, build_radio

    catalog = pd.read_csv(CSV_PATH, usecols=[*SONG_COLUMNS, *AUDIO_FEATURES],
                          dtype={"track_id": "string"})
    for column in ("track_name", "track_artist"):
        catalog[column] = catalog[column].fillna("Nepoznato")
    catalog["porodica"] = [kljuc_porodice(title, artist) for title, artist in
                          zip(catalog["track_name"], catalog["track_artist"])]
    artifact = build_radio(catalog)
    _snimi_pickle(artifact, KDRVO_PATH)
    return artifact


def ucitaj_kdrvo() -> dict:
    """Cita pripremljeno k-d stablo, pesme i rezultate merenja za Radio."""
    from mrvectorbeat.search.radio import RADIO_ARTIFACT_VERSION

    command = "Pokreni: python -m scripts.pripremi --samo-kdrvo"
    if not KDRVO_PATH.exists():
        raise FileNotFoundError("Radio nije pripremljen. " + command)
    with KDRVO_PATH.open("rb") as source:
        artifact = pickle.load(source)
    if not isinstance(artifact, dict) or artifact.get("version") != RADIO_ARTIFACT_VERSION:
        raise ValueError("Format Radio artefakta nije podržan. " + command)
    return artifact


def _izvori_semantike() -> tuple[int, int]:
    try:
        return KATALOG_PATH.stat().st_mtime_ns, TOKENI_PATH.stat().st_mtime_ns
    except FileNotFoundError as error:
        raise FileNotFoundError(
            "Nedostaju pripremljeni katalog ili tokeni. Pokreni: python -m scripts.pripremi"
        ) from error


def _porodice_za_smisao(katalog: pd.DataFrame) -> dict[int, str]:
    """Isti aktuelni kljucevi za oba modela, cak i za stariji katalog."""
    return {
        int(katalog_id): kljuc_porodice(naslov, izvodjac)
        for katalog_id, naslov, izvodjac in zip(katalog["katalog_id"], katalog["track_name"],
                                                katalog["track_artist"])
    }


def napravi_semantiku() -> "SemantickaPretraga":
    """Obuci Word2Vec na pripremljenim tokenima i sacuvaj model i vektore pesama."""
    from mrvectorbeat.word2vec.semantika import pripremi_pretragu

    try:
        return ucitaj_semantiku()
    except (FileNotFoundError, ValueError):
        pass

    izvori = _izvori_semantike()
    katalog, tokeni = _ucitaj_uskladjen_katalog_i_tokene()
    porodice = _porodice_za_smisao(katalog)
    pretraga = pripremi_pretragu(tokeni["tokens"].tolist(), map(int, tokeni["katalog_id"]), porodice)
    if izvori != _izvori_semantike():
        raise ValueError("Katalog ili tokeni su promenjeni tokom Word2Vec obuke.")
    _snimi_pickle({"version": SEMANTIKA_VERZIJA, "sources": izvori, "model": pretraga}, SEMANTIKA_PATH)
    return pretraga


class _Word2VecUnpickler(pickle.Unpickler):
    """Prepoznaj ranije sacuvanu putanju klase i posle premestanja modula."""

    def find_class(self, module, name):
        if module == "mrvectorbeat.search.semantika" and name == "SemantickaPretraga":
            module = "mrvectorbeat.word2vec.semantika"
        return super().find_class(module, name)


def ucitaj_semantiku() -> "SemantickaPretraga":
    """Ucitaj gotov Word2Vec artefakt za pretragu po smislu."""
    from mrvectorbeat.word2vec.semantika import SemantickaPretraga

    command = "Pokreni: python -m scripts.pripremi --samo-semantiku"
    if not SEMANTIKA_PATH.exists():
        raise FileNotFoundError("Word2Vec model nije pripremljen. " + command)
    try:
        with SEMANTIKA_PATH.open("rb") as source:
            artifact = _Word2VecUnpickler(source).load()
    except (EOFError, pickle.UnpicklingError) as error:
        raise ValueError("Word2Vec artefakt nije citljiv. " + command) from error
    if (not isinstance(artifact, dict) or artifact.get("version") != SEMANTIKA_VERZIJA
            or not isinstance(artifact.get("model"), SemantickaPretraga)):
        raise ValueError("Format Word2Vec artefakta nije podrzan. " + command)
    if artifact.get("sources") != _izvori_semantike():
        raise ValueError("Word2Vec model je zastareo. " + command)
    return artifact["model"]


def _potpis_stihova(katalog: pd.DataFrame) -> str:
    """Isti ID-evi i tekstovi ostaju vazeci i posle ponovnog upisa kataloga."""
    redovi = pd.util.hash_pandas_object(katalog[["katalog_id", "lyrics"]], index=False)
    return hashlib.sha256(redovi.to_numpy().tobytes()).hexdigest()


def napravi_sbert() -> dict:
    """Kodiraj originalne stihove jednom. IndexFlatIP cuva i same vektore."""
    import numpy as np
    from mrvectorbeat.search.sbert import SBERT
    from mrvectorbeat.search.sbert.faiss import napravi_faiss

    katalog = ucitaj_katalog()
    potpis = _potpis_stihova(katalog)
    if SBERT_PATH.exists():
        with SBERT_PATH.open("rb") as source:
            sacuvan = pickle.load(source)
        if sacuvan["potpis"] == potpis:
            return sacuvan

    if katalog.empty or katalog["lyrics"].isna().any():
        raise ValueError("SBERT zahteva neprazan katalog sa stihovima za svaku pesmu.")
    model = SBERT()
    redovi, tekstovi = pd.factorize(katalog["lyrics"])
    delovi = []
    for i in range(0, len(tekstovi), 512):
        delovi.append(model.encode(tekstovi[i:i + 512]))
        print(f"SBERT: {min(i + 512, len(tekstovi))}/{len(tekstovi)} tekstova", flush=True)
    vektori = np.concatenate(delovi)[redovi]
    artefakt = {"potpis": potpis, "ids": katalog["katalog_id"].tolist(),
                "indeks": napravi_faiss(vektori)}
    _snimi_pickle(artefakt, SBERT_PATH)
    return artefakt


def ucitaj_sbert() -> "SBERT":
    """Samo citanje indeksa. Model za upite se ucitava tek kada zatreba."""
    from mrvectorbeat.search.sbert import SBERT

    if not SBERT_PATH.exists():
        raise FileNotFoundError("SBERT indeks nije pripremljen. " + PRIPREMI_HIBRID)
    with SBERT_PATH.open("rb") as source:
        artefakt = pickle.load(source)
    katalog = ucitaj_katalog()
    if artefakt["potpis"] != _potpis_stihova(katalog):
        raise ValueError("SBERT indeks ne odgovara katalogu. " + PRIPREMI_HIBRID)
    return SBERT.iz_indeksa(artefakt["indeks"], artefakt["ids"], _porodice_za_smisao(katalog))


def napravi_faiss_word2vec():
    """Iskoristi vec obucene i normalizovane Word2Vec vektore."""
    from mrvectorbeat.search.sbert.faiss import napravi_faiss

    model = napravi_semantiku()
    try:
        return ucitaj_faiss_word2vec()
    except (FileNotFoundError, ValueError):
        indeks = napravi_faiss(model.vektori_pesama)
        _snimi_pickle({"izvor": SEMANTIKA_PATH.stat().st_mtime_ns, "indeks": indeks},
                      W2V_FAISS_PATH)
        return indeks


def ucitaj_faiss_word2vec():
    if not W2V_FAISS_PATH.exists():
        raise FileNotFoundError("Word2Vec FAISS indeks nije pripremljen. " + PRIPREMI_HIBRID)
    with W2V_FAISS_PATH.open("rb") as source:
        artefakt = pickle.load(source)
    if artefakt["izvor"] != SEMANTIKA_PATH.stat().st_mtime_ns:
        raise ValueError("Word2Vec FAISS indeks je zastareo. " + PRIPREMI_HIBRID)
    return artefakt["indeks"]


def napravi_rag_korpus() -> None:
    """Gradi korpus za AI DJ Bot-a i snima ga u artifacts/."""
    pass


def ucitaj_rag_korpus() -> None:
    """Cita gotov RAG korpus iz artifacts/."""
    pass


def _izvori_hibrida():
    putanje = (KATALOG_PATH, TOKENI_PATH, INDEKS_PATH, QRELS_PATH, EVALUACIJA_PATH,
               SEMANTIKA_PATH, W2V_FAISS_PATH, SBERT_PATH)
    return tuple(p.stat().st_mtime_ns for p in putanje)


def napravi_hibrid_evaluaciju() -> dict:
    """Izmeri jednom nad pripremljenim indeksima za obe grupe upita."""
    from mrvectorbeat.search.sbert.merenje import izmeri

    try:
        return ucitaj_hibrid_evaluaciju()
    except (FileNotFoundError, ValueError):
        pass
    izvori = _izvori_hibrida()
    tabele = izmeri(ucitaj_katalog(), ucitaj_qrels(), ucitaj_evaluaciju(),
                    ucitaj_sbert(), ucitaj_semantiku(), ucitaj_faiss_word2vec())
    if izvori != _izvori_hibrida():
        raise ValueError("Ulazni podaci su promenjeni tokom merenja. " + PRIPREMI_HIBRID)
    _snimi_pickle({"izvori": izvori, "tabele": tabele}, HIBRID_PATH)
    return tabele


def ucitaj_hibrid_evaluaciju() -> dict:
    """Cita gotove metrike i vremena, bez ucitavanja modela ili merenja."""
    if not HIBRID_PATH.exists():
        raise FileNotFoundError("Merenje nije pripremljeno. " + PRIPREMI_HIBRID)
    with HIBRID_PATH.open("rb") as source:
        artefakt = pickle.load(source)
    if artefakt["izvori"] != _izvori_hibrida():
        raise ValueError("Merenje je zastarelo. " + PRIPREMI_HIBRID)
    return artefakt["tabele"]


def napravi_autoplay() -> dict:
    """Prebroj i izmeri prelaze na celoj istoriji slusanja."""
    from mrvectorbeat.markovljev_lanac import MarkovljevLanac

    istorija = pd.read_csv(ISTORIJA_PATH, usecols=["korisnik", "track_id", "vreme"],
                           dtype={"korisnik": str, "track_id": str})
    if istorija.isna().any().any():
        raise ValueError("Istorija mora imati korisnika, pesmu i vreme za svako slusanje.")
    istorija["vreme"] = pd.to_datetime(istorija["vreme"])
    # Za slusanja u istom minutu zadrzavamo redosled iz CSV-a.
    istorija = istorija.sort_values("vreme", kind="stable")
    sekvence = istorija.groupby("korisnik", sort=False)["track_id"].agg(list).tolist()
    model = MarkovljevLanac(sekvence)
    artefakt = {"model": model, "metrike": model.izmeri(sekvence),
                "broj_prelaza": len(istorija) - len(sekvence)}
    _snimi_pickle(artefakt, AUTOPLAY_PATH)
    return artefakt


def ucitaj_autoplay() -> dict:
    """Ucitaj Markovljev lanac i rezultate merenja."""
    if not AUTOPLAY_PATH.exists():
        raise FileNotFoundError("Pokreni: python -m scripts.pripremi --samo-autoplay")
    with AUTOPLAY_PATH.open("rb") as source:
        return pickle.load(source)
