# MrVectorbeat

Pocetni projekat za predmet Uvod u pronalazenje informacija. Tokom
semestra, korak po korak, pravite sopstveni muzicki pretrazivac nalik
Spotify-ju.

Algoritme pisete sami. Gotove biblioteke koristite samo tamo gde to kaze
specifikacija.

## Sta dobijate

Aplikacija se vec pokrece: bocni meni i sve strane postoje, ali su strane
prazne. Na svakoj strani u `app.py` stoji komentar `Koristi:` - koje
gotove funkcije tu mozete koristiti.

| Fajl | Sta je |
|---|---|
| `app.py` | sablon aplikacije - meni, prazne strane, funkcije za ucitavanje modela |
| `mrvectorbeat/pipeline.py` | sablon - prazne funkcije `napravi_X()` / `ucitaj_X()` za svaki model |
| `scripts/pripremi.py` | sablon - poziva sve `napravi_X()` redom, jednom, pre pokretanja aplikacije |
| `mrvectorbeat/prikaz.py` | GOTOV - izgled aplikacije (CSS, logo, kartice za rezultate) |
| `data/` | podaci (videti ispod) |
| `mrvectorbeat/__init__.py`, `scripts/__init__.py` | prazni fajlovi koji oznacavaju fasciklu kao Python paket - zbog njih radi `from mrvectorbeat import ...` i `python -m scripts.pripremi`. Ne brisati; svoje module stavljajte u `mrvectorbeat/` pored `pipeline.py`. |

Imena funkcija u sablonima, njihovi parametri i ono sto vracaju su samo
PREDLOG - menjajte ih, dodajte nove ili izbacite one koje vam ne trebaju.
Sve ostale module sa algoritmima (u `mrvectorbeat/`) pravite sami: kako ce se
zvati i sta ce biti u kom fajlu, odlucujete vi.

## Zahtevi

- Python 3.12 (proveravano na 3.12; moze i 3.13). Na starijim
  verzijama se biblioteke iz requirements.txt ne mogu instalirati.
- NVIDIA GPU nije obavezan, ali ubrzava rad sa neuronskim mrezama
- Ollama - za stranu AI DJ Bot
- Internet pri prvom pokretanju: neke biblioteke tada preuzimaju modele
  i recnike

## Instalacija

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m nltk.downloader wordnet
```

Opciono, GPU (NVIDIA): torch iz requirements.txt je CPU verzija. CUDA verzija:
```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 --force-reinstall
```

Ollama (za AI DJ Bot-a): instalirati sa https://ollama.com, pa
```bash
ollama pull llama3.2:3b
```

PyCharm: kao interpreter projekta izaberite `.venv` (Add Interpreter ->
Add Local Interpreter -> Select existing -> `.venv\Scripts\python.exe`).
Inace PyCharm ne vidi instalirane biblioteke i podvlaci importe crveno.

## Podaci

| Fajl | Sta je | Koristi se |
|---|---|---|
| `data/spotify_songs.csv` | katalog pesama sa stihovima i audio-osobinama (Kaggle "Spotify Songs") | sve strane |
| `data/qrels.csv` | test upiti sa ocenama relevantnosti (`skup`, `upit`, `track_id`, `ocena`, `tipfeler`) | Evaluacija, Jezicki model, Hibridna pretraga |
| `data/music4all_istorija.csv` | istorija slusanja (`korisnik`, `track_id`, `vreme`), samo za pesme iz kataloga | Autoplay |

Graf izvodjaca i Wikipedia tekstove za AI DJ Bot-a pravi vas crawler.

Strana **Izvodjaci** prikazuje uticaj iz artefakta `artifacts/rangovi.pkl`.
PageRank se racuna nad celim prikupljenim grafom, ukljucujuci zanrove, albume
i izdavacke kuce; tek zatim se izdvajaju izvodjaci iz kataloga. Pored ocene
prikazuje se broj razlicitih stranica koje upucuju na izvodjaca.
Izabrano je `d = 0.85`: veze prenose najveci deo ranga, a nasumicni skokovi
ublazavaju zadrzavanje ranga u zatvorenim krugovima. Prikazane ocene nisu
ponovo normalizovane samo preko izvodjaca.

`rangovi.pkl` cuva tabelu izvodjaca sa njihovim ocenama i brojem ulaznih veza,
uz parametre i metapodatke pripreme. Recnik PageRank ocena svih stranica koristi
se samo tokom racunanja i ne cuva se u artefaktu. Stariji format osvezi komandom
`python -m scripts.pripremi --samo-rangovi`.

Uz vec pripremljen katalog, seedovi i graf pripremaju se komandom
`python -m scripts.pripremi --samo-graf-seed`, a uticaj komandom
`python -m scripts.pripremi --samo-rangovi`. Druga komanda ne pokrece crawler.
Puna priprema poziva oba koraka redom. Aplikacija samo ucitava gotov artefakt.

Seedovi se prvo proveravaju grupnim Wikipedia API upitima za najvise 10 imena;
samo nereseni ili dvosmisleni slucajevi idu na dodatnu pretragu. Napredak se
cuva u `artifacts/seed.progress.parquet` posle svake grupe i pri prekidu rada.
Ponovno pokretanje nastavlja od zavrsenih imena, ukljucujuci proverena imena
bez rezultata. Zavrsni `seed.parquet` i dalje ima samo `artist_name` i `seed`,
a zamenjuje se tek kada se obradi ceo katalog.

HTML se preuzima serijski, sa najvise 10 stranica po izvodjacu. Svi HTTP
zahtevi, ukljucujuci seed API, robots.txt i svaki korak preusmeravanja, dele
isto zakljucavanje. Od zavrsetka jednog zahteva do pocetka sledeceg prolazi
najmanje jedna sekunda (`REQUEST_INTERVAL_SECONDS = 1.0` u crawler.py).
Trajna `requests.Session` ponovo koristi HTTP veze. Uspesno preuzete stranice
i `robots.txt` ostaju u `artifacts/crawler_pages/` i citaju se sa diska;
citanje iz kesa ne ceka pauzu za HTTP. Privremena opcija `--html-workers`
i paralelni obilazak su uklonjeni.

Kada su HTML stranice vec preuzete, graf se moze napraviti direktno iz kesa:

```bash
python -c "from mrvectorbeat.pipeline import napravi_graf; napravi_graf(cache_only=True)"
```

## Po smislu

Ako su katalog, tokeni, pozicioni indeks i evaluacija iz prvog dela vec
pripremljeni, sve cetiri kartice mogu se pripremiti jednom komandom.

```bash
python -m scripts.pripremi --samo-hibrid
```

Ovaj korak je deo i pune pripreme. Koristi postojeci Word2Vec model i
BM25 parametre iz evaluacije. SBERT (`all-MiniLM-L6-v2`) dobija originalne
stihove i cita do 256 tokena. Jednaki tekstovi se kodiraju jednom, a svaki
red kataloga zadrzava svoj ID. Za prenos sa drugog racunara moze se
pokrenuti `python -m scripts.pripremi --samo-sbert` nad istim katalogom i
preneti `artifacts/sbert_faiss.pkl` pre pokretanja `--samo-hibrid`.

Fajlovi `sbert_faiss.pkl` i `word2vec_faiss.pkl` sadrze tacne FAISS
indekse sa normalizovanim vektorima. U `hibrid_evaluacija.pkl` cuvaju se
metrike i poredjenje sa NumPy pretragom. Priprema ponovo koristi vazece
artefakte. Aplikacija kodira samo upit.

Na strani **Po smislu** isti upit vazi za Word2Vec, SBERT i hibridnu
pretragu. RRF sabira doprinose do 100 porodica po listi prema formuli
`1 / (k + mesto)`. Ako obe liste sadrze istu pesmu, prikazuje se verzija
iz BM25 liste uz oba mesta. Klizac utice samo na prikazani RRF poredak.
Kartica **Merenje** prikazuje rezultate za fiksno `k = 60`, posebno za
`poznata_stavka` i `tema`.

## Autoplay

Komanda `python -m scripts.pripremi --samo-autoplay` priprema Markovljev
lanac iz `data/music4all_istorija.csv` i cuva ga u `artifacts/autoplay.pkl`.
Svaki par uzastopnih pesama istog korisnika je jedan primer. Kod jednakih
vremena slusanja koristi se redosled iz CSV-a.

Hit-rate@1, hit-rate@3 i MRR mere se na istim prelazima koje je model
prebrojao. Za merenje na odvojenim sekvencama koristi `model.izmeri(sekvence)`.

```python
from mrvectorbeat.pipeline import ucitaj_autoplay

autoplay = ucitaj_autoplay()
model = autoplay["model"]
print(model.predlozi("6bTn1ovliI0OkjUNkiMBJq", k=3))
print(autoplay["metrike"])
```

## Pokretanje

Kada su modeli pripremljeni, iz korena projekta pokreni

```powershell
streamlit run app.py
```

Komanda `streamlit` koristi Python u kom je instaliran Streamlit. U tom
okruzenju treba da budu i zavisnosti iz `requirements.txt`. Na Windowsu
je dostupan i `.\pokreni.cmd` za pokretanje preko `.venv` u projektu ili
`..\.venv` u roditeljskom direktorijumu.

Prvo se grade modeli (jednom, i posle svake izmene koda koji ih gradi) -
sve se cuva u `artifacts/`:
```bash
python -m scripts.pripremi
```

U PyCharm-u koristi terminal za komandu `streamlit run app.py`. Direktno
pokretanje `python app.py` ne pokrece Streamlit server.

Ideja: modeli se grade JEDNOM (`napravi_X()` u `pripremi.py`), a
aplikacija ih samo ucitava (`ucitaj_X()` u `app.py`). Nista se ne gradi
iznova pri svakom kliku.

Vazno: u `.streamlit/config.toml` je `fileWatcherType = "none"` (inace
Streamlit u konzoli pada na transformers modulima), pa se aplikacija posle
SVAKE izmene koda mora rucno zaustaviti (Ctrl+C) i ponovo pokrenuti.

Katalog i Wikipedia tekstovi su na engleskom, pa i upiti treba da budu
na engleskom.
