<div align="center">

<img src="docs/assets/logo.svg" alt="AI Movie Search logo: a film frame under a magnifying glass that holds three nearest-neighbour points" width="120">

# AI Movie Search

**Describe a plot in plain English and get the films that match it.**<br>
Semantic search over 9,999 IMDb storylines with GTE embeddings and a FAISS vector index.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-IndexFlatIP-0467DF?logo=meta&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/embeddings-GTE--base%20768d-FFB000?logo=huggingface&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-3NF%20schema-003B57?logo=sqlite&logoColor=white)
![Apple Silicon](https://img.shields.io/badge/runs%20on-MPS%20%7C%20CPU-555555?logo=apple&logoColor=white)

[Overview](#overview) · [How it works](#how-it-works) · [Performance](#performance) · [Quick start](#quick-start) · [Database](#database-design) · [Project layout](#project-layout) · [Team](#team)

</div>

<p align="center">
  <img src="docs/assets/ui-search.png" alt="Searching 'a young man stranded at sea in a lifeboat with a bengal tiger' returns Life of Pi, The Red Turtle, All Is Lost, Lifeboat and Nine Lives with posters" width="860">
</p>

---

## Overview

Keyword search fails when you remember a story but not its name. AI Movie Search turns every synopsis into a 768-dimensional embedding once, stores them in a FAISS index, and at query time embeds your description and returns its nearest neighbours by cosine similarity.

| | |
|---|---|
| **Search** | Free-text storyline → top-k similar films, with a similarity score per result |
| **Embeddings** | [`Alibaba-NLP/gte-base-en-v1.5`](https://huggingface.co/Alibaba-NLP/gte-base-en-v1.5), 768-d, L2-normalised |
| **Vector store** | FAISS `IndexFlatIP`: exact inner-product search, which equals cosine on unit vectors |
| **Metadata** | SQLite in third normal form, with many-to-many genre, category, character and job tables |
| **UI** | Streamlit, with TMDB posters, spell correction and nine pages |
| **Hardware** | Apple Silicon (MPS) or any CPU |

**Some real queries and their top three hits** (from [`benchmarks/results.json`](benchmarks/results.json)):

| Query | #1 | #2 | #3 |
|---|---|---|---|
| *a young man stranded at sea in a lifeboat with a bengal tiger* | Life of Pi · 0.70 | The Red Turtle · 0.56 | All Is Lost · 0.52 |
| *a hobbit sets out on a journey to destroy a powerful evil ring* | LOTR: The Fellowship of the Ring · 0.79 | The Lord of the Rings (1978) · 0.72 | LOTR: The Return of the King · 0.69 |
| *a shark terrorizes a small beach town during summer* | Shark Night · 0.66 | Jaws 2 · 0.62 | Jaws · 0.61 |
| *toys come to life when their owner leaves the room* | Toy Story 3 · 0.62 | Jingle Jangle · 0.61 | Toy Story · 0.58 |

None of these queries shares a title word with its top answer: the match is on meaning, not keywords.

## How it works

### Architecture

FAISS is the only vector store at runtime. SQLite holds the metadata, and the app joins the two by IMDb id.

```mermaid
flowchart LR
    U(["User storyline"]) --> SP["Spell check<br/>pyspellchecker"]
    SP --> ENC["GTE-base encoder<br/>768-d, normalised"]
    ENC -- "query vector" --> FAISS[("FAISS IndexFlatIP<br/>faiss_gte_index.bin<br/>9,999 × 768")]
    FAISS -- "row ids + cosine scores" --> MAP["faiss_titles.json<br/>row → IMDb id"]
    MAP -- "tt-ids, ranked" --> META[("SQLite<br/>movies.sqlite<br/>metadata only")]
    META --> GRID["Streamlit results grid"]
    TMDB["TMDB API"] -- posters --> GRID
```

### Offline pipeline

Embeddings are computed once. The app never re-embeds the catalogue and never reads vectors from SQLite.

```mermaid
flowchart LR
    CSV["IMDb CSV + title.principals.tsv"] --> B["MSIC/build_db.py<br/>normalise to 3NF"]
    B --> DB[("movies.sqlite")]
    DB --> R["MSIC/rebuild.py<br/>GTE-encode every synopsis"]
    R --> V[("storyline_vector table")]
    V --> F["build_faiss_index.py"]
    F --> IDX[("faiss_gte_index.bin")]
    F --> IDS[("faiss_titles.json")]
```

### One search, step by step

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant M as GTE model
    participant F as FAISS
    participant DB as SQLite (cached)
    participant T as TMDB

    User->>UI: "a hobbit sets out to destroy a ring"
    UI->>UI: spell-correct ("Did you mean …?")
    UI->>M: encode(query, normalize=True)
    M-->>UI: 1 × 768 float32
    UI->>F: search(q, k)
    F-->>UI: ids[k], scores[k]
    UI->>DB: metadata.reindex(titles[ids])
    DB-->>UI: title, year, rating, genres, synopsis
    UI->>T: poster lookup (cached per title)
    T-->>UI: poster URLs
    UI-->>User: ranked grid + similarity %
```

**Why `IndexFlatIP`?** The vectors are unit length, so inner product equals cosine similarity. At about 10k vectors exact search takes under 1 ms, so an approximate index would only lose recall. The [scaling chart](#performance) shows where switching to HNSW starts to pay off.

<p align="center">
  <img src="docs/assets/ui-details.png" alt="Results for the hobbit query: three Lord of the Rings films and The Hobbit, with the details panel showing IMDb rating 8.8, ratings count and 79% similarity" width="860">
</p>

## Performance

All numbers come from [`benchmarks/benchmark.py`](benchmarks/benchmark.py), run on an Apple Silicon Mac with FAISS 1.16 and one CPU thread for search. Raw results are in [`benchmarks/results.json`](benchmarks/results.json).

| Metric | Result |
|---|---|
| Vector load at startup | **1,440 ms → 4.9 ms** (about 300× faster) after dropping the SQLite vector read |
| FAISS search, top-25 over 9,999 × 768 | **0.71 ms** median |
| FAISS results vs. brute-force cosine | **100 %** identical top-25 (exact search) |
| End-to-end query, excluding posters | **≈ 18 ms**, of which 17.5 ms is the GTE encoder on MPS |

<p align="center">
  <img src="docs/assets/bench-startup.svg" alt="Bar chart: loading vectors at startup took 1,440 ms from SQLite plus FAISS before and 4.85 ms from the FAISS index only after" width="720">
</p>

<p align="center">
  <img src="docs/assets/bench-search.svg" alt="Bar chart: per-query search time, scikit-learn cosine_similarity 8.4 ms, NumPy dot 0.68 ms, FAISS IndexFlatIP 0.71 ms" width="720">
</p>

At this size FAISS's flat index runs at the same speed as a well-written NumPy dot product, and both are about 12× faster than `sklearn.cosine_similarity`. FAISS earns its place through the next chart: the same API scales to HNSW or IVF indexes without changing the app.

<p align="center">
  <img src="docs/assets/bench-breakdown.svg" alt="Bar chart: spell check 0.04 ms, GTE encode 17 ms, FAISS search 0.65 ms, metadata lookup 0.04 ms" width="720">
</p>

<p align="center">
  <img src="docs/assets/bench-scaling.svg" alt="Line chart: exact IndexFlatIP latency grows linearly from 0.7 ms at 10k to 27 ms at 200k vectors, while IndexHNSWFlat stays under 1 ms with recall@10 of at least 0.98" width="720">
</p>

Above roughly 50k vectors, `IndexHNSWFlat` (M = 32, efSearch = 128) keeps queries under 1 ms with recall@10 of at least 0.98. The scaling corpora are built from the real GTE vectors (blends of two real rows plus noise), not from uniform random vectors, which are a known worst case for graph indexes.

Reproduce:

```bash
python benchmarks/benchmark.py              # everything, writes results.json and the SVGs
python benchmarks/benchmark.py --no-model   # skip the encoder breakdown
```

## Quick start

### Prerequisites

- Python 3.10+
- About 550 MB of disk for the GTE model (downloaded on first run)
- Optional: a free [TMDB API key](https://www.themoviedb.org/settings/api) for posters

### Install and run

```bash
git clone https://github.com/rcamacho11/AIMovieSerch-main.git
cd AIMovieSerch-main
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export TMDB_API_KEY=your_key   # optional; without it posters show a placeholder
streamlit run main.py
```

Open http://localhost:8501. The first run downloads the model; later runs load it from the local cache.

`TMDB_API_KEY` can also go in `.streamlit/secrets.toml`, which is git-ignored.

### Rebuilding the index

`faiss_gte_index.bin` and `faiss_titles.json` are committed. If you re-embed the synopses (`MSIC/rebuild.py`), regenerate both:

```bash
python build_faiss_index.py
```

If either file is missing, the app builds them on first start.

## App pages

| Page | What it does | SQL highlights |
|---|---|---|
| 🎬 Storyline search | Semantic search (FAISS) | metadata joins |
| 🎭 Browse by genre | Films in a genre, best rated first | M:N join + `GROUP_CONCAT` |
| ⭐ Top rated | Rating threshold + limit | parameterised filter |
| 📅 By year | Films from one release year | `SELECT DISTINCT` |
| 📈 Most popular | Sorted by number of ratings | `ORDER BY … LIMIT` |
| 📝 Synopsis CRUD | Create, read, update, delete synopses | `INSERT` / `UPDATE` / `DELETE` |
| ⚠️ Data quality | Missing synopses, ratings and genres | anti-join `LEFT JOIN … IS NULL` |
| 📊 Analytics | Multi-genre films, above-average year and rating | `HAVING`, scalar subqueries |
| 🎲 Random | One random film | `ORDER BY RANDOM()` |

## Database design

```mermaid
erDiagram
    title ||--o| release_year : has
    title ||--o| rating : has
    title ||--o| num_ratings : has
    title ||--o| synopsis : has
    title ||--o{ movie_genre : ""
    genre_ref ||--o{ movie_genre : ""
    title ||--o{ movie_category : ""
    category_ref ||--o{ movie_category : ""
    title ||--o{ movie_character : ""
    character_ref ||--o{ movie_character : ""
    title ||--o{ movie_job : ""
    job_ref ||--o{ movie_job : ""

    title {
        TEXT Title PK "IMDb tt-id"
        TEXT Primary_Title
    }
    synopsis {
        INT id PK
        TEXT Title FK
        TEXT Synopsis
    }
    rating {
        INT id PK
        TEXT Title FK
        REAL IMDb_Rating
    }
    genre_ref {
        INT GenreID PK
        TEXT GenreName UK
    }
    movie_genre {
        TEXT Title PK, FK
        INT GenreID PK, FK
    }
```

<details>
<summary>Original course diagrams (relational schema, ERD, use cases)</summary>

<p align="center"><img src="relational_schema.png" alt="Relational schema" width="760"></p>
<p align="center"><img src="movie_erd_tree.png" alt="Entity relationship diagram" width="760"></p>
<p align="center"><img src="use_case_diagram.png" alt="Use case diagram" width="760"></p>

</details>

## Project layout

```
AIMovieSerch-main/
├── main.py                  Streamlit app: search + 8 SQL pages
├── build_faiss_index.py     storyline_vector → faiss_gte_index.bin + faiss_titles.json
├── faiss_gte_index.bin      FAISS IndexFlatIP (9,999 × 768)
├── faiss_titles.json        FAISS row → IMDb id
├── movies.sqlite            metadata (3NF)
├── MSIC/
│   ├── build_db.py          CSV/TSV → normalised SQLite
│   ├── rebuild.py           GTE-encode all synopses
│   └── erd_diagram.py       ERD generator
├── benchmarks/
│   ├── benchmark.py         startup, search, breakdown and scaling benchmarks
│   └── results.json
└── docs/assets/             logo, charts, screenshots
```

## Design notes and limitations

- **Exact search by choice.** At 10k vectors brute force is faster than building a graph and gives perfect recall. Swapping in `IndexHNSWFlat` is a one-line change in `build_faiss_index.py`.
- **The encoder is the bottleneck.** About 95 % of query time is the transformer. Batching or a smaller model (e.g. MiniLM) would matter more than any index change.
- **CRUD and the index.** Editing a synopsis on the 📝 page updates SQLite but not its embedding until you re-run `MSIC/rebuild.py` and `build_faiss_index.py`.
- **Posters** are matched by title on TMDB, so obscure or episode titles can show a placeholder.

## Team

Built for **CSE 111 (Database Systems)** by Richard Camacho, Akshaya Natarajan and Ailisha Shukla.
