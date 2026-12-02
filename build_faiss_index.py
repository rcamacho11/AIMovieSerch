"""
Build the FAISS index used by the storyline search.

The app never reads embeddings from SQLite at runtime. This script exports the
`storyline_vector` table once into two files:

    faiss_gte_index.bin   IndexFlatIP over L2-normalised 768-d GTE vectors
    faiss_titles.json     row i of the index -> IMDb title id (e.g. "tt0111161")

Run it again after re-embedding (MSIC/rebuild.py):

    python build_faiss_index.py
"""

import json
import sqlite3
import sys

import faiss
import numpy as np

DB_PATH = "movies.sqlite"
INDEX_PATH = "faiss_gte_index.bin"
TITLES_PATH = "faiss_titles.json"


def build_index(db_path: str = DB_PATH, index_path: str = INDEX_PATH, titles_path: str = TITLES_PATH):
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.execute("SELECT * FROM storyline_vector ORDER BY rowid;")
        rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        raise RuntimeError("storyline_vector is empty: run MSIC/rebuild.py first.")

    titles = [r[0] for r in rows]
    vectors = np.asarray([r[1:] for r in rows], dtype=np.float32)
    faiss.normalize_L2(vectors)  # inner product == cosine similarity

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    faiss.write_index(index, index_path)
    with open(titles_path, "w") as f:
        json.dump(titles, f)

    return index, titles


if __name__ == "__main__":
    db = sys.argv[1] if len(sys.argv) > 1 else DB_PATH
    index, titles = build_index(db)
    print(f"Wrote {INDEX_PATH} ({index.ntotal} vectors, d={index.d}) and {TITLES_PATH}")
