"""
Benchmarks for the README.

    python benchmarks/benchmark.py            # all benchmarks (needs the GTE model for the latency breakdown)
    python benchmarks/benchmark.py --no-model # skip the end-to-end breakdown

Writes benchmarks/results.json and the SVG charts in docs/assets/.
Run from the repo root.
"""

import argparse
import json
import os
import platform
import sqlite3
import statistics
import sys
import time

import faiss
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from build_faiss_index import INDEX_PATH, TITLES_PATH  # noqa: E402

DB_PATH = "movies.sqlite"
OUT_JSON = "benchmarks/results.json"
ASSETS = "docs/assets"

faiss.omp_set_num_threads(1)  # the app runs single-threaded (see main.py)


def timed(fn, repeat):
    out = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return statistics.median(out)


# ---------------------------------------------------------------- startup
def bench_startup(repeat=5):
    def old_path():
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("SELECT * FROM storyline_vector;", conn)
        conn.close()
        v = df.drop(columns=["Title"]).to_numpy(dtype=np.float32)
        v /= np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)
        faiss.read_index(INDEX_PATH)  # old code loaded both

    def new_path():
        faiss.read_index(INDEX_PATH)
        with open(TITLES_PATH) as f:
            json.load(f)

    return {
        "sqlite_vectors_plus_faiss_s": timed(old_path, repeat),
        "faiss_only_s": timed(new_path, repeat),
    }


# ---------------------------------------------------------------- per-query search
def bench_search(index, n_queries=200, k=25):
    from sklearn.metrics.pairwise import cosine_similarity

    xb = index.reconstruct_n(0, index.ntotal)
    rng = np.random.default_rng(0)
    q = xb[rng.choice(len(xb), n_queries, replace=False)] + rng.normal(0, 0.01, (n_queries, xb.shape[1])).astype(np.float32)
    faiss.normalize_L2(q)

    def per_query(fn):
        ts = []
        for i in range(n_queries):
            qi = q[i : i + 1]
            t = time.perf_counter()
            fn(qi)
            ts.append(time.perf_counter() - t)
        return statistics.median(ts) * 1000

    def sk(qi):
        s = cosine_similarity(qi, xb)[0]
        np.argsort(-s)[:k]

    def np_dot(qi):
        s = xb @ qi[0]
        idx = np.argpartition(-s, k)[:k]
        idx[np.argsort(-s[idx])]

    # exactness check: FAISS flat == brute force
    _, I = index.search(q, k)
    exact = np.argsort(-(q @ xb.T), axis=1)[:, :k]
    agree = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(I, exact)]))

    return {
        "n_vectors": int(index.ntotal),
        "k": k,
        "sklearn_cosine_ms": per_query(sk),
        "numpy_dot_ms": per_query(np_dot),
        "faiss_flat_ip_ms": per_query(lambda qi: index.search(qi, k)),
        "faiss_vs_bruteforce_overlap": agree,
    }


# ---------------------------------------------------------------- scaling (synthetic)
def _synthetic_like(real, n, rng):
    """New vectors on the same manifold as the real GTE embeddings: blend two real rows + small noise."""
    a = real[rng.integers(0, len(real), n)]
    b = real[rng.integers(0, len(real), n)]
    w = rng.uniform(0.6, 1.0, (n, 1)).astype(np.float32)
    x = w * a + (1 - w) * b + rng.normal(0, 0.02, a.shape).astype(np.float32)
    faiss.normalize_L2(x)
    return x


def bench_scaling(real, sizes=(10_000, 25_000, 50_000, 100_000, 200_000), k=10, n_queries=200):
    rng = np.random.default_rng(1)
    d = real.shape[1]
    rows = []
    xb_all = _synthetic_like(real, max(sizes), rng)
    q = _synthetic_like(real, n_queries, rng)
    for n in sizes:
        xb = xb_all[:n]
        flat = faiss.IndexFlatIP(d)
        flat.add(xb)
        hnsw = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efConstruction = 80
        faiss.omp_set_num_threads(os.cpu_count() or 1)
        hnsw.add(xb)
        faiss.omp_set_num_threads(1)
        hnsw.hnsw.efSearch = 128

        def lat(index):
            ts = []
            for i in range(n_queries):
                t = time.perf_counter()
                index.search(q[i : i + 1], k)
                ts.append(time.perf_counter() - t)
            return statistics.median(ts) * 1000

        _, gt = flat.search(q, k)
        _, hi = hnsw.search(q, k)
        recall = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(gt, hi)]))
        rows.append({"n": n, "flat_ms": lat(flat), "hnsw_ms": lat(hnsw), "hnsw_recall_at_10": recall})
        print(f"  scaling n={n:>7}: {rows[-1]}")
    return rows


# ---------------------------------------------------------------- end-to-end breakdown
def bench_breakdown(index, titles, repeat=20):
    import torch
    from sentence_transformers import SentenceTransformer
    from spellchecker import SpellChecker

    torch.set_num_threads(1)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer("Alibaba-NLP/gte-base-en-v1.5", trust_remote_code=True, device=device)
    spell = SpellChecker()

    conn = sqlite3.connect(DB_PATH)
    meta = pd.read_sql_query(
        "SELECT t.Title, t.Primary_Title, s.Synopsis FROM title t LEFT JOIN synopsis s ON t.Title = s.Title", conn
    ).drop_duplicates("Title").set_index("Title", drop=False)
    conn.close()

    query = "a young man stranded at sea in a lifeboat with a bengal tiger"
    model.encode([query], normalize_embeddings=True)  # warm-up

    def spellcheck():
        [spell.correction(w) for w in query.split()]

    vec = model.encode([query], normalize_embeddings=True).astype(np.float32)
    _, I = index.search(vec, 25)

    stages = {
        "Spell check": timed(spellcheck, repeat) * 1000,
        f"GTE encode ({device})": timed(lambda: model.encode([query], normalize_embeddings=True), repeat) * 1000,
        "FAISS search": timed(lambda: index.search(vec, 25), repeat) * 1000,
        "Metadata lookup": timed(lambda: meta.reindex(titles[I[0]]), repeat) * 1000,
    }

    examples = {}
    for qtext in [
        query,
        "a hobbit sets out on a journey to destroy a powerful evil ring",
        "toys come to life when their owner leaves the room",
        "a shark terrorizes a small beach town during summer",
    ]:
        v = model.encode([qtext], normalize_embeddings=True).astype(np.float32)
        D, I2 = index.search(v, 3)
        examples[qtext] = [
            {"title": str(meta.loc[titles[i], "Primary_Title"]), "score": round(float(s), 3)} for i, s in zip(I2[0], D[0])
        ]
    return {"device": device, "stages_ms": stages, "examples": examples}


# ---------------------------------------------------------------- charts
BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2 (validated)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title, subtitle=None):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold", pad=22 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK2, fontsize=9.5)


def _hbar(path, labels, values, unit, title, subtitle, highlight):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 0.6 * len(labels) + 1.3), dpi=110)
    colors = [BLUE if i == highlight else "#b9cde6" for i in range(len(labels))]
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=colors, height=0.55)
    ax.set_yticks(y, labels, color=INK, fontsize=10.5)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xticks([])
    vmax = max(values)
    for yi, v in zip(y, values):
        ax.text(v + vmax * 0.01, yi, f"{v:,.2f} {unit}" if v < 10 else f"{v:,.0f} {unit}", va="center", color=INK, fontsize=10)
    ax.set_xlim(0, vmax * 1.22)
    _style(ax, title, subtitle)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def _scaling_chart(path, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = [r["n"] / 1000 for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=110)
    ax.plot(n, [r["flat_ms"] for r in rows], color=BLUE, lw=2, marker="o", ms=6)
    ax.plot(n, [r["hnsw_ms"] for r in rows], color=ORANGE, lw=2, marker="o", ms=6)
    ax.text(n[-1], rows[-1]["flat_ms"], "  IndexFlatIP (exact, used today)", color=INK, va="center", fontsize=9.5)
    ax.text(n[-1], rows[-1]["hnsw_ms"], f"  IndexHNSWFlat (recall@10 ≥ {min(r['hnsw_recall_at_10'] for r in rows):.2f})", color=INK, va="center", fontsize=9.5)
    ax.axvline(10, color=INK2, lw=1, ls=":")
    ax.text(10.8, ax.get_ylim()[1] * 0.92, "this dataset (≈10k)", color=INK2, fontsize=9)
    ax.set_xlabel("Corpus size (thousands of 768-d vectors)", color=INK2)
    ax.set_ylabel("Median query latency (ms)", color=INK2)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, n[-1] * 1.55)
    ax.set_ylim(bottom=0)
    _style(ax, "Room to grow: exact vs. approximate FAISS search", "Corpora grown from the real GTE vectors, k = 10, one CPU thread")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def make_charts(res):
    os.makedirs(ASSETS, exist_ok=True)
    s = res["search"]
    _hbar(
        f"{ASSETS}/bench-search.svg",
        ["scikit-learn cosine_similarity", "NumPy dot + argpartition", "FAISS IndexFlatIP"],
        [s["sklearn_cosine_ms"], s["numpy_dot_ms"], s["faiss_flat_ip_ms"]],
        "ms",
        "Vector search time per query",
        f"Median of 200 queries, top-{s['k']} over {s['n_vectors']:,} GTE vectors (768-d), one CPU thread",
        highlight=2,
    )
    st = res["startup"]
    _hbar(
        f"{ASSETS}/bench-startup.svg",
        ["Before: SQLite vector table + FAISS", "After: FAISS index only"],
        [st["sqlite_vectors_plus_faiss_s"] * 1000, st["faiss_only_s"] * 1000],
        "ms",
        "Loading the vectors at app start",
        "Median of 5 cold loads of the 9,999 × 768 embeddings",
        highlight=1,
    )
    if "breakdown" in res:
        b = res["breakdown"]["stages_ms"]
        _hbar(
            f"{ASSETS}/bench-breakdown.svg",
            list(b.keys()),
            list(b.values()),
            "ms",
            "Where the time goes in one search",
            "Median of 20 runs; the embedding model dominates, FAISS is a rounding error",
            highlight=2,
        )
    if "scaling" in res:
        _scaling_chart(f"{ASSETS}/bench-scaling.svg", res["scaling"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-model", action="store_true")
    ap.add_argument("--no-scaling", action="store_true")
    ap.add_argument("--charts-only", action="store_true")
    args = ap.parse_args()

    if args.charts_only:
        make_charts(json.load(open(OUT_JSON)))
        sys.exit()

    index = faiss.read_index(INDEX_PATH)
    titles = np.asarray(json.load(open(TITLES_PATH)))
    res = {"machine": f"{platform.machine()} · {platform.system()} {platform.release()} · faiss {faiss.__version__}"}
    print("startup..."); res["startup"] = bench_startup()
    print("search..."); res["search"] = bench_search(index)
    if not args.no_scaling:
        print("scaling..."); res["scaling"] = bench_scaling(index.reconstruct_n(0, index.ntotal))
    if not args.no_model:
        print("breakdown..."); res["breakdown"] = bench_breakdown(index, titles)

    os.makedirs("benchmarks", exist_ok=True)
    json.dump(res, open(OUT_JSON, "w"), indent=2)
    make_charts(res)
    print(json.dumps(res, indent=2))
