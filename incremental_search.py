"""
incremental_search.py
---------------------
Watch a vector database grow WITHOUT rebuilding from scratch.

The idea (plain English):
  A vector database stores embeddings and answers one question fast:
  "given a new vector, which stored vectors are closest?"

  To answer quickly over millions of vectors, it builds a searchable
  INDEX. Rebuilding that whole index every time one new vector arrives
  would be impossibly slow. INCREMENTAL INDEXING means: just insert the
  new vector into the existing index and keep searching. No rebuild.

This script shows exactly that, step by step, with tiny readable vectors.

Run:
    pip install faiss-cpu numpy
    python incremental_search.py

Author: (your name)
"""

import numpy as np
import faiss


# ---------------------------------------------------------------------------
# 0. A tiny "embedding" faker.
#    In a real system these vectors would come from a trained model
#    (like the Word2Vec / GloVe embeddings from the last project).
#    Here we just make random vectors so the mechanics are the star.
# ---------------------------------------------------------------------------
DIM = 8            # each vector has 8 numbers (real models: 384, 768, 1536...)
rng = np.random.default_rng(42)   # fixed seed = same result every run


def make_vectors(labels):
    """Return one random unit-length vector per label, plus the labels."""
    vecs = rng.normal(size=(len(labels), DIM)).astype("float32")
    # normalise to unit length so inner-product = cosine similarity
    faiss.normalize_L2(vecs)
    return vecs


def search(index, labels, query_label, query_vec, k=3):
    """Find the k nearest stored vectors to the query and print them.

    NOTE: our vectors are RANDOM (not from a real model), so which words
    land near which is basically luck here - ignore the actual groupings.
    What matters is the MECHANICS: that search works, and that vectors
    added later are instantly findable.
    """
    scores, ids = index.search(query_vec, k)
    print(f"    nearest to '{query_label}':")
    for rank, (i, s) in enumerate(zip(ids[0], scores[0]), start=1):
        print(f"        {rank}. {labels[i]:<12} (similarity {s:+.3f})")
    print()


def line(title=""):
    print("=" * 64)
    if title:
        print(title)
        print("=" * 64)


# ---------------------------------------------------------------------------
# 1. Build the FIRST index from an initial batch of vectors.
# ---------------------------------------------------------------------------
def main():
    line("STEP 1  -  Build the initial index")
    initial_labels = [
        "apple", "banana", "mango",          # fruit-ish group
        "lion", "tiger", "wolf",             # animal-ish group
    ]
    initial_vecs = make_vectors(initial_labels)

    # IndexFlatIP = exact search by inner product (cosine, since normalised).
    # This is the searchable structure. We add our first vectors to it.
    index = faiss.IndexFlatIP(DIM)
    index.add(initial_vecs)                  # <-- vectors go INTO the index

    labels = list(initial_labels)            # keep names alongside the index
    print(f"    Index built. It now holds {index.ntotal} vectors.\n")

    # search it right away
    q_label = initial_labels[0]              # query with "apple"
    q_vec = initial_vecs[0:1]                # its own vector (shape 1 x DIM)
    search(index, labels, q_label, q_vec)

    # -----------------------------------------------------------------------
    # 2. NEW data arrives. Add it INCREMENTALLY - no rebuild.
    # -----------------------------------------------------------------------
    line("STEP 2  -  New vectors arrive -> insert WITHOUT rebuilding")
    new_labels = ["grape", "leopard", "peach"]
    new_vecs = make_vectors(new_labels)

    before = index.ntotal
    index.add(new_vecs)                      # <-- THE incremental insert
    labels += new_labels
    after = index.ntotal

    print(f"    Added {len(new_labels)} vectors incrementally.")
    print(f"    Index grew from {before} -> {after} vectors.")
    print("    The original 6 vectors were NOT touched or reprocessed.\n")

    # -----------------------------------------------------------------------
    # 3. Search again - the brand-new vectors are instantly findable.
    # -----------------------------------------------------------------------
    line("STEP 3  -  Search again - new vectors are already searchable")
    # query with the freshly-added "grape"; it should find itself + fruit-ish
    grape_vec = new_vecs[0:1]
    search(index, labels, "grape", grape_vec)

    # -----------------------------------------------------------------------
    # 4. The honest nuance.
    # -----------------------------------------------------------------------
    line("THE TRADE-OFF (the honest part)")
    print("""    Inserting is cheap and keeps the index searchable the whole time.
    But as millions of vectors get inserted one-by-one, some index types
    slowly become less optimally organised - a bit slower over time.

    So real systems do BOTH:
      - insert incrementally almost always (fast, live)
      - occasionally rebuild/re-optimise in the background (tidy-up)

    IndexFlatIP (used here) is exact and never degrades, but it checks
    every vector, so it doesn't scale to billions. Bigger systems use
    approximate indexes (IVF, HNSW) that DO need occasional re-optimising.
    That trade-off - speed vs. perfect organisation - is the whole game.
""")


if __name__ == "__main__":
    main()
