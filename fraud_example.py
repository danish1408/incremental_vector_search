"""
fraud_example.py
----------------
The same incremental-indexing idea, framed the way it actually matters
in production: real-time fraud detection.

Story:
  We hold embeddings of PAST transactions in a searchable index.
  A NEW transaction happens right now. We must:
    1. turn it into a vector,
    2. ask "which known transactions is this closest to?" immediately,
    3. and also STORE it, so the next transaction can be compared to it too
       -- all without rebuilding the whole index.

Vectors here are random stand-ins for a real fraud-embedding model, so
the numbers aren't meaningful; the FLOW is the point.

Run:
    pip install faiss-cpu numpy
    python fraud_example.py
"""

import numpy as np
import faiss

DIM = 16
rng = np.random.default_rng(7)


def embed(_transaction_description):
    """Pretend to embed a transaction. A real system would use a trained
    model that maps transaction features -> a meaningful vector."""
    v = rng.normal(size=(1, DIM)).astype("float32")
    faiss.normalize_L2(v)
    return v


def main():
    print("=" * 60)
    print("Real-time fraud search with incremental indexing")
    print("=" * 60)

    # 1. Seed the index with some historical transactions.
    history = [
        "normal grocery payment",
        "normal salary deposit",
        "known fraud: card testing",
        "known fraud: account takeover",
        "normal utility bill",
    ]
    vectors = np.vstack([embed(t) for t in history])

    index = faiss.IndexFlatIP(DIM)
    index.add(vectors)
    labels = list(history)
    print(f"\nSeeded index with {index.ntotal} historical transactions.\n")

    # 2. New transactions stream in one by one.
    incoming = [
        "payment from new device overseas",
        "small repeated test charges",
        "normal coffee purchase",
    ]

    for t in incoming:
        v = embed(t)

        # (a) SEARCH first: what is this most similar to, right now?
        scores, ids = index.search(v, 1)
        closest = labels[ids[0][0]]
        score = scores[0][0]
        flag = "  <-- looks like known fraud!" if "fraud" in closest else ""
        print(f"New transaction: '{t}'")
        print(f"    closest match: '{closest}' (sim {score:+.3f}){flag}")

        # (b) INSERT it incrementally so future transactions can match it.
        index.add(v)
        labels.append(t)
        print(f"    stored. index now holds {index.ntotal} transactions.\n")

    print("Every new transaction was searched AND added live -")
    print("no rebuild, no downtime. That is incremental indexing.\n")


if __name__ == "__main__":
    main()
