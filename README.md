# Incremental Indexing in a Vector Database — explained in code

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![FAISS](https://img.shields.io/badge/FAISS-cpu-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

A tiny, runnable demo of how a vector database grows **without rebuilding from
scratch** every time new data arrives.

This is a follow-up to my [embeddings explainer](https://github.com/danish1408/embeddings_explained):
once you know embeddings are just vectors, the next question is *where do millions
of them live — and how do you keep searching them as new ones stream in?*

---

## The problem

A vector database stores embeddings and answers one question fast:

> **"Given a new vector, which stored vectors are closest?"**

To do that quickly over millions of vectors, it organises them into a searchable
**index**. Building that index is real work — it studies all the vectors and
arranges them. Rebuilding it every time a single new vector arrives would be
impossibly slow, and in a live system new vectors arrive constantly.

## The solution: incremental indexing

Instead of rebuilding, you **insert** the new vector into the existing index and
keep searching. The rest of the index is untouched. Add one, add a batch, keep
querying — no full rebuild, no downtime.

---

## What's in here

| File | What it shows |
|------|---------------|
| `incremental_search.py` | The core idea: build an index, search it, add more vectors incrementally, then search again and find the new ones instantly. |
| `fraud_example.py` | The same idea framed as real-time fraud detection: each new transaction is searched against history **and** stored, live. |

---

## Quick start

```bash
# 1. clone
git clone https://github.com/danish1408/incremental_vector_search.git
cd incremental_vector_search

# 2. install
pip install -r requirements.txt

# 3. run
python incremental_search.py
python fraud_example.py
```

No accounts, no servers, no API keys. Pure Python + FAISS, runs on your laptop.

---

## Sample output

`incremental_search.py`:

```
STEP 1  -  Build the initial index
    Index built. It now holds 6 vectors.
    nearest to 'apple':
        1. apple        (similarity +1.000)
        2. mango        (similarity +0.564)
        ...

STEP 2  -  New vectors arrive -> insert WITHOUT rebuilding
    Added 3 vectors incrementally.
    Index grew from 6 -> 9 vectors.
    The original 6 vectors were NOT touched or reprocessed.

STEP 3  -  Search again - new vectors are already searchable
    nearest to 'grape':
        1. grape        (similarity +1.000)
        2. apple        (similarity +0.777)
        ...
```

---

## How it works (the 30-second version)

1. **Embed** — each item becomes a vector. (Here we use random vectors as
   stand-ins for a real model, so the *mechanics* are the star.)
2. **Index** — vectors go into a FAISS index built for fast nearest-neighbour
   search.
3. **Insert incrementally** — `index.add(new_vectors)` slots new vectors in.
   That single call **is** incremental indexing.
4. **Search anytime** — `index.search(query, k)` returns the closest matches,
   including anything just added.

---

## Honest caveats

- **The vectors here are random**, not from a trained model. Which items land
  near which is therefore not meaningful — the point is the **mechanics** of
  incremental insert and search, not semantic quality. Swap in real embeddings
  (e.g. from the [embeddings repo](https://github.com/danish1408/embeddings_explained))
  to make the groupings meaningful too.
- `IndexFlatIP` (used here) does **exact** search and never degrades, but it
  compares against every vector, so it doesn't scale to billions. Large-scale
  systems use **approximate** indexes (IVF, HNSW) that are far faster but need
  occasional background re-optimisation.
- So production systems do **both**: insert incrementally almost always, and
  rebuild / re-optimise occasionally. That trade-off — speed vs. perfect
  organisation — is the heart of the topic.

---

## The one-line takeaway

> Incremental indexing = keep a huge vector search index up to date as new data
> streams in, without the crippling cost of rebuilding it from scratch each time.

---

## License

MIT — see [LICENSE](LICENSE). Use it, learn from it, build on it.
