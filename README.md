# NumPy Vector Similarity Search Engine

An educational implementation of exact, batched vector search using NumPy. Built to explore the mathematical foundations of embedding retrieval and nearest-neighbor search.

## Features

- Euclidean, Manhattan and Chebyshev distances via broadcasting
- Pairwise cosine similarity via L2 normalization and matrix multiplication
- Top-K ranking using `argsort` and `take_along_axis`
- Vector retrieval using advanced indexing
- Input validation and explicit rejection of zero vectors for cosine similarity
- 21 unit and integration tests

## Installation

```bash
python3 -m pip install -r requirements.txt
```

## Usage

```python
from vector_search import search_vectors

result = search_vectors(
    queries=[[1, 0], [0, 1]],
    database=[[1, 0], [0, 1], [1, 1], [-1, 0], [3, 4]],
    k=2,
    metric="cosine",
)
print(result["indices"])
# [[0 2]
#  [1 4]]
print(result["scores"])
# [[1.         0.70710678]
#  [1.         0.8       ]]
```

Inputs are two-dimensional arrays of shape `(m, d)` and `(n, d)`. Results contain the metric, k, indices and scores of shape `(m, k)`, and retrieved vectors of shape `(m, k, d)`. Cosine scores rank descending; distances rank ascending. Scores are not rounded.

## Tests

```bash
python3 -m unittest -v
```

All 21 tests passed during project preparation. Tests cover metrics, normalization, ranking, invalid inputs and integration.

## Limitations

This is an educational exhaustive search implementation, not an indexed vector database or a complete RAG system. Distance computation materializes a difference tensor requiring O(m*n*d) memory, cosine similarity materializes O(m*n) scores, and ranking uses a full sort. Equal scores have no guaranteed tie-breaking policy. Inputs are assumed to be on ordinary numerical scales where intermediate arithmetic does not overflow or underflow. No embedding model or persistent storage is included.

## Learning and authorship

Core search components were implemented as part of a hands-on NumPy lesson, with AI-assisted scaffolding, review, normalization and test preparation.
