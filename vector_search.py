import numpy as np


def validate_matrices(A, B):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError('Matrices must be two-dimensional.')
    if A.size == 0 or B.size == 0:
        raise ValueError('Matrices must not be empty.')
    if A.shape[1] != B.shape[1]:
        raise ValueError('Feature dimensions must match.')
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(B)):
        raise ValueError('Matrices must contain finite values.')
    return A, B


def pairwise_distances(A, B, metric='euclidean'):
    A, B = validate_matrices(A, B)
    if metric not in ('euclidean', 'manhattan', 'chebyshev'):
        raise ValueError('Unsupported distance metric.')
    A = A[:, np.newaxis, :]
    B = B[np.newaxis, :, :]
    if metric == 'euclidean':
        distances = np.sqrt(np.sum(np.square(A - B), axis=-1))
    elif metric == 'manhattan':
        distances = np.sum(np.abs(A - B), axis=-1)
    else:
        distances = np.max(np.abs(A - B), axis=-1)
    return distances


def normalize_embeddings(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError('Cosine similarity is undefined for zero vectors.')
    return vectors / norms


def pairwise_cosine_similarity(A, B):
    A, B = validate_matrices(A, B)
    A = normalize_embeddings(A)
    B = normalize_embeddings(B)
    matrix_multiplication = A @ B.T
    matrix_multiplication = np.clip(matrix_multiplication, a_min=-1, a_max=1)
    return matrix_multiplication


def top_k_results(scores, k, largest=True):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2 or scores.size == 0:
        raise ValueError('Scores must be a non-empty 2D array.')
    if not np.all(np.isfinite(scores)):
        raise ValueError('Scores must contain finite values.')
    if type(k) is not int or not 1 <= k <= scores.shape[1]:
        raise ValueError('Invalid value of k.')
    if largest:
        sorted_indices = np.argsort(-scores, axis=1)
    else:
        sorted_indices = np.argsort(scores, axis=1)
    top_indices = sorted_indices[:, :k]
    top_scores = np.take_along_axis(scores, top_indices, axis=1)
    return top_indices, top_scores


def search_vectors(queries, database, k=3, metric='cosine'):
    database = np.asarray(database, dtype=float)
    queries = np.asarray(queries, dtype=float)
    supported_metrics = ('cosine', 'euclidean', 'manhattan', 'chebyshev')
    if metric not in supported_metrics:
        raise ValueError('Unsupported search metric.')
    if metric == 'cosine':
        distances = pairwise_cosine_similarity(queries, database)
        largest = True
    else:
        largest = False
        distances = pairwise_distances(queries, database, metric=metric)
    top_indices, top_scores = top_k_results(distances, k, largest)
    vectors = database[top_indices]
    results = {'metric': metric, 'k': k, 'indices': top_indices,
               'scores': top_scores, 'vectors': vectors}
    return results
