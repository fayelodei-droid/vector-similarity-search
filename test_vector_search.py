import unittest
import numpy as np
from vector_search import (validate_matrices, normalize_embeddings,
                           pairwise_distances, pairwise_cosine_similarity,
                           top_k_results, search_vectors)


class TestDistances(unittest.TestCase):
    def setUp(self):
        self.A = [[1, 2], [3, 4]]
        self.B = [[1, 2], [4, 6], [0, 0]]

    def test_euclidean(self):
        np.testing.assert_allclose(pairwise_distances(self.A, self.B),
            [[0, 5, np.sqrt(5)], [np.sqrt(8), np.sqrt(5), 5]])

    def test_manhattan(self):
        np.testing.assert_allclose(pairwise_distances(self.A, self.B, 'manhattan'), [[0, 7, 3], [4, 3, 7]])

    def test_chebyshev(self):
        np.testing.assert_allclose(pairwise_distances(self.A, self.B, 'chebyshev'), [[0, 4, 2], [2, 2, 4]])

    def test_invalid_metric(self):
        with self.assertRaises(ValueError):
            pairwise_distances(self.A, self.B, 'invalid')

    def test_invalid_matrices(self):
        for a, b in [([1, 2], self.B), (np.empty((0, 2)), self.B), ([[1]], self.B), ([[np.nan, 0]], self.B), (self.A, [[np.inf, 1]])]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                validate_matrices(a, b)

    def test_zero_distance(self):
        np.testing.assert_array_equal(pairwise_distances([[0, 0]], [[0, 0]]), [[0]])


class TestCosine(unittest.TestCase):
    def test_normalization(self):
        np.testing.assert_allclose(normalize_embeddings(np.array([[3., 4.], [0., 2.]])), [[.6, .8], [0, 1]])

    def test_cosine_matrix(self):
        np.testing.assert_allclose(pairwise_cosine_similarity([[3, 4], [1, 0]], [[4, 3], [0, 1], [-3, -4]]), [[.96, .8, -1], [.8, 0, -.6]])

    def test_zero_vectors(self):
        for a, b in [([[0, 0]], [[1, 0]]), ([[1, 0]], [[0, 0]])]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                pairwise_cosine_similarity(a, b)

    def test_cosine_bounds(self):
        a = np.random.default_rng(42).normal(size=(40, 8))
        s = pairwise_cosine_similarity(a, a)
        self.assertTrue(np.all((s >= -1) & (s <= 1)))
        np.testing.assert_allclose(np.diag(s), 1)


class TestTopK(unittest.TestCase):
    def setUp(self):
        self.scores = np.array([[.72, .95, .31, .89, .64], [.91, .43, .84, .52, .76]])

    def test_largest(self):
        i, s = top_k_results(self.scores, 3)
        np.testing.assert_array_equal(i, [[1, 3, 0], [0, 2, 4]])
        np.testing.assert_allclose(s, [[.95, .89, .72], [.91, .84, .76]])

    def test_smallest(self):
        i, s = top_k_results(self.scores, 2, False)
        np.testing.assert_array_equal(i, [[2, 4], [1, 3]])
        np.testing.assert_allclose(s, [[.31, .64], [.43, .52]])

    def test_k_boundaries(self):
        for k in [1, 5]:
            i, s = top_k_results(self.scores, k)
            self.assertEqual(i.shape, (2, k))
            self.assertEqual(s.shape, (2, k))

    def test_invalid_k(self):
        for k in [0, -1, 6, True, 2.0]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                top_k_results(self.scores, k)

    def test_invalid_scores(self):
        for scores in [[1, 2], [[]], [[np.nan]], [[np.inf]]]:
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                top_k_results(scores, 1)

    def test_ties(self):
        i, s = top_k_results([[1, 1, 1]], 2)
        self.assertEqual(len(set(i[0])), 2)
        np.testing.assert_array_equal(s, [[1, 1]])


class TestSearch(unittest.TestCase):
    def test_cosine_search(self):
        db = np.array([[1, 0], [0, 1], [1, 1], [-1, 0], [3, 4]])
        r = search_vectors([[1, 0], [0, 1]], db, 2)
        np.testing.assert_array_equal(r['indices'], [[0, 2], [1, 4]])
        np.testing.assert_allclose(r['scores'], [[1, 1/np.sqrt(2)], [1, .8]])
        np.testing.assert_array_equal(r['vectors'], db[[[0, 2], [1, 4]]])
        self.assertEqual(r['metric'], 'cosine')
        self.assertEqual(r['k'], 2)

    def test_distance_search(self):
        db = [[0, 0], [1, 2], [4, 5]]
        for metric, expected in [('euclidean', np.sqrt(5)), ('manhattan', 3), ('chebyshev', 2)]:
            with self.subTest(metric=metric):
                r = search_vectors([[0, 0]], db, 2, metric)
                np.testing.assert_array_equal(r['indices'], [[0, 1]])
                np.testing.assert_allclose(r['scores'], [[0, expected]])

    def test_input_preservation(self):
        a = np.array([[1., 2.]])
        b = np.array([[2., 1.], [4., 3.]])
        a0, b0 = a.copy(), b.copy()
        for metric in ['cosine', 'euclidean', 'manhattan', 'chebyshev']:
            search_vectors(a, b, 1, metric)
        np.testing.assert_array_equal(a, a0)
        np.testing.assert_array_equal(b, b0)

    def test_invalid_search_metric(self):
        with self.assertRaises(ValueError):
            search_vectors([[1]], [[1]], 1, 'invalid')

    def test_invalid_search_k(self):
        with self.assertRaises(ValueError):
            search_vectors([[1]], [[1]], 2)


if __name__ == '__main__':
    unittest.main()
