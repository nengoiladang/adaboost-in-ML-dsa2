"""Chạy bằng python -m unittest -v tại thư mục gốc."""

import unittest

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from adaboost import AdaBoost, Stump, StumpSearch
from experiment import DATA, load_dataset, scores


class TestAdaBoost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        points = np.loadtxt(DATA / "lecture.csv", delimiter=",", skiprows=1)
        cls.X = points[:, :2]
        cls.y = 2 * points[:, 2] - 1

    def test_slide_25(self):
        model = AdaBoost("lecture", 3).fit(self.X, self.y)
        self.assertEqual([r.stump for r in model.rounds_],
                         [Stump(0, 1.5, 1), Stump(0, 4.5, 1), Stump(1, 3.5, -1)])
        np.testing.assert_allclose([r.error for r in model.rounds_], [2/8, 3/10, 4/13])
        for step, weights in zip(model.rounds_, [
            [1, 1, 1, 1, 1, 1, 2, 2],
            [2, 2, 2, 1, 1, 1, 2, 2],
            [2, 2, 2, 2, 1, 2, 4, 2],
        ]):
            np.testing.assert_allclose(step.weights_after, np.array(weights) / sum(weights))
            self.assertEqual(step.alpha, 1)
        np.testing.assert_array_equal(np.flatnonzero(model.predict(self.X) != self.y), [6])

    def test_standard_exponential_update(self):
        model = AdaBoost("standard", 12).fit(self.X, self.y)
        self.assertEqual(len(model.rounds_), 12)
        weights = np.ones(len(self.y)) / len(self.y)
        total = np.zeros(len(self.y))
        stages = model.staged_predict(self.X)
        for step, stage in zip(model.rounds_, stages, strict=True):
            pred = step.stump.predict(self.X)
            wrong = pred != self.y
            error = weights[wrong].sum()
            self.assertAlmostEqual(step.error, error)

            # Kiểm tra công thức mũ bằng cách chỉ tăng trọng số các mẫu sai.
            ratio = (1 - error) / error
            self.assertAlmostEqual(step.alpha, .5 * np.log(ratio))
            weights[wrong] *= ratio
            weights /= weights.sum()
            np.testing.assert_allclose(step.weights_after, weights)
            self.assertAlmostEqual(step.weights_after[wrong].sum(), .5)
            total += step.alpha * pred
            np.testing.assert_array_equal(stage, np.where(total > 0, 1, -1))
        np.testing.assert_array_equal(model.predict(self.X), np.where(total > 0, 1, -1))

    def test_stump_matches_exhaustive_search(self):
        rng = np.random.default_rng(226)
        for _ in range(30):
            X = rng.integers(0, 5, size=(14, 4))
            y = rng.choice([-1, 1], size=len(X))
            weights = rng.dirichlet(np.ones(len(X)))
            stump = StumpSearch(X).best(y, weights)
            expected = min(
                weights[np.where(col <= v, left, -left) != y].sum()
                for col in X.T for v in np.unique(col) for left in [-1, 1]
            )
            self.assertAlmostEqual(weights[stump.predict(X) != y].sum(), expected)

    def test_perfect_stump(self):
        X = [[0], [1], [2], [3]]
        y = [-1, -1, 1, 1]
        model = AdaBoost("standard", 7).fit(X, y)
        self.assertEqual(len(model.rounds_), 1)
        np.testing.assert_array_equal(model.predict(X), y)
        self.assertEqual(len(AdaBoost("lecture", 7).fit(X, y).rounds_), 7)

    def test_no_better_than_chance(self):
        X = [[0], [0]]
        model = AdaBoost().fit(X, [-1, 1])
        self.assertEqual(len(model.rounds_), 0)
        np.testing.assert_array_equal(model.predict(X), [-1, -1])

    def test_invalid_inputs(self):
        for X, y in [([[0], [1]], [0, 1]), ([[np.nan]], [1]), ([[2]], []), ([], [])]:
            with self.assertRaises(ValueError):
                AdaBoost().fit(X, y)

    def test_unique_data_and_labels(self):
        for name, n, d, positives in [("Banknote", 1348, 4, 610), ("Ionosphere", 350, 34, 225)]:
            X, y = load_dataset(name)
            self.assertEqual(X.shape, (n, d))
            self.assertEqual(len(np.unique(X, axis=0)), n)
            self.assertTrue(np.isfinite(X).all())
            self.assertEqual((y == 1).sum(), positives)

    def test_metrics_and_uniform_votes(self):
        model = AdaBoost("standard", 7).fit(self.X, self.y)
        pred = list(model.staged_predict(self.X, uniform=True))[-1]
        votes = sum(r.stump.predict(self.X) for r in model.rounds_)
        np.testing.assert_array_equal(pred, np.where(votes > 0, 1, -1))
        result = scores(self.y, pred)
        self.assertAlmostEqual(result["accuracy"], accuracy_score(self.y, pred))
        self.assertAlmostEqual(result["f1"], f1_score(self.y, pred))


if __name__ == "__main__":
    unittest.main()
