from math import hypot
import unittest

from kohonen import Trained, cluster_scores, describe, normalize, train, training_plan
from main import load_variant


class KohonenTests(unittest.TestCase):
    def test_normalization_and_schedule(self):
        points, scale = normalize(((3, 4), (0, 0), (-6, 8)))
        self.assertEqual(scale, 10)
        self.assertEqual(points, ((0.3, 0.4), (0, 0), (-0.6, 0.8)))
        initial, plan = training_plan(9, 3, 150, 42)
        self.assertTrue(all(abs(hypot(*w) - 1) < 1e-12 for w in initial))
        alphas = [alpha for alpha, _, _ in plan]
        self.assertEqual((alphas[0], alphas[-1]), (0.5, 0.02))
        self.assertTrue(all(a > b for a, b in zip(alphas, alphas[1:])))
        self.assertEqual(sorted(plan[-1][2]), list(range(9)))
        self.assertEqual(plan[-1][1], 0)

    def test_fatigue_changes_winner_and_only_winner_updates(self):
        points = ((0.8, 0),)
        weights = ((1, 0), (0.3, 0))
        plan = [(0.5, 0.35, (0, 0))]
        standard = train(points, weights, plan)
        fatigued = train(points, weights, plan, fatigue=True)
        self.assertEqual(standard.wins, (2, 0))
        self.assertEqual(standard.weights[1], (0.3, 0))
        self.assertEqual(fatigued.wins, (1, 1))
        self.assertEqual(fatigued.weights, ((0.9, 0), (0.55, 0)))
        self.assertEqual(weights, ((1, 0), (0.3, 0)))

    def test_projection_and_empty_cluster(self):
        raw = ((2, 3), (4, 3))
        points, scale = normalize(raw)
        result = describe(raw, points, scale, Trained(((0.4, 0), (-1, 0)), (2, 0)))
        first, empty = result["neurons"]
        self.assertEqual(first["centroid"], (3, 3))
        self.assertAlmostEqual(first["endpoint"][0], 3)
        self.assertAlmostEqual(first["endpoint"][1], 0)
        self.assertAlmostEqual(first["projection_error"], 3)
        self.assertIsNone(empty["endpoint"])
        self.assertEqual(result["labels"], [1, 1])

    def test_input_variants_and_estimate(self):
        counts = (14, 12, 17, 11, 18, 15, 19, 19, 13, 17, 18, 16, 12, 13,
                  13, 10, 13, 17, 12, 13, 13, 9, 12, 15, 17, 14, 12, 14)
        for variant, count in enumerate(counts, 1):
            with self.subTest(variant=variant):
                points = load_variant(variant)
                self.assertEqual(len(points), count)
                self.assertEqual(set(cluster_scores(points)), {2, 3, 4, 5, 6})
        scores = cluster_scores(load_variant(1))
        self.assertEqual(max(scores, key=scores.get), 3)
        main_scores = cluster_scores(load_variant(14))
        self.assertEqual(max(main_scores, key=main_scores.get), 4)
        self.assertEqual(load_variant(1)[0], (12, 8))
        self.assertEqual(load_variant(28)[-1], (13, 20))


if __name__ == "__main__":
    unittest.main()
