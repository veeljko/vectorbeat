import unittest
from importlib import import_module
from math import inf
from unittest.mock import patch

import numpy as np

from mrvectorbeat.search.radio import KDTree


kd_tree = import_module(KDTree.__module__)


class RadioSearchTests(unittest.TestCase):
    def test_linear_nearest_checks_all_points_and_keeps_the_first_tie(self):
        points = [(0, 0), (2, 0), (5, 0)]
        with patch.object(kd_tree, "euclidean_distance", wraps=kd_tree.euclidean_distance) as distance:
            self.assertEqual(kd_tree.linear_nearest(points, (1, 0)), (0, 1.0))
            self.assertEqual(distance.call_count, len(points))
        self.assertEqual(kd_tree.linear_nearest([], (1, 0)), (None, inf))

    def test_both_searches_exclude_query_family_and_keep_best_version(self):
        tree = KDTree([[0], [0], [0], [1], [-1], [1], [3], [4]])
        families = ("seed", "seed", "a", "b", "c", "b", "d", "e")
        expected = [(2, 0.0), (3, 1.0), (4, 1.0), (6, 3.0)]

        self.assertEqual(tree.nearest_song_families(0, 4, families)[0], expected)
        with patch.object(kd_tree, "euclidean_distance", wraps=kd_tree.euclidean_distance) as distance:
            self.assertEqual(tree.linear_song_neighbors(0, 4, families), (expected, len(families)))
            self.assertEqual(distance.call_count, len(families))

    def test_tree_and_linear_distances_agree_for_column_major_features(self):
        rng = np.random.default_rng(42)
        points = np.asfortranarray(rng.normal(size=(64, 9)))
        tree = KDTree(points)
        families = tuple(range(len(points)))

        for query_index in (0, 13, 31):
            with self.subTest(query_index=query_index):
                tree_result, _ = tree.nearest_song_families(query_index, 63, families)
                linear_result, count = tree.linear_song_neighbors(query_index, 63, families)
                self.assertEqual(tree_result, linear_result)
                self.assertEqual(count, 64)
