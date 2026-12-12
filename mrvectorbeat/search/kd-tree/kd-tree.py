from heapq import heappush, heapreplace
from math import dist, inf
from operator import index as integer_index

import numpy as np


class KDTree:
    """A k-d tree for Euclidean nearest-neighbor search on an N-by-d array."""

    def __init__(self, points):
        self._points = np.array(points, dtype=float, copy=True)
        if self._points.shape == (0,):
            self._points = self._points.reshape(0, 0)
        if self._points.ndim != 2 or (len(self._points) and self._points.shape[1] == 0):
            raise ValueError("Points must be a two-dimensional array with at least one coordinate per point.")
        if not np.isfinite(self._points).all():
            raise ValueError("Point coordinates must be finite.")

        self.root = self._build(np.arange(len(self._points)), depth=0)

    def _build(self, indices, depth):
        if len(indices) == 0:
            return None

        axis = depth % self._points.shape[1]
        order = np.argsort(self._points[indices, axis], kind="stable")
        sorted_indices = indices[order]
        middle = len(sorted_indices) // 2

        return {
            "index": int(sorted_indices[middle]),
            "axis": axis,
            "left": self._build(sorted_indices[:middle], depth + 1),
            "right": self._build(sorted_indices[middle + 1:], depth + 1),
        }

    def depth(self):
        """Return the number of levels in the tree, or zero for an empty tree."""
        def subtree_depth(node):
            if node is None:
                return 0
            return 1 + max(subtree_depth(node["left"]), subtree_depth(node["right"]))

        return subtree_depth(self.root)

    def nearest(self, query, verbose=False, names=None):
        """Return (original point index, Euclidean distance, visited node count).

        An empty tree returns (None, inf, 0). With verbose=True, print the
        visited nodes and pruned branches, using names if provided.
        """
        neighbors, visited_count = self._search(query, 1, verbose, names)
        if not neighbors:
            return None, inf, visited_count

        index, distance = neighbors[0]
        return index, distance, visited_count

    def k_nearest_neighbors(self, query, k):
        """Return up to k (original point index, Euclidean distance) pairs.

        Neighbors are ordered by distance and ties follow traversal order.
        k must be a positive integer.
        """
        k = integer_index(k)
        if k <= 0:
            raise ValueError("k must be a positive integer.")

        neighbors, _ = self._search(query, k)
        return neighbors

    def _search(self, query, k, verbose=False, names=None):
        if self.root is None:
            return [], 0

        query = np.asarray(query, dtype=float)
        if query.shape != (self._points.shape[1],) or not np.isfinite(query).all():
            raise ValueError("The query must be a finite vector with the same dimension as the points.")

        candidates = []
        visited_count = 0

        def visit(node):
            nonlocal visited_count
            if node is None:
                return

            visited_count += 1
            index = node["index"]
            point = self._points[index]
            distance = dist(point, query)

            # Negate the distance and visit order so the farthest, latest candidate is on top.
            candidate = (-distance, -visited_count, index)
            if len(candidates) < k:
                heappush(candidates, candidate)
            elif distance < -candidates[0][0]:
                heapreplace(candidates, candidate)

            axis = node["axis"]
            split = float(point[axis])
            difference = float(query[axis]) - split
            split_distance = abs(difference)
            if verbose:
                # Only the single-neighbor search requests a trace.
                negative_distance, _, best_index = candidates[0]
                label = index if names is None else names[index]
                best_label = best_index if names is None else names[best_index]
                print(
                    f"Visit {label}: distance {distance:.3f}, best {best_label} "
                    f"({-negative_distance:.3f}), distance to axis {axis} split at {split:g}: "
                    f"{split_distance:.3f}"
                )

            left, right = node["left"], node["right"]
            near, far = (left, right) if difference < 0 else (right, left)
            visit(near)

            # The distance to the split bounds the distance to the far subtree.
            if len(candidates) < k or split_distance < -candidates[0][0]:
                visit(far)
            elif verbose and far is not None:
                print(f"Prune the far branch at axis {axis} split at {split:g}.")

        visit(self.root)
        neighbors = [
            (index, -negative_distance)
            for negative_distance, _, index in sorted(candidates, reverse=True)
        ]
        return neighbors, visited_count
