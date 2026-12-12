from heapq import heapify, heappush, heapreplace, nsmallest
from math import inf
from operator import index as integer_index

import numpy as np

from mrvectorbeat.distance.distance import euclidean_distance


def _positive_k(k):
    k = integer_index(k)
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    return k


def linear_nearest(points, query):
    """Compare all points and return the index and distance of the closest one."""
    best_index, best_distance = None, inf
    for index, point in enumerate(points):
        distance = euclidean_distance(point, query)
        if best_index is None or distance < best_distance:
            best_index, best_distance = index, distance
    return best_index, best_distance


class KDTree:
    """A k-d tree for Euclidean nearest-neighbor search on an N-by-d array."""

    def __init__(self, points):
        matrix = np.asarray(points, dtype=float)
        if matrix.shape == (0,):
            matrix = matrix.reshape(0, 0)
        if matrix.ndim != 2 or (len(matrix) and matrix.shape[1] == 0):
            raise ValueError("Points must be a two-dimensional array with at least one coordinate per point.")
        if not np.isfinite(matrix).all():
            raise ValueError("Point coordinates must be finite.")

        self._points = [tuple(point) for point in matrix.tolist()]
        self.root = self._build(matrix, np.arange(len(matrix)), depth=0)

    def _build(self, matrix, indices, depth):
        if len(indices) == 0:
            return None

        axis = depth % matrix.shape[1]
        order = np.argsort(matrix[indices, axis], kind="stable")
        sorted_indices = indices[order]
        middle = len(sorted_indices) // 2

        return {
            "index": int(sorted_indices[middle]),
            "axis": axis,
            "left": self._build(matrix, sorted_indices[:middle], depth + 1),
            "right": self._build(matrix, sorted_indices[middle + 1:], depth + 1),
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
        neighbors, _ = self._search(query, _positive_k(k))
        return neighbors

    def nearest_song_families(self, query_index, k, families):
        """Return the closest row per song family and the number of visited nodes."""
        return self._search(
            self._points[query_index], _positive_k(k),
            families=families, excluded_family=families[query_index],
        )

    def linear_song_neighbors(self, query_index, k, families):
        """Compare all rows and return up to k neighbors from distinct families."""
        k = _positive_k(k)
        query = self._points[query_index]
        excluded_family = families[query_index]
        best_by_family = {}
        for index, point in enumerate(self._points):
            distance = euclidean_distance(point, query)
            family = families[index]
            if family == excluded_family:
                continue
            best = best_by_family.get(family)
            if best is None or distance < best[0]:
                best_by_family[family] = (distance, index)

        neighbors = [(index, distance) for distance, index in nsmallest(k, best_by_family.values())]
        return neighbors, len(self._points)

    def _search(self, query, k, verbose=False, names=None, *, families=None, excluded_family=None):
        if self.root is None:
            return [], 0

        query_vector = np.asarray(query, dtype=float)
        if query_vector.shape != (len(self._points[0]),) or not np.isfinite(query_vector).all():
            raise ValueError("The query must be a finite vector with the same dimension as the points.")
        query = tuple(query_vector.tolist())

        candidates = []
        selected = {}
        visited_count = 0

        def offer(candidate):
            family = candidate[3]
            previous = selected.get(family)
            if previous is not None:
                if candidate <= previous:
                    return
                candidates[candidates.index(previous)] = candidate
                heapify(candidates)
            elif len(candidates) < k:
                heappush(candidates, candidate)
            elif candidate > candidates[0]:
                removed = heapreplace(candidates, candidate)
                del selected[removed[3]]
            else:
                return
            selected[family] = candidate

        def visit(node):
            nonlocal visited_count
            if node is None:
                return

            visited_count += 1
            index = node["index"]
            point = self._points[index]
            distance = euclidean_distance(point, query)
            if families is None:
                offer((-distance, -visited_count, index, index))
            else:
                family = families[index]
                if family != excluded_family:
                    # Break equal-distance ties by row index in both song searches.
                    offer((-distance, -index, index, family))

            axis = node["axis"]
            split = float(point[axis])
            difference = float(query[axis]) - split
            split_distance = abs(difference)
            if verbose:
                # Only the single-neighbor search requests a trace.
                negative_distance, _, best_index, _ = candidates[0]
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
            cutoff = -candidates[0][0] if len(candidates) == k else inf
            if (len(candidates) < k or split_distance < cutoff
                    or (families is not None and split_distance == cutoff)):
                visit(far)
            elif verbose and far is not None:
                print(f"Prune the far branch at axis {axis} split at {split:g}.")

        visit(self.root)
        neighbors = [
            (index, -negative_distance)
            for negative_distance, _, index, _ in sorted(candidates, reverse=True)
        ]
        return neighbors, visited_count
