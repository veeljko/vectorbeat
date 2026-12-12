from math import dist, fsum, hypot
from numbers import Integral
from operator import index

import numpy as np


def euclidean_distance(a, b):
    """Return the straight-line distance between two real vectors."""
    if (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
            and a.dtype.kind == b.dtype.kind == "f"):
        return dist(a, b)

    differences = []
    for left, right in zip(a, b, strict=True):
        if isinstance(left, Integral) and isinstance(right, Integral):
            differences.append(index(left) - index(right))
        else:
            differences.append(float(left) - float(right))
    return hypot(*differences)


def euclidean_distances(points, query):
    """Return Euclidean distances for a NumPy vector or matrix of floats."""
    return np.sqrt(np.square(points - query).sum(axis=-1))


def manhattan_distance(a, b):
    """Return the sum of absolute differences between integer coordinates."""
    return sum(abs(index(left) - index(right)) for left, right in zip(a, b, strict=True))


def cosine_similarity(a, b):
    """Return the cosine of the angle between two vectors, or zero for a zero vector."""
    if len(a) != len(b):
        raise ValueError("Vectors must have the same length.")

    norm_a = hypot(*a)
    norm_b = hypot(*b)
    if norm_a == 0 or norm_b == 0:
        return 0.0

    similarity = fsum((left / norm_a) * (right / norm_b) for left, right in zip(a, b))
    return max(-1.0, min(1.0, similarity))
