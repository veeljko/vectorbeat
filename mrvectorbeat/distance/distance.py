from math import fsum, hypot
from operator import index


def euclidean_distance(a, b):
    """Return the straight-line distance between two integer vectors."""
    differences = (index(left) - index(right) for left, right in zip(a, b, strict=True))
    return hypot(*differences)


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
