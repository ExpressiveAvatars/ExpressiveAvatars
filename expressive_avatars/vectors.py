"""Small vector helpers so BERT scoring does not depend on NumPy."""

from __future__ import annotations


def dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def norm(vector: list[float]) -> float:
    return dot(vector, vector) ** 0.5


def normalize(vector: list[float]) -> list[float]:
    length = norm(vector)
    if length == 0:
        return vector
    return [value / length for value in vector]


def cosine(left: list[float], right: list[float]) -> float:
    left_length = norm(left)
    right_length = norm(right)
    if left_length == 0 or right_length == 0:
        return 0.0
    return dot(left, right) / (left_length * right_length)


def centroid(vectors: list[list[float]]) -> list[float]:
    width = len(vectors[0])
    count = float(len(vectors))
    return [sum(vector[index] for vector in vectors) / count for index in range(width)]


def subtract(left: list[float], right: list[float]) -> list[float]:
    return [a - b for a, b in zip(left, right)]
