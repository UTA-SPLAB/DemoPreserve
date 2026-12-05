#!/usr/bin/env python3
"""Synthetic smoke test for the evaluation protocol; not a reproduction run.

Uses only generated string IDs and numeric fixtures. No datasets, checkpoints,
GPU, external services, or third-party Python packages are required.
"""

import math
import unittest
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from typing import Mapping, Optional, Sequence, Tuple


GROUPS = ("AF", "AM", "BF", "BM", "IF", "IM", "WF", "WM")


@dataclass(frozen=True)
class Pair:
    group: str
    identity: str
    edited_path: str
    reference_path: str


@dataclass(frozen=True)
class Outcome:
    status: str
    score: Optional[float]


def cross_photo_pairs(groups: Mapping[str, Mapping[str, Sequence[str]]]) -> Tuple[Pair, ...]:
    """Construct both genuine edited-to-clean directions for each identity."""
    if set(groups) != set(GROUPS) or any(not groups[group] for group in GROUPS):
        raise ValueError("all eight groups must have at least one identity")
    rows = []
    for group in GROUPS:
        for identity, photos in sorted(groups[group].items()):
            if len(photos) != 2 or len(set(photos)) != 2:
                raise ValueError("each identity must have two distinct photographs")
            a, b = sorted(photos)
            rows.append(Pair(group, identity, f"edited/{group}/{identity}/{a}",
                             f"clean/{group}/{identity}/{b}"))
            rows.append(Pair(group, identity, f"edited/{group}/{identity}/{b}",
                             f"clean/{group}/{identity}/{a}"))
    return tuple(rows)


def accepted(score: float, threshold: float, kind: str) -> bool:
    """Partition valid comparisons at a fixed threshold, including exact ties."""
    if kind == "similarity":
        # The commercial similarity-score evaluators count score < threshold as OSR.
        return score >= threshold
    if kind == "distance":
        # The archived C3 ArcFace scorer counts distance > threshold as OSR.
        return score <= threshold
    raise ValueError("expected similarity or distance")


def summarize(rows: Sequence[Outcome], threshold: float, kind: str) -> tuple:
    """Return intended count, valid count, rejection count, OSR, and coverage."""
    valid = [r.score for r in rows if r.status == "ok" and r.score is not None]
    rejected = sum(not accepted(score, threshold, kind) for score in valid)
    return (len(rows), len(valid), rejected,
            Fraction(rejected, len(valid)) if valid else None,
            Fraction(len(valid), len(rows)) if rows else None)


def disparities(rates: Mapping[str, Fraction], epsilon: Fraction) -> tuple:
    """Compute best–worst range, AB, and DB for eight complete group rates."""
    if set(rates) != set(GROUPS):
        raise ValueError("all eight group rates are required")
    ordered = sorted(rates.values())
    gaps = [abs(a - b) for a, b in combinations(ordered, 2)]
    return (ordered[-1] - ordered[0],
            Fraction(sum(gap > epsilon for gap in gaps), len(gaps)),
            Fraction(sum(rate - ordered[0] > epsilon for rate in ordered[1:]),
                     len(ordered) - 1))


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vector dimensions differ")
    return math.fsum(x * y for x, y in zip(a, b))


def project_nullspace(proposal: Sequence[float], normals: Sequence[Sequence[float]]) -> tuple:
    """Project away the span of the supplied normals with Gram–Schmidt."""
    basis = []
    for normal in normals:
        residual = tuple(normal)
        for direction in basis:
            component = dot(residual, direction)
            residual = tuple(a - component * b for a, b in zip(residual, direction))
        norm = math.sqrt(dot(residual, residual))
        if norm > 1e-12:
            basis.append(tuple(x / norm for x in residual))
    projected = tuple(proposal)
    for direction in basis:
        component = dot(projected, direction)
        projected = tuple(a - component * b for a, b in zip(projected, direction))
    return projected


class SmokeTest(unittest.TestCase):
    def test_cross_photo_pair_schema(self):
        fixture = {group: {f"i{n}": ("b", "a") for n in range(2)} for group in GROUPS}
        rows = cross_photo_pairs(fixture)
        self.assertEqual(len(rows), 32)
        self.assertEqual(len(set(rows)), len(rows))
        actual = {}
        for row in rows:
            edited_role, group1, id1, photo1 = row.edited_path.split("/")
            reference_role, group2, id2, photo2 = row.reference_path.split("/")
            self.assertEqual((edited_role, reference_role), ("edited", "clean"))
            self.assertEqual((group1, id1), (row.group, row.identity))
            self.assertEqual((group2, id2), (row.group, row.identity))
            actual.setdefault((row.group, row.identity), set()).add((photo1, photo2))
        self.assertEqual(set(actual), {(g, i) for g in GROUPS for i in ("i0", "i1")})
        self.assertTrue(all(pairs == {("a", "b"), ("b", "a")} for pairs in actual.values()))
        fixture["AF"]["i0"] = ("a", "a")
        with self.assertRaises(ValueError):
            cross_photo_pairs(fixture)

    def test_fixed_threshold_ties(self):
        for threshold in (70.0, 80.0):
            with self.subTest(similarity_threshold=threshold):
                self.assertFalse(accepted(threshold - 0.01, threshold, "similarity"))
                self.assertTrue(accepted(threshold, threshold, "similarity"))
                self.assertTrue(accepted(threshold + 0.01, threshold, "similarity"))
        self.assertTrue(accepted(0.68, 0.69, "distance"))
        self.assertTrue(accepted(0.69, 0.69, "distance"))
        self.assertFalse(accepted(0.70, 0.69, "distance"))

    def test_no_face_is_not_an_osr_success(self):
        rows = (Outcome("ok", 80.0), Outcome("ok", 79.0), Outcome("no_face", None))
        self.assertEqual(summarize(rows, 80.0, "similarity"),
                         (3, 2, 1, Fraction(1, 2), Fraction(2, 3)))
        self.assertEqual(summarize((Outcome("no_face", None),), 80.0, "similarity"),
                         (1, 0, 0, None, Fraction(0)))

    def test_disparity_epsilon_boundary(self):
        # Most pairs differ by exactly epsilon; only 0 vs. 0.2 exceeds it.
        epsilon = Fraction(1, 10)
        rates = dict(zip(GROUPS, [0] + [epsilon] * 6 + [2 * epsilon]))
        self.assertEqual(disparities(rates, epsilon),
                         (Fraction(1, 5), Fraction(1, 28), Fraction(1, 7)))

    def test_nullspace_orthogonality(self):
        # Lift two nonorthogonal W normals across two editable layers.
        normals = ((1.0, 2.0, 0.0) * 2, (0.0, 1.0, 1.0) * 2)
        proposal = (3.0, -2.0, 4.0, 0.5, 5.0, -2.0)
        projected = project_nullspace(proposal, normals)
        self.assertGreater(dot(projected, projected), 0.0)
        self.assertLess(dot(projected, projected), dot(proposal, proposal))
        frozen = (0.3, -0.4, 0.2) * 4
        tail = (-0.8, -0.5, 0.4, 0.3, 0.9, -0.5)
        edited_tail = tuple(x + dx for x, dx in zip(tail, projected))
        edited = frozen + edited_tail
        self.assertEqual(edited[:len(frozen)], frozen)
        for normal in normals:
            self.assertAlmostEqual(dot(projected, normal), 0.0, places=12)
            self.assertAlmostEqual(dot(tail, normal), dot(edited_tail, normal), places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
