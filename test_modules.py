#!/usr/bin/env python3
"""Offline production-helper tests for the PoPETs 166 artifact.

The syntax check does not import modules. Selected production definitions are
executed in isolation with explicit dependencies; full script entry points,
model initialization, and service calls are not exercised. All fixtures are
synthetic. The independent smoke suite is run separately as a specification check.
"""

import __future__
import argparse
import ast
import csv
import hashlib
import importlib
import itertools
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import types
import unittest
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import NamedTuple


GENERATION = "generation/generate_paper_c3_edits.py"
ARCFACE = "evaluation/calc_c3_arcface_osr_crossphoto.py"
TABLES = "revision/recompute_bfw_631_tables.py"
ADAPTIVE = "revision/calc_limited_adaptive_arcface.py"
LINKABILITY = "revision/calc_arcface_obfuscated_linkability.py"


def load_helpers(root, source, names, **bindings):
    """Execute just the explicitly named top-level definitions, in source order."""
    path = root / "code" / source
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    selected = []
    remaining = set(names)
    for node in tree.body:
        name = None
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            if isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
        if name in remaining:
            selected.append(node)
            remaining.remove(name)
    if remaining:
        raise AssertionError("Missing definitions in {}: {}".format(source, sorted(remaining)))

    # Use a temporary module namespace so dataclass can resolve annotations.
    module = types.ModuleType("_artifact_test_{}_{}".format(path.stem, len(names)))
    module.__dict__.update(bindings)
    sys.modules[module.__name__] = module
    try:
        code = compile(
            ast.Module(body=selected, type_ignores=[]),
            str(path),
            "exec",
            flags=__future__.annotations.compiler_flag,
            dont_inherit=True,
        )
        exec(code, module.__dict__)
    finally:
        sys.modules.pop(module.__name__, None)
    return module


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.root = self.artifact_root

    def test_all_shipped_python_syntax(self):
        paths = sorted(self.root.glob("*.py"))
        for code_root in ("code", "tools"):
            paths.extend(sorted((self.root / code_root).rglob("*.py")))
        self.assertTrue((self.root / "code").is_dir(), "Missing code directory")
        self.assertTrue(paths, "No shipped Python files found")
        print("\nChecking syntax in {} Python files (Python 3.8 grammar).".format(len(paths)))
        for path in paths:
            with self.subTest(path=path.relative_to(self.root)):
                source = path.read_text(encoding="utf-8-sig")
                ast.parse(source, filename=str(path), feature_version=(3, 8))
                compile(source, str(path), "exec", dont_inherit=True)

    def test_c3_bash_syntax(self):
        script = self.root / "run_c3.sh"
        self.assertTrue(script.is_file(), "The shipped run_c3.sh is missing")
        if os.name != "posix":
            self.skipTest("Bash syntax is checked on a Unix-like host, not via a Windows shim")
        bash = shutil.which("bash")
        if bash is None:
            self.skipTest("Bash is not installed")
        environment = dict(os.environ)
        for name in ("BASH_ENV", "ENV"):
            environment.pop(name, None)
        result = subprocess.run(
            [bash, "--noprofile", "--norc", "-n", "--", str(script)],
            env=environment, cwd=self.root, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_production_c3_operating_points_and_seed(self):
        generator = load_helpers(
            self.root, GENERATION,
            ("CANDIDATE_INDEX", "CANDIDATE_LABEL", "EditSetting", "edit_settings",
             "deterministic_seed", "normalized_relative_stem"),
            NamedTuple=NamedTuple, hashlib=hashlib, PurePosixPath=PurePosixPath,
        )
        for prefix in ("Subset100", "BFW"):
            settings = generator.edit_settings(prefix)
            self.assertEqual([(x.delta, x.vertical_push) for x in settings], [(28, 0), (32, 0), (32, 4)])
            self.assertEqual(
                [x.name for x in settings],
                [prefix + "_C_race_black_svm_c3_" + suffix
                 for suffix in ("delta28", "delta32", "delta32_vpush4")],
            )
        stem = "group/fixture/photo"
        seed = generator.deterministic_seed(stem, 3, 7)
        digest = hashlib.sha256(b"group/fixture/photo|k=2|seed=7").digest()
        self.assertEqual(seed, int.from_bytes(digest[:8], "little") % (2**32 - 1))
        self.assertNotEqual(seed, generator.deterministic_seed(stem, 1, 7))
        with self.assertRaises(ValueError):
            generator.deterministic_seed(stem, 0, 7)
        for repo in ("fixture_a", "fixture_b"):
            base = Path(repo)
            self.assertEqual(generator.normalized_relative_stem(base / (stem + ".jpg"), base), stem)

    def arcface_helpers(self, include_numpy=False):
        names = (
            "IMAGE_SUFFIXES", "DEMOGRAPHICS", "DEMO_CODE_BY_CANONICAL",
            "DEMO_LABEL_BY_CANONICAL", "DEMO_ORDER", "DatasetSpec", "Inventory",
            "PairSpec", "StructureError", "canonicalize_demographic", "portable_relative",
            "format_list", "scan_inventory", "build_pairs", "EmbeddingResult",
            "PAPER_THRESHOLD", "METHOD_NAME", "SCENARIO_NAME", "evaluate_pairs",
            "safe_percent", "summarize_rows",
        )
        if include_numpy:
            names += ("cosine_distance",)
        return load_helpers(
            self.root, ARCFACE, names, dataclass=dataclass, re=re, defaultdict=defaultdict,
            statistics=statistics, np=self.numpy,
        )

    @staticmethod
    def pair_fixture(arcface, base):
        original, edited = base / "original", base / "edited"
        for _, group, _ in arcface.DEMOGRAPHICS:
            for root in (original, edited):
                identity = root / group / "fixture_identity"
                identity.mkdir(parents=True)
                for name in ("one.jpg", "two.jpg"):
                    # Inventory checks paths only; no image decoder is called.
                    (identity / name).touch()
        return arcface.DatasetSpec("fixture", original, edited, 1)

    def test_production_cross_photo_manifest_and_path_parity(self):
        arcface = self.arcface_helpers()
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            spec = self.pair_fixture(arcface, base)
            _, _, pairs = arcface.build_pairs(spec)
            self.assertEqual(len(pairs), 16)
            expected_groups = {row[0] for row in arcface.DEMOGRAPHICS}
            self.assertEqual({pair.demographic_code for pair in pairs}, expected_groups)
            for group in expected_groups:
                left, right = [pair for pair in pairs if pair.demographic_code == group]
                self.assertNotEqual(left.obfuscated_relative_path, right.obfuscated_relative_path)
                self.assertEqual(left.obfuscated_relative_path, right.reference_original_relative_path)
                self.assertEqual(right.obfuscated_relative_path, left.reference_original_relative_path)
                self.assertEqual(left.identity, right.identity)
            pairs[0].obfuscated_path.rename(pairs[0].obfuscated_path.with_name("unmatched.jpg"))
            with self.assertRaisesRegex(arcface.StructureError, "identical relative paths"):
                arcface.build_pairs(spec)

    def test_production_cached_rekognition_and_subgroup_fairness(self):
        tables = load_helpers(
            self.root, TABLES,
            ("GROUPS", "DEMO_TOKEN_TO_CODE", "token", "read_rows", "is_bfw", "method_key",
             "group_code", "to_flag", "percent", "mean_complete", "fairness", "aggregate_binary",
             "collect_rekognition_thresholds", "metric_summary"),
            csv=csv, defaultdict=defaultdict, itertools=itertools,
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(("dataset", "method", "demographic_code", "identity", "status", "similarity"))
                writer.writerows(
                    ("BFW", "DP2", code, "included", "ok", "79") for code in tables.GROUPS
                )
                writer.writerows((
                    ("BFW", "DP2", "AF", "at_boundary", "ok", "80"),
                    ("BFW", "DP2", "AF", "failed", "no_face", ""),
                    ("BFW", "DP2", "AF", "excluded", "ok", "0"),
                    ("Subset100", "DP2", "AF", "other_dataset", "ok", "0"),
                ))
            result = tables.collect_rekognition_thresholds(path, {"excluded"}, [80, 81])
        at_80 = result[80]["dp2"]
        self.assertEqual(at_80["AF"], {
            "intended": 3, "valid": 2, "successes": 1, "rate": 50.0, "coverage": 100 * 2 / 3,
        })
        self.assertEqual(result[81]["dp2"]["AF"]["successes"], 2)
        self.assertAlmostEqual(tables.metric_summary(at_80)["coverage"], 90.0)
        self.assertAlmostEqual(tables.metric_summary(at_80)["macro_rate"], 93.75)
        fair = tables.fairness(dict(zip(tables.GROUPS, [0] + [10] * 6 + [20])))
        self.assertEqual(fair["range"], 20)
        self.assertAlmostEqual(fair["ab"], 100 / 28)
        self.assertAlmostEqual(fair["db"], 100 / 7)
        self.assertIsNone(tables.fairness({"AF": 0})["range"])

    def test_production_arcface_threshold_and_coverage(self):
        np = self.require_numpy()
        arcface = self.arcface_helpers(include_numpy=True)
        self.assertEqual(arcface.PAPER_THRESHOLD, 0.69)
        with tempfile.TemporaryDirectory() as temp:
            spec = self.pair_fixture(arcface, Path(temp))
            _, _, pairs = arcface.build_pairs(spec)
            embeddings = {}
            for pair in pairs:
                embeddings[str(pair.reference_original_path)] = arcface.EmbeddingResult(
                    np.array([1, 0]), 1, 1.0, "", False,
                )
                embeddings[str(pair.obfuscated_path)] = arcface.EmbeddingResult(
                    np.array([0, 1]), 1, 1.0, "", False,
                )
            tie = arcface.evaluate_pairs([pairs[1]], embeddings, 1.0)[0]
            self.assertEqual(tie["obfuscation_success"], 0)
            embeddings[str(pairs[0].obfuscated_path)] = arcface.EmbeddingResult(None, 0, None, "fixture", False)
            embeddings[str(pairs[1].obfuscated_path)] = arcface.EmbeddingResult(np.array([1, 0]), 1, 1.0, "", False)
            rows = arcface.evaluate_pairs(pairs, embeddings, arcface.PAPER_THRESHOLD)
            self.assertIsNone(rows[0]["obfuscation_success"])
            self.assertEqual(rows[1]["obfuscation_success"], 0)
            self.assertEqual(rows[2]["obfuscation_success"], 1)
            _, (summary,), _ = arcface.summarize_rows(rows, [spec])
        self.assertEqual(summary["valid_comparisons"], 15)
        self.assertEqual(summary["coverage_percent"], 93.75)
        self.assertEqual(summary["paper_overall_macro_osr_percent"], 87.5)
        self.assertAlmostEqual(summary["diagnostic_micro_osr_percent"], 100.0 * 14 / 15)

    def test_production_projection_and_edit_movement(self):
        np = self.require_numpy()
        generator = load_helpers(
            self.root, GENERATION,
            ("STYLE_LAYERS", "STYLE_DIM", "FIRST_EDITED_LAYER", "TAIL_LAYERS", "TAIL_DIM",
             "EditSetting", "lift_w_direction_to_tail", "orthonormal_span",
             "project_and_normalize", "make_edited_ws"),
            NamedTuple=NamedTuple, np=np,
        )
        first, second, third = np.eye(3, generator.STYLE_DIM)
        race, gender = [generator.lift_w_direction_to_tail(x) for x in (first, second)]
        basis, _ = generator.orthonormal_span([race, gender])
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            generator.orthonormal_span([race, race])
        proposal = generator.lift_w_direction_to_tail(first + second + third)
        direction, residual = generator.project_and_normalize(proposal, basis)
        self.assertLess(residual, 1e-6)
        w0 = np.full(generator.STYLE_DIM, 0.25, dtype=np.float32)
        for delta, beta in ((28, 0), (32, 4)):
            setting = generator.EditSetting("fixture", delta, beta)
            ws, movement = generator.make_edited_ws(w0, direction, race, -1, setting, 10)
            self.assertEqual(ws.shape, (18, 512))
            self.assertTrue(np.array_equal(ws[:4], np.tile(w0, (4, 1))))
            tail_move = (ws[4:] - w0).reshape(-1)
            self.assertAlmostEqual(float(gender @ tail_move), 0.0, places=5)
            self.assertAlmostEqual(float(race @ tail_move), -beta, places=5)
            self.assertAlmostEqual(movement["actual_walk_norm"], delta, places=4)

    def test_production_adaptive_fmr_threshold_and_metrics(self):
        np = self.require_numpy()
        adaptive = load_helpers(
            self.root, ADAPTIVE, ("conservative_fmr_threshold", "binary_auc", "eer", "metric_row"),
            np=np, math=math,
        )
        # At this fixture size, keeping the strict float64 threshold excludes one
        # score that is admitted if the applied threshold is rounded to float32.
        negative = np.arange(3115, dtype=np.float32)
        threshold = adaptive.conservative_fmr_threshold(negative, 0.01)
        self.assertGreater(threshold, 3083.0)
        self.assertEqual(np.float32(threshold), 3083.0)
        labels = np.array([0] * len(negative) + [1], dtype=np.int8)
        scores = np.r_[negative, np.float32(3115)]
        for score_array, applied, expected_count in (
            (scores.astype(np.float64), threshold, 31),
            (scores, np.float32(threshold), 32),
        ):
            result = adaptive.metric_row(
                method="fixture", scenario="edited_clean", model_name="fixture", split="validation",
                demographic="overall", labels=labels, scores=score_array, threshold=applied,
                expected_positive=2, expected_negative=3115, l2=None,
            )
            self.assertEqual(result["auc"], 1.0)
            self.assertEqual(result["eer"], 0.0)
            self.assertEqual(result["positive_coverage_percent"], 50.0)
            self.assertAlmostEqual(result["fmr_at_threshold"], expected_count / 3115)
        self.assertAlmostEqual(adaptive.binary_auc(np.array([0, 1]), np.array([0.5, 0.5])), 0.5)

    def test_production_repeated_release_distance_metrics(self):
        np = self.require_numpy()
        linkability = load_helpers(self.root, LINKABILITY, ("calculate_auc_and_eer",), np=np)
        auc, eer, threshold = linkability.calculate_auc_and_eer([0.1, 0.2], [0.8, 0.9])
        self.assertEqual((auc, eer, threshold), (1.0, 0.0, 0.2))
        auc, _, _ = linkability.calculate_auc_and_eer([0.5], [0.5])
        self.assertEqual(auc, 0.5)
        self.assertEqual(linkability.calculate_auc_and_eer([], [0.5]), (None, None, None))

    def require_numpy(self):
        if self.numpy is None:
            self.skipTest("Optional NumPy checks: " + self.numpy_skip_reason)
        return self.numpy

    def test_independent_smoke_suite(self):
        path = self.root / "smoke_test.py"
        self.assertTrue(path.is_file(), "The shipped smoke_test.py is missing")
        result = subprocess.run(
            [sys.executable, "-B", str(path)], cwd=self.root, capture_output=True, text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        print("\nIndependent smoke suite:\n" + (result.stdout + result.stderr).strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Artifact checkout containing code/ and smoke_test.py")
    parser.add_argument("--stdlib-only", action="store_true", help="Skip the optional NumPy checks")
    args = parser.parse_args()
    OfflineTests.artifact_root = args.root.resolve()
    OfflineTests.numpy = None
    OfflineTests.numpy_skip_reason = "--stdlib-only selected"
    if not args.stdlib_only:
        try:
            numpy = importlib.import_module("numpy")
        except ImportError:
            OfflineTests.numpy_skip_reason = "NumPy is not importable"
        else:
            try:
                numpy.quantile([0, 1], 0.5, method="higher")
            except TypeError:
                OfflineTests.numpy_skip_reason = "NumPy must support quantile(method=...), as the production code does"
            else:
                OfflineTests.numpy = numpy
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(OfflineTests)
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
