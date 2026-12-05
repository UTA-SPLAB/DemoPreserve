#!/usr/bin/env python3
"""Evaluate BFW StyleGAN0-3/0-4 with the paper's ArcFace cross-photo protocol.

For every identity with source photographs A and B, this script evaluates the
two directed same-identity comparisons

    StyleGAN(A) vs original(B)
    StyleGAN(B) vs original(A)

using the same DeepFace ArcFace configuration and fixed cosine-distance
threshold (0.69) as the other paper evaluations.  It validates exact path
parity before inference, reports all eight intersectional demographic groups,
and writes a two-row CSV that can be copied directly into Table 3.

The implementation reuses the already-audited inventory, embedding, cache,
and aggregation helpers in calc_dp2_arcface_osr_crossphoto.py.  Keep both
files in the same directory on the evaluation server.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import traceback
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np

import calc_dp2_arcface_osr_crossphoto as core


SCRIPT_VERSION = "1.0"
SCENARIO_NAME = "cross_photo_same_identity"
DEFAULT_PARENT = Path(
    "/home/sadegh/Demographic_Preserving/"
    "BFWsubset_balanced_82x2_after_human"
)


@dataclass(frozen=True)
class MethodSpec:
    key: str
    label: str
    root: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate BFW StyleGAN0-3 and StyleGAN0-4 with ArcFace using "
            "bidirectional cross-photo same-identity comparisons."
        )
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("03", "04"),
        default=("03", "04"),
        help="StyleGAN cutoffs to evaluate (default: 03 04).",
    )
    parser.add_argument(
        "--original-root",
        type=Path,
        default=DEFAULT_PARENT / "BFW",
    )
    parser.add_argument(
        "--stylegan03-root",
        type=Path,
        default=DEFAULT_PARENT / "BFW_StyleGAN03",
    )
    parser.add_argument(
        "--stylegan04-root",
        type=Path,
        default=DEFAULT_PARENT / "BFW_StyleGAN04",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "results_arcface_bfw_stylegan_crossphoto"
        ),
    )
    parser.add_argument(
        "--expected-identities-per-demographic", type=int, default=82
    )
    parser.add_argument("--threshold", type=float, default=core.PAPER_THRESHOLD)
    parser.add_argument("--detector-backend", default="mtcnn")
    parser.add_argument("--normalization", default="base")
    parser.add_argument(
        "--gpu",
        default="0",
        help="CUDA_VISIBLE_DEVICES value; use 'cpu' to disable CUDA.",
    )
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument(
        "--strict-single-face",
        action="store_true",
        help="Fail an image if DeepFace returns more than one face.",
    )
    parser.add_argument(
        "--fail-on-embedding-error",
        action="store_true",
        help="Write reports, then exit nonzero if a comparison failed.",
    )
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate directory structure/path parity and stop before inference.",
    )
    return parser.parse_args()


def method_specs(args: argparse.Namespace) -> List[MethodSpec]:
    roots = {
        "03": ("StyleGAN0-3", args.stylegan03_root),
        "04": ("StyleGAN0-4", args.stylegan04_root),
    }
    selected: List[MethodSpec] = []
    for key in dict.fromkeys(args.methods):
        label, root = roots[key]
        selected.append(MethodSpec(key=key, label=label, root=root.expanduser().resolve()))
    return selected


def make_summary(
    methods: Sequence[MethodSpec],
    demographic_rows: Sequence[Dict[str, Any]],
    dataset_rows: Sequence[Dict[str, Any]],
    *,
    original_root: Path,
    threshold: float,
    detector_backend: str,
    normalization: str,
) -> str:
    lines = [
        "BFW STYLEGAN CROSS-PHOTO ARCFACE VERIFICATION ATTACK",
        "=" * 78,
        "Protocol: transformed(A) vs original(B), and transformed(B) vs original(A)",
        f"Original root: {original_root}",
        f"ArcFace cosine-distance threshold: {threshold:.6f}",
        (
            "Detector / alignment / normalization: "
            f"{detector_backend} / True / {normalization}"
        ),
        f"Obfuscation success rule: cosine_distance > {threshold:.6f}",
        "Failure policy: failed embeddings are excluded but explicitly reported",
        "Overall policy: unweighted macro-average of the eight demographic OSRs",
        "",
    ]
    method_by_label = {method.label: method for method in methods}
    demo_order = [item[0] for item in core.DEMOGRAPHICS]
    for result in dataset_rows:
        label = str(result["method"])
        method = method_by_label[label]
        lines.extend(
            [
                label,
                "-" * 78,
                f"Transformed root: {method.root}",
                "",
                (
                    f"{'Group':<8} {'Intended':>10} {'Valid':>8} "
                    f"{'Failed':>8} {'Coverage':>10} {'Success':>9} "
                    f"{'OSR (%)':>9}"
                ),
                "-" * 78,
            ]
        )
        selected = [row for row in demographic_rows if row["method"] == label]
        selected.sort(key=lambda row: demo_order.index(row["demographic_code"]))
        for row in selected:
            lines.append(
                f"{row['demographic_code']:<8} "
                f"{row['intended_comparisons']:>10d} "
                f"{row['valid_comparisons']:>8d} "
                f"{row['failed_comparisons']:>8d} "
                f"{core.display_number(row['coverage_percent']):>9}% "
                f"{row['obfuscation_successes']:>9d} "
                f"{core.display_number(row['osr_percent']):>9}"
            )
        lines.extend(
            [
                "-" * 78,
                (
                    "Paper-style Overall OSR (macro): "
                    f"{core.display_number(result['paper_overall_macro_osr_percent'])}%"
                ),
                (
                    "Diagnostic pooled OSR (micro):  "
                    f"{core.display_number(result['diagnostic_micro_osr_percent'])}%"
                ),
                (
                    f"Coverage: {result['valid_comparisons']}/"
                    f"{result['intended_comparisons']} "
                    f"({core.display_number(result['coverage_percent'])}%)"
                ),
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    args = parse_args()
    if not np.isfinite(args.threshold):
        raise ValueError("--threshold must be finite")
    if args.expected_identities_per_demographic <= 0:
        raise ValueError("--expected-identities-per-demographic must be positive")
    if args.progress_every <= 0:
        raise ValueError("--progress-every must be positive")

    methods = method_specs(args)
    original_root = args.original_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    specs: Dict[str, core.DatasetSpec] = {}
    pairs_by_method: Dict[str, List[core.PairSpec]] = {}
    observed: List[Dict[str, Any]] = []
    print(
        "[INFO] Validating exact original/StyleGAN path parity for BFW...",
        flush=True,
    )
    for method in methods:
        spec = core.DatasetSpec(
            name="BFW",
            original_root=original_root,
            obfuscated_root=method.root,
            expected_identities_per_demographic=(
                args.expected_identities_per_demographic
            ),
        )
        original, transformed, pairs = core.build_pairs(spec)
        specs[method.label] = spec
        pairs_by_method[method.label] = pairs
        observed.append(
            {
                "dataset": "BFW",
                "method": method.label,
                "original_root": str(original.root),
                "transformed_root": str(transformed.root),
                "original_images": len(original.images_by_relative_path),
                "transformed_images": len(transformed.images_by_relative_path),
                "intended_cross_photo_comparisons": len(pairs),
            }
        )
        print(
            f"[OK] {method.label}: {len(transformed.images_by_relative_path):,} "
            f"images; {len(pairs):,} directed cross-photo comparisons",
            flush=True,
        )

    validation = {
        "status": "PASS",
        "protocol": "transformed(A) vs original(B); transformed(B) vs original(A)",
        "methods": observed,
    }
    if args.validate_only:
        path = output_dir / "validation_only.json"
        core.write_text_atomic(
            path,
            json.dumps(validation, indent=2, sort_keys=True, allow_nan=False) + "\n",
        )
        print(f"[DONE] Validation passed. Report: {path}", flush=True)
        return 0

    known_reports = (
        "validation.json",
        "arcface_crossphoto_pairs.csv",
        "arcface_crossphoto_osr_by_demographic.csv",
        "arcface_crossphoto_dataset_summary.csv",
        "arcface_crossphoto_paper_table.csv",
        "arcface_crossphoto_failures.csv",
        "arcface_embedding_failures.csv",
        "arcface_crossphoto_summary.txt",
        "arcface_crossphoto_metadata.json",
        "run_status.json",
    )
    for name in known_reports:
        path = output_dir / name
        if path.is_file():
            path.unlink()

    started_utc = datetime.now(timezone.utc).isoformat()
    status_path = output_dir / "run_status.json"
    core.write_text_atomic(
        status_path,
        json.dumps(
            {
                "status": "IN_PROGRESS",
                "started_utc": started_utc,
                "methods": [method.label for method in methods],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )
    core.write_text_atomic(
        output_dir / "validation.json",
        json.dumps(validation, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )

    gpu = str(args.gpu).strip()
    os.environ["CUDA_VISIBLE_DEVICES"] = (
        "-1" if gpu.casefold() in {"cpu", "none", "-1"} else gpu
    )
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    random.seed(args.seed)
    np.random.seed(args.seed)

    print(
        f"[INFO] Loading DeepFace ArcFace; detector={args.detector_backend}, "
        f"align=True, normalization={args.normalization}",
        flush=True,
    )
    from deepface import DeepFace

    DeepFace.build_model(core.MODEL_NAME)
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "deepface": core.package_version("deepface"),
        "tensorflow": core.package_version("tensorflow"),
        "keras": core.package_version("keras"),
        "mtcnn": core.package_version("mtcnn"),
        "platform": platform.platform(),
    }
    weight_fingerprints = core.arcface_weight_fingerprints()
    config_signature = json.dumps(
        {
            "cache_schema_version": core.CACHE_SCHEMA_VERSION,
            "model": core.MODEL_NAME,
            "detector_backend": args.detector_backend,
            "enforce_detection": True,
            "align": True,
            "normalization": args.normalization,
            "strict_single_face": bool(args.strict_single_face),
            "deepface_version": versions["deepface"],
            "tensorflow_version": versions["tensorflow"],
            "keras_version": versions["keras"],
            "mtcnn_version": versions["mtcnn"],
            "arcface_weight_fingerprints": weight_fingerprints,
        },
        sort_keys=True,
        separators=(",", ":"),
    )

    all_pairs = [
        pair
        for method in methods
        for pair in pairs_by_method[method.label]
    ]
    path_contexts: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    for method in methods:
        for pair in pairs_by_method[method.label]:
            path_contexts[str(pair.obfuscated_path)].add(
                (method.label, "transformed")
            )
            path_contexts[str(pair.reference_original_path)].add(
                (method.label, "reference_original")
            )
    unique_paths = sorted(path_contexts, key=str.casefold)

    cache_path = output_dir / "arcface_embedding_cache.sqlite3"
    cache = core.SQLiteEmbeddingCache(cache_path, enabled=not args.no_cache)
    embeddings: Dict[str, core.EmbeddingResult] = {}
    try:
        for index, path_text in enumerate(unique_paths, start=1):
            path = Path(path_text)
            cached = None if args.recompute else cache.load(path, config_signature)
            if cached is not None:
                result = cached
            else:
                result = core.extract_embedding(
                    path,
                    deepface=DeepFace,
                    detector_backend=args.detector_backend,
                    normalization=args.normalization,
                    strict_single_face=args.strict_single_face,
                )
                cache.save(path, config_signature, result)
            embeddings[path_text] = result
            if result.error:
                print(f"[WARN] Embedding failed: {path}: {result.error}", flush=True)
            if index % args.progress_every == 0 or index == len(unique_paths):
                successes = sum(
                    item.embedding is not None for item in embeddings.values()
                )
                cache_hits = sum(item.cache_hit for item in embeddings.values())
                print(
                    f"[INFO] Embeddings {index:,}/{len(unique_paths):,}; "
                    f"successful={successes:,}; failed={index-successes:,}; "
                    f"cache_hits={cache_hits:,}",
                    flush=True,
                )
    finally:
        cache.close()

    pair_rows: List[Dict[str, Any]] = []
    demographic_rows: List[Dict[str, Any]] = []
    dataset_rows: List[Dict[str, Any]] = []
    paper_rows: List[Dict[str, Any]] = []
    for method in methods:
        core.METHOD_NAME = method.label
        core.SCENARIO_NAME = SCENARIO_NAME
        rows = core.evaluate_pairs(
            pairs_by_method[method.label], embeddings, args.threshold
        )
        demo, dataset, wide = core.summarize_rows(rows, [specs[method.label]])
        pair_rows.extend(rows)
        demographic_rows.extend(demo)
        dataset_rows.extend(dataset)
        paper_rows.extend(wide)

    demographic_fields = [
        "dataset", "method", "scenario", "demographic_code", "demographic",
        "expected_identities", "observed_identities",
        "identities_with_0_valid_comparisons",
        "identities_with_1_valid_comparison",
        "identities_with_2_valid_comparisons", "intended_comparisons",
        "valid_comparisons", "failed_comparisons", "coverage_percent",
        "attacker_verifications", "obfuscation_successes", "osr_percent",
        "mean_cosine_distance", "median_cosine_distance",
    ]
    dataset_fields = [
        "dataset", "method", "scenario", "demographics",
        "expected_identities_per_demographic", "expected_total_identities",
        "expected_total_images", "intended_comparisons", "valid_comparisons",
        "failed_comparisons", "coverage_percent", "attacker_verifications",
        "obfuscation_successes", "paper_overall_macro_osr_percent",
        "diagnostic_micro_osr_percent",
    ]
    table_fields = [
        "dataset", "method", "scenario", "AF", "AM", "BF", "BM", "IF",
        "IM", "WF", "WM", "Overall", "Micro_overall", "Coverage_percent",
    ]
    core.write_csv(
        output_dir / "arcface_crossphoto_pairs.csv", pair_rows, core.PAIR_FIELDS
    )
    core.write_csv(
        output_dir / "arcface_crossphoto_osr_by_demographic.csv",
        demographic_rows,
        demographic_fields,
    )
    core.write_csv(
        output_dir / "arcface_crossphoto_dataset_summary.csv",
        dataset_rows,
        dataset_fields,
    )
    core.write_csv(
        output_dir / "arcface_crossphoto_paper_table.csv",
        paper_rows,
        table_fields,
    )

    failed_pairs = [row for row in pair_rows if row["status"] != "ok"]
    core.write_csv(
        output_dir / "arcface_crossphoto_failures.csv",
        failed_pairs,
        core.PAIR_FIELDS,
    )
    embedding_failures: List[Dict[str, Any]] = []
    for path_text in unique_paths:
        result = embeddings[path_text]
        if not result.error:
            continue
        contexts = sorted(path_contexts[path_text])
        embedding_failures.append(
            {
                "image_path": path_text,
                "methods": ";".join(sorted({item[0] for item in contexts})),
                "roles": ";".join(sorted({item[1] for item in contexts})),
                "error": result.error,
            }
        )
    core.write_csv(
        output_dir / "arcface_embedding_failures.csv",
        embedding_failures,
        ["image_path", "methods", "roles", "error"],
    )

    summary = make_summary(
        methods,
        demographic_rows,
        dataset_rows,
        original_root=original_root,
        threshold=args.threshold,
        detector_backend=args.detector_backend,
        normalization=args.normalization,
    )
    core.write_text_atomic(output_dir / "arcface_crossphoto_summary.txt", summary)

    any_failures = any(row["failed_comparisons"] > 0 for row in dataset_rows)
    missing_macro = any(
        row["paper_overall_macro_osr_percent"] is None for row in dataset_rows
    )
    if missing_macro:
        final_status = "COMPLETED_INVALID_MISSING_DEMOGRAPHIC_OSR"
    elif any_failures:
        final_status = "COMPLETED_WITH_EMBEDDING_FAILURES"
    else:
        final_status = "COMPLETE"
    completed_utc = datetime.now(timezone.utc).isoformat()
    metadata = {
        "script_version": SCRIPT_VERSION,
        "status": final_status,
        "started_utc": started_utc,
        "completed_utc": completed_utc,
        "protocol": {
            "scenario": SCENARIO_NAME,
            "pairing": (
                "transformed(A) vs original(B); transformed(B) vs original(A)"
            ),
            "model": core.MODEL_NAME,
            "distance": "cosine distance = 1 - cosine similarity",
            "threshold": args.threshold,
            "obfuscation_success_rule": f"cosine_distance > {args.threshold}",
            "detector_backend": args.detector_backend,
            "enforce_detection": True,
            "align": True,
            "normalization": args.normalization,
            "failure_policy": (
                "log and exclude failed comparisons from the OSR denominator"
            ),
            "overall_policy": (
                "unweighted macro mean of the eight demographic OSRs"
            ),
        },
        "environment": {
            **versions,
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "TF_FORCE_GPU_ALLOW_GROWTH": os.environ.get(
                "TF_FORCE_GPU_ALLOW_GROWTH"
            ),
            "seed": args.seed,
        },
        "arcface_weight_fingerprints": weight_fingerprints,
        "methods": observed,
        "results": dataset_rows,
        "demographic_results": demographic_rows,
        "embedding_audit": {
            "unique_images_requested": len(unique_paths),
            "successful_embeddings": sum(
                item.embedding is not None for item in embeddings.values()
            ),
            "failed_embeddings": len(embedding_failures),
            "cache_enabled": not args.no_cache,
            "cache_path": None if args.no_cache else str(cache_path),
            "recompute_requested": bool(args.recompute),
        },
    }
    core.write_text_atomic(
        output_dir / "arcface_crossphoto_metadata.json",
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    core.write_text_atomic(
        status_path,
        json.dumps(
            {
                "status": final_status,
                "started_utc": started_utc,
                "completed_utc": completed_utc,
                "methods": [method.label for method in methods],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )

    print("\n" + summary, end="", flush=True)
    print(f"[DONE] Results written to: {output_dir}", flush=True)
    print(
        "[DONE] Send arcface_crossphoto_paper_table.csv and "
        "arcface_crossphoto_summary.txt for Table 3.",
        flush=True,
    )
    if args.fail_on_embedding_error and any_failures:
        return 2
    if missing_macro:
        return 3
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[INTERRUPTED]", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"[FATAL] {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1)
