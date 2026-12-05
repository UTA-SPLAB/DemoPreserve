#!/usr/bin/env python3
"""
Evaluate three generated C3 edits with the paper's ArcFace
cross-photo attack.

For every identity with original photographs A and B, the script evaluates the
two directed genuine comparisons

    edited(A) vs original(B)
    edited(B) vs original(A)

using DeepFace's ArcFace embedding model and cosine distance.  The paper's
fixed threshold is 0.69.  A comparison is an obfuscation success when
distance > 0.69.  OSR is reported per demographic group, and the paper-style
Overall column is the unweighted mean of the eight demographic OSRs.

The default roots cover BFW; command-line overrides support Subset100 with
the same three settings and two images per identity:

* C3, delta=28, beta=0
* C3, delta=32, beta=0
* C3, delta=32, beta=4 (vertical push)

Before inference, the script verifies the full demographic/identity/image
layout and exact relative-path equality between each original and edited tree.
Face/embedding failures are logged and excluded from the OSR denominator, as
in the evaluator used for the paper; attempted, valid, failed, and coverage
counts are always reported so that exclusions remain visible.

The SQLite cache stores ArcFace embeddings, which are biometric data.  Keep
the result directory protected, or run with --no-cache and remove any old
cache file when persistent caching is not desired.
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import re
import sqlite3
import statistics
import sys
import traceback
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


PAPER_THRESHOLD = 0.69
MODEL_NAME = "ArcFace"
METHOD_NAME = "Proposed_C3"
SCENARIO_NAME = "S2_cross_photo"
CACHE_SCHEMA_VERSION = 2
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

REPORT_FILENAMES = (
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

# Paper order: Asian/Black/Indian/White x Female/Male.
DEMOGRAPHICS: Sequence[Tuple[str, str, str]] = (
    ("AF", "asian_females", "Asian Females"),
    ("AM", "asian_males", "Asian Males"),
    ("BF", "black_females", "Black Females"),
    ("BM", "black_males", "Black Males"),
    ("IF", "indian_females", "Indian Females"),
    ("IM", "indian_males", "Indian Males"),
    ("WF", "white_females", "White Females"),
    ("WM", "white_males", "White Males"),
)
DEMO_CODE_BY_CANONICAL = {canonical: code for code, canonical, _ in DEMOGRAPHICS}
DEMO_LABEL_BY_CANONICAL = {canonical: label for _, canonical, label in DEMOGRAPHICS}
DEMO_ORDER = {canonical: i for i, (_, canonical, _) in enumerate(DEMOGRAPHICS)}


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    original_root: Path
    obfuscated_root: Path
    expected_identities_per_demographic: int


@dataclass
class Inventory:
    root: Path
    images_by_relative_path: Dict[str, Path]
    images_by_identity: Dict[Tuple[str, str], List[str]]
    actual_demo_by_canonical: Dict[str, str]
    identities_by_canonical_demo: Dict[str, List[str]]


@dataclass(frozen=True)
class PairSpec:
    dataset: str
    demographic: str
    demographic_canonical: str
    demographic_code: str
    identity: str
    source_original_relative_path: str
    obfuscated_relative_path: str
    reference_original_relative_path: str
    source_original_path: Path
    obfuscated_path: Path
    reference_original_path: Path


@dataclass
class EmbeddingResult:
    embedding: Optional[np.ndarray]
    face_count: int
    face_confidence: Optional[float]
    error: str
    cache_hit: bool


class StructureError(RuntimeError):
    pass


def canonicalize_demographic(name: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")
    aliases = {
        "asian_female": "asian_females",
        "asian_male": "asian_males",
        "black_female": "black_females",
        "black_male": "black_males",
        "indian_female": "indian_females",
        "indian_male": "indian_males",
        "white_female": "white_females",
        "white_male": "white_males",
    }
    return aliases.get(value, value)


def portable_relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def format_list(items: Iterable[str], limit: int = 12) -> str:
    values = sorted(str(x) for x in items)
    if len(values) <= limit:
        return ", ".join(values)
    return ", ".join(values[:limit]) + f", ... (+{len(values) - limit} more)"


def scan_inventory(
    root: Path,
    *,
    dataset_name: str,
    tree_name: str,
    expected_identities_per_demographic: int,
) -> Inventory:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise StructureError(f"{dataset_name} {tree_name} root not found: {root}")

    visible_demo_dirs = sorted(
        (p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")),
        key=lambda p: p.name.casefold(),
    )
    canonical_to_actual: Dict[str, str] = {}
    for demo_dir in visible_demo_dirs:
        canonical = canonicalize_demographic(demo_dir.name)
        if canonical in canonical_to_actual:
            raise StructureError(
                f"{dataset_name} {tree_name}: demographic-name collision after normalization: "
                f"{canonical_to_actual[canonical]!r} and {demo_dir.name!r}"
            )
        canonical_to_actual[canonical] = demo_dir.name

    expected_demos = set(DEMO_CODE_BY_CANONICAL)
    observed_demos = set(canonical_to_actual)
    missing_demos = expected_demos - observed_demos
    extra_demos = observed_demos - expected_demos
    if missing_demos or extra_demos:
        raise StructureError(
            f"{dataset_name} {tree_name}: expected exactly the eight demographics. "
            f"Missing: [{format_list(missing_demos)}]. "
            f"Unexpected: [{format_list(extra_demos)}]."
        )

    images_by_relative_path: Dict[str, Path] = {}
    images_by_identity: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    identities_by_demo: Dict[str, List[str]] = {}
    errors: List[str] = []

    # Catch image files nested at an unexpected depth, not just direct children.
    for path in sorted(root.rglob("*"), key=lambda p: str(p).casefold()):
        if not path.is_file() or path.suffix.casefold() not in IMAGE_SUFFIXES:
            continue
        rel = path.relative_to(root)
        if len(rel.parts) != 3:
            errors.append(f"image must be root/demographic/identity/file: {rel.as_posix()}")
        if path.suffix.casefold() != ".jpg":
            errors.append(f"non-JPG image found: {rel.as_posix()}")

    for canonical in sorted(expected_demos, key=lambda d: DEMO_ORDER[d]):
        actual_demo = canonical_to_actual[canonical]
        demo_dir = root / actual_demo
        identity_dirs = sorted(
            (p for p in demo_dir.iterdir() if p.is_dir() and not p.name.startswith(".")),
            key=lambda p: p.name.casefold(),
        )
        identities_by_demo[canonical] = [p.name for p in identity_dirs]

        if len(identity_dirs) != expected_identities_per_demographic:
            errors.append(
                f"{actual_demo}: expected {expected_identities_per_demographic} identity folders, "
                f"found {len(identity_dirs)}"
            )

        duplicate_ids = {
            value for value in identities_by_demo[canonical]
            if identities_by_demo[canonical].count(value) > 1
        }
        if duplicate_ids:
            errors.append(f"{actual_demo}: duplicate identity names: {format_list(duplicate_ids)}")

        for identity_dir in identity_dirs:
            images = sorted(
                (
                    p for p in identity_dir.iterdir()
                    if p.is_file() and p.suffix.casefold() in IMAGE_SUFFIXES
                ),
                key=lambda p: p.name.casefold(),
            )
            if len(images) != 2:
                errors.append(
                    f"{actual_demo}/{identity_dir.name}: expected exactly 2 images, "
                    f"found {len(images)}"
                )

            seen_casefold: Set[str] = set()
            for image in images:
                rel_text = portable_relative(image, root)
                rel_casefold = rel_text.casefold()
                if rel_casefold in seen_casefold:
                    errors.append(
                        f"{actual_demo}/{identity_dir.name}: case-insensitive duplicate image name: "
                        f"{image.name}"
                    )
                seen_casefold.add(rel_casefold)
                if rel_text in images_by_relative_path:
                    errors.append(f"duplicate relative path: {rel_text}")
                images_by_relative_path[rel_text] = image.resolve()
                images_by_identity[(actual_demo, identity_dir.name)].append(rel_text)

    if errors:
        shown = "\n  - ".join(errors[:30])
        suffix = "" if len(errors) <= 30 else f"\n  - ... {len(errors) - 30} additional error(s)"
        raise StructureError(
            f"{dataset_name} {tree_name} structure validation failed with "
            f"{len(errors)} error(s):\n  - {shown}{suffix}"
        )

    expected_total = 8 * expected_identities_per_demographic * 2
    if len(images_by_relative_path) != expected_total:
        raise StructureError(
            f"{dataset_name} {tree_name}: expected {expected_total} JPG images, "
            f"found {len(images_by_relative_path)}"
        )

    return Inventory(
        root=root,
        images_by_relative_path=images_by_relative_path,
        images_by_identity=dict(images_by_identity),
        actual_demo_by_canonical=canonical_to_actual,
        identities_by_canonical_demo=identities_by_demo,
    )


def build_pairs(spec: DatasetSpec) -> Tuple[Inventory, Inventory, List[PairSpec]]:
    original_root = spec.original_root.expanduser().resolve()
    obfuscated_root = spec.obfuscated_root.expanduser().resolve()
    if original_root == obfuscated_root:
        raise StructureError(
            f"{spec.name}: original and edited roots resolve to the same directory: "
            f"{original_root}"
        )
    if original_root in obfuscated_root.parents or obfuscated_root in original_root.parents:
        raise StructureError(
            f"{spec.name}: original and edited roots must be separate, non-nested trees: "
            f"{original_root} vs {obfuscated_root}"
        )

    original = scan_inventory(
        original_root,
        dataset_name=spec.name,
        tree_name="original",
        expected_identities_per_demographic=spec.expected_identities_per_demographic,
    )
    obfuscated = scan_inventory(
        obfuscated_root,
        dataset_name=spec.name,
        tree_name="edited",
        expected_identities_per_demographic=spec.expected_identities_per_demographic,
    )

    original_rel = set(original.images_by_relative_path)
    obfuscated_rel = set(obfuscated.images_by_relative_path)
    missing_edited = original_rel - obfuscated_rel
    extra_edited = obfuscated_rel - original_rel
    if missing_edited or extra_edited:
        raise StructureError(
            f"{spec.name}: original and edited trees do not have identical relative paths. "
            f"Missing from edited ({len(missing_edited)}): "
            f"[{format_list(missing_edited)}]. "
            f"Extra in edited ({len(extra_edited)}): [{format_list(extra_edited)}]."
        )

    pairs: List[PairSpec] = []
    for canonical in sorted(DEMO_CODE_BY_CANONICAL, key=lambda d: DEMO_ORDER[d]):
        actual_demo = original.actual_demo_by_canonical[canonical]
        edited_actual_demo = obfuscated.actual_demo_by_canonical[canonical]
        if actual_demo != edited_actual_demo:
            raise StructureError(
                f"{spec.name}: demographic spelling/case differs between original "
                f"({actual_demo}) and edited ({edited_actual_demo}); "
                "exact relative paths are required"
            )

        identities = original.identities_by_canonical_demo[canonical]
        for identity in sorted(identities, key=str.casefold):
            rels = sorted(
                original.images_by_identity[(actual_demo, identity)],
                key=str.casefold,
            )
            if len(rels) != 2:
                # scan_inventory already reports this; retain this guard for safety.
                raise StructureError(
                    f"{spec.name}/{actual_demo}/{identity}: cannot create cross-photo pairs "
                    f"from {len(rels)} originals"
                )

            # The reference is chosen from the complete validated original set before
            # any face-detection/embedding attempts.  Failures therefore cannot change
            # which cross-photo reference is used.
            for source_index, source_rel in enumerate(rels):
                reference_rel = rels[1 - source_index]
                if source_rel == reference_rel:
                    raise AssertionError("cross-photo source and reference unexpectedly match")
                pairs.append(
                    PairSpec(
                        dataset=spec.name,
                        demographic=actual_demo,
                        demographic_canonical=canonical,
                        demographic_code=DEMO_CODE_BY_CANONICAL[canonical],
                        identity=identity,
                        source_original_relative_path=source_rel,
                        obfuscated_relative_path=source_rel,
                        reference_original_relative_path=reference_rel,
                        source_original_path=original.images_by_relative_path[source_rel],
                        obfuscated_path=obfuscated.images_by_relative_path[source_rel],
                        reference_original_path=original.images_by_relative_path[reference_rel],
                    )
                )

    expected_pairs = 8 * spec.expected_identities_per_demographic * 2
    if len(pairs) != expected_pairs:
        raise StructureError(
            f"{spec.name}: expected {expected_pairs} intended comparisons, built {len(pairs)}"
        )
    return original, obfuscated, pairs


def package_version(distribution: str) -> Optional[str]:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def arcface_weight_fingerprints() -> List[Dict[str, Any]]:
    """Fingerprint DeepFace ArcFace weight files when they are discoverable."""
    weights_root = Path.home() / ".deepface" / "weights"
    if not weights_root.is_dir():
        return []
    candidates = sorted(
        (
            path for path in weights_root.rglob("*")
            if path.is_file() and "arcface" in path.name.casefold()
        ),
        key=lambda path: str(path).casefold(),
    )
    return [
        {
            "path": str(path.resolve()),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in candidates
    ]


@functools.lru_cache(maxsize=None)
def file_cache_key(path: Path, config_signature: str) -> Tuple[str, int, int]:
    stat = path.stat()
    identity = {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "content_sha256": sha256_file(path),
        "config": config_signature,
    }
    raw = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), stat.st_size, stat.st_mtime_ns


class SQLiteEmbeddingCache:
    def __init__(self, path: Path, enabled: bool) -> None:
        self.path = path
        self.enabled = enabled
        self.connection: Optional[sqlite3.Connection] = None
        if enabled:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(str(path))
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    cache_key TEXT PRIMARY KEY,
                    image_path TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    config_signature TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    embedding_blob BLOB NOT NULL,
                    face_count INTEGER NOT NULL,
                    face_confidence REAL,
                    created_utc TEXT NOT NULL
                )
                """
            )
            self.connection.commit()

    def load(self, path: Path, config_signature: str) -> Optional[EmbeddingResult]:
        if not self.enabled or self.connection is None:
            return None
        key, _, _ = file_cache_key(path, config_signature)
        row = self.connection.execute(
            """
            SELECT embedding_dim, embedding_blob, face_count, face_confidence
            FROM embeddings WHERE cache_key = ?
            """,
            (key,),
        ).fetchone()
        if row is None:
            return None
        dim, blob, face_count, confidence = row
        vector = np.frombuffer(blob, dtype="<f4").copy()
        if (
            vector.size != int(dim)
            or vector.size == 0
            or not np.all(np.isfinite(vector))
            or float(np.linalg.norm(vector)) <= 1e-12
        ):
            return None
        return EmbeddingResult(
            embedding=vector,
            face_count=int(face_count),
            face_confidence=None if confidence is None else float(confidence),
            error="",
            cache_hit=True,
        )

    def save(
        self,
        path: Path,
        config_signature: str,
        result: EmbeddingResult,
    ) -> None:
        if (
            not self.enabled
            or self.connection is None
            or result.embedding is None
            or result.error
        ):
            return
        key, size, mtime_ns = file_cache_key(path, config_signature)
        vector = np.asarray(result.embedding, dtype="<f4").reshape(-1)
        self.connection.execute(
            """
            INSERT OR REPLACE INTO embeddings (
                cache_key, image_path, file_size, mtime_ns, config_signature,
                embedding_dim, embedding_blob, face_count, face_confidence,
                created_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key,
                str(path.resolve()),
                size,
                mtime_ns,
                config_signature,
                int(vector.size),
                sqlite3.Binary(vector.tobytes()),
                int(result.face_count),
                result.face_confidence,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self.connection.commit()

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None


def extract_embedding(
    path: Path,
    *,
    deepface: Any,
    detector_backend: str,
    normalization: str,
    strict_single_face: bool,
) -> EmbeddingResult:
    face_count = 0
    confidence: Optional[float] = None
    try:
        representations = deepface.represent(
            img_path=str(path),
            model_name=MODEL_NAME,
            detector_backend=detector_backend,
            enforce_detection=True,
            align=True,
            normalization=normalization,
        )
        if isinstance(representations, dict):
            representations = [representations]
        if not isinstance(representations, list) or not representations:
            raise RuntimeError("DeepFace returned no face representations")
        face_count = len(representations)
        first = representations[0]
        confidence = first.get("face_confidence")
        if confidence is not None:
            confidence = float(confidence)
        if strict_single_face and face_count != 1:
            raise RuntimeError(f"expected exactly one detected face, found {face_count}")

        # This deliberately matches the supplied evaluator, which uses reps[0].
        if "embedding" not in first:
            raise RuntimeError("DeepFace representation does not contain an embedding")
        embedding = np.asarray(first["embedding"], dtype=np.float32).reshape(-1)
        if embedding.size == 0 or not np.all(np.isfinite(embedding)):
            raise RuntimeError("ArcFace returned an empty or non-finite embedding")
        return EmbeddingResult(
            embedding=embedding,
            face_count=face_count,
            face_confidence=confidence,
            error="",
            cache_hit=False,
        )
    except Exception as exc:  # log the exact model/detector error for auditability
        return EmbeddingResult(
            embedding=None,
            face_count=face_count,
            face_confidence=confidence,
            error=f"{type(exc).__name__}: {exc}",
            cache_hit=False,
        )


def cosine_distance(first: np.ndarray, second: np.ndarray) -> float:
    # Keep float32 arithmetic to reproduce the supplied evaluator exactly.
    a = np.asarray(first, dtype=np.float32).reshape(-1)
    b = np.asarray(second, dtype=np.float32).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"embedding dimension mismatch: {a.shape} vs {b.shape}")
    a_norm = float(np.linalg.norm(a))
    b_norm = float(np.linalg.norm(b))
    if a_norm <= 1e-12 or b_norm <= 1e-12:
        raise ValueError("zero-norm ArcFace embedding")
    a = a / a_norm
    b = b / b_norm
    cosine = float(np.dot(a, b))
    return 1.0 - cosine


PAIR_FIELDS = [
    "dataset",
    "method",
    "scenario",
    "demographic_code",
    "demographic",
    "identity",
    "source_original_relative_path",
    "obfuscated_relative_path",
    "reference_original_relative_path",
    "source_original_path",
    "obfuscated_path",
    "reference_original_path",
    "status",
    "error",
    "obfuscated_face_count",
    "reference_face_count",
    "obfuscated_face_confidence",
    "reference_face_confidence",
    "obfuscated_embedding_cache_hit",
    "reference_embedding_cache_hit",
    "cosine_distance",
    "threshold",
    "attacker_verified",
    "obfuscation_success",
]


def evaluate_pairs(
    pairs: Sequence[PairSpec],
    embeddings: Dict[str, EmbeddingResult],
    threshold: float,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for pair in pairs:
        obfuscated = embeddings[str(pair.obfuscated_path)]
        reference = embeddings[str(pair.reference_original_path)]
        errors: List[str] = []
        if obfuscated.embedding is None:
            errors.append(f"obfuscated: {obfuscated.error}")
        if reference.embedding is None:
            errors.append(f"reference: {reference.error}")

        row: Dict[str, Any] = {
            "dataset": pair.dataset,
            "method": METHOD_NAME,
            "scenario": SCENARIO_NAME,
            "demographic_code": pair.demographic_code,
            "demographic": pair.demographic,
            "identity": pair.identity,
            "source_original_relative_path": pair.source_original_relative_path,
            "obfuscated_relative_path": pair.obfuscated_relative_path,
            "reference_original_relative_path": pair.reference_original_relative_path,
            "source_original_path": str(pair.source_original_path),
            "obfuscated_path": str(pair.obfuscated_path),
            "reference_original_path": str(pair.reference_original_path),
            "status": "embedding_failed" if errors else "ok",
            "error": " | ".join(errors),
            "obfuscated_face_count": obfuscated.face_count,
            "reference_face_count": reference.face_count,
            "obfuscated_face_confidence": obfuscated.face_confidence,
            "reference_face_confidence": reference.face_confidence,
            "obfuscated_embedding_cache_hit": int(obfuscated.cache_hit),
            "reference_embedding_cache_hit": int(reference.cache_hit),
            "cosine_distance": None,
            "threshold": threshold,
            "attacker_verified": None,
            "obfuscation_success": None,
        }
        if not errors:
            try:
                distance = cosine_distance(obfuscated.embedding, reference.embedding)
                # Match the supplied evaluator and the paper's explicit OSR rule.
                success = int(distance > threshold)
                row["cosine_distance"] = distance
                row["obfuscation_success"] = success
                row["attacker_verified"] = 1 - success
            except Exception as exc:
                row["status"] = "distance_failed"
                row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def safe_percent(numerator: int, denominator: int) -> Optional[float]:
    if denominator <= 0:
        return None
    return 100.0 * numerator / denominator


def summarize_rows(
    rows: Sequence[Dict[str, Any]],
    specs: Sequence[DatasetSpec],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    demographic_rows: List[Dict[str, Any]] = []
    dataset_rows: List[Dict[str, Any]] = []
    wide_rows: List[Dict[str, Any]] = []

    for spec in specs:
        dataset_pairs = [row for row in rows if row["dataset"] == spec.name]
        per_demo_osr: List[float] = []
        per_demo_output: List[Dict[str, Any]] = []

        for code, canonical, label in DEMOGRAPHICS:
            demo_pairs = [row for row in dataset_pairs if row["demographic_code"] == code]
            valid = [row for row in demo_pairs if row["status"] == "ok"]
            successes = sum(int(row["obfuscation_success"]) for row in valid)
            attacker_verified = len(valid) - successes
            intended = len(demo_pairs)
            failed = intended - len(valid)
            osr = safe_percent(successes, len(valid))
            coverage = safe_percent(len(valid), intended)
            if osr is not None:
                per_demo_osr.append(osr)

            valid_by_identity: Dict[str, int] = defaultdict(int)
            for row in valid:
                valid_by_identity[row["identity"]] += 1
            all_identities = {row["identity"] for row in demo_pairs}
            distances = [float(row["cosine_distance"]) for row in valid]
            out = {
                "dataset": spec.name,
                "method": METHOD_NAME,
                "scenario": SCENARIO_NAME,
                "demographic_code": code,
                "demographic": demo_pairs[0]["demographic"] if demo_pairs else label,
                "expected_identities": spec.expected_identities_per_demographic,
                "observed_identities": len(all_identities),
                "identities_with_0_valid_comparisons": sum(
                    valid_by_identity.get(identity, 0) == 0 for identity in all_identities
                ),
                "identities_with_1_valid_comparison": sum(
                    valid_by_identity.get(identity, 0) == 1 for identity in all_identities
                ),
                "identities_with_2_valid_comparisons": sum(
                    valid_by_identity.get(identity, 0) == 2 for identity in all_identities
                ),
                "intended_comparisons": intended,
                "valid_comparisons": len(valid),
                "failed_comparisons": failed,
                "coverage_percent": coverage,
                "attacker_verifications": attacker_verified,
                "obfuscation_successes": successes,
                "osr_percent": osr,
                "mean_cosine_distance": statistics.fmean(distances) if distances else None,
                "median_cosine_distance": statistics.median(distances) if distances else None,
            }
            demographic_rows.append(out)
            per_demo_output.append(out)

        intended_total = sum(int(row["intended_comparisons"]) for row in per_demo_output)
        valid_total = sum(int(row["valid_comparisons"]) for row in per_demo_output)
        failed_total = intended_total - valid_total
        successes_total = sum(int(row["obfuscation_successes"]) for row in per_demo_output)
        verified_total = valid_total - successes_total
        macro_osr = statistics.fmean(per_demo_osr) if len(per_demo_osr) == 8 else None
        micro_osr = safe_percent(successes_total, valid_total)
        dataset_summary = {
            "dataset": spec.name,
            "method": METHOD_NAME,
            "scenario": SCENARIO_NAME,
            "demographics": 8,
            "expected_identities_per_demographic": spec.expected_identities_per_demographic,
            "expected_total_identities": 8 * spec.expected_identities_per_demographic,
            "expected_total_images": 8 * spec.expected_identities_per_demographic * 2,
            "intended_comparisons": intended_total,
            "valid_comparisons": valid_total,
            "failed_comparisons": failed_total,
            "coverage_percent": safe_percent(valid_total, intended_total),
            "attacker_verifications": verified_total,
            "obfuscation_successes": successes_total,
            "paper_overall_macro_osr_percent": macro_osr,
            "diagnostic_micro_osr_percent": micro_osr,
        }
        dataset_rows.append(dataset_summary)

        wide: Dict[str, Any] = {
            "dataset": spec.name,
            "method": METHOD_NAME,
            "scenario": SCENARIO_NAME,
        }
        for row in per_demo_output:
            wide[row["demographic_code"]] = row["osr_percent"]
        wide["Overall"] = macro_osr
        wide["Micro_overall"] = micro_osr
        wide["Coverage_percent"] = dataset_summary["coverage_percent"]
        wide_rows.append(wide)

    return demographic_rows, dataset_rows, wide_rows


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: "" if row.get(field) is None else row.get(field) for field in fields})
    os.replace(temporary, path)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def display_number(value: Optional[float], digits: int = 2) -> str:
    return "NA" if value is None else f"{value:.{digits}f}"


def make_text_summary(
    specs: Sequence[DatasetSpec],
    demographic_rows: Sequence[Dict[str, Any]],
    dataset_rows: Sequence[Dict[str, Any]],
    *,
    threshold: float,
    detector_backend: str,
    normalization: str,
    collection_label: str,
) -> str:
    lines = [
        f"{collection_label} C3 EDITS: CROSS-PHOTO ARCFACE VERIFICATION ATTACK",
        "=" * 78,
        "Protocol: edited(A) vs original(B), and edited(B) vs original(A)",
        f"ArcFace cosine-distance threshold: {threshold:.6f}",
        f"Detector / alignment / normalization: {detector_backend} / True / {normalization}",
        f"Obfuscation success rule: cosine_distance > {threshold:.6f}",
        "Failure policy: failed embeddings are logged and excluded from the OSR denominator",
        "Overall policy: unweighted macro-average of the eight demographic OSRs",
        "",
    ]

    spec_by_name = {spec.name: spec for spec in specs}
    for dataset_summary in dataset_rows:
        dataset = dataset_summary["dataset"]
        spec = spec_by_name[dataset]
        lines.extend(
            [
                dataset,
                "-" * 78,
                f"Original root: {spec.original_root}",
                f"Edited root:   {spec.obfuscated_root}",
                "",
                f"{'Group':<8} {'Intended':>10} {'Valid':>8} {'Failed':>8} "
                f"{'Coverage':>10} {'Success':>9} {'OSR (%)':>9}",
                "-" * 78,
            ]
        )
        selected = [row for row in demographic_rows if row["dataset"] == dataset]
        selected.sort(key=lambda row: [d[0] for d in DEMOGRAPHICS].index(row["demographic_code"]))
        for row in selected:
            lines.append(
                f"{row['demographic_code']:<8} "
                f"{row['intended_comparisons']:>10d} "
                f"{row['valid_comparisons']:>8d} "
                f"{row['failed_comparisons']:>8d} "
                f"{display_number(row['coverage_percent']):>9}% "
                f"{row['obfuscation_successes']:>9d} "
                f"{display_number(row['osr_percent']):>9}"
            )
        lines.extend(
            [
                "-" * 78,
                f"Paper-style Overall OSR (macro): "
                f"{display_number(dataset_summary['paper_overall_macro_osr_percent'])}%",
                f"Diagnostic pooled OSR (micro):  "
                f"{display_number(dataset_summary['diagnostic_micro_osr_percent'])}%",
                f"Coverage: {dataset_summary['valid_comparisons']}/"
                f"{dataset_summary['intended_comparisons']} "
                f"({display_number(dataset_summary['coverage_percent'])}%)",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the paper's DeepFace ArcFace cross-photo attack on the "
            "three generated C3 edit datasets."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("delta28", "delta32", "delta32_vpush4"),
        default=("delta28", "delta32", "delta32_vpush4"),
        help="C3 settings to evaluate (default: all three).",
    )
    parser.add_argument(
        "--dataset-prefix",
        default="BFW",
        help="Prefix used in dataset labels and generated folder names.",
    )
    parser.add_argument(
        "--expected-identities-per-demographic",
        type=int,
        default=82,
        help="Use 82 for BFW and 100 for Subset100.",
    )
    parser.add_argument(
        "--original-root",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFWsubset_balanced_82x2_after_human/BFW"
        ),
    )
    parser.add_argument(
        "--delta28-root",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFWsubset_balanced_82x2_after_human/"
            "BFW_C_race_black_svm_c3_delta28"
        ),
    )
    parser.add_argument(
        "--delta32-root",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFWsubset_balanced_82x2_after_human/"
            "BFW_C_race_black_svm_c3_delta32"
        ),
    )
    parser.add_argument(
        "--delta32-vpush4-root",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFWsubset_balanced_82x2_after_human/"
            "BFW_C_race_black_svm_c3_delta32_vpush4"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "results_arcface_bfw_c3_crossphoto"
        ),
    )
    parser.add_argument("--threshold", type=float, default=PAPER_THRESHOLD)
    parser.add_argument("--detector-backend", default="mtcnn")
    parser.add_argument(
        "--normalization",
        default="base",
        help=(
            "DeepFace preprocessing normalization. 'base' matches the supplied working "
            "evaluator's default (default: base)."
        ),
    )
    parser.add_argument(
        "--gpu",
        default="0",
        help="CUDA_VISIBLE_DEVICES value; use 'cpu' to disable CUDA (default: 0).",
    )
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument(
        "--strict-single-face",
        action="store_true",
        help="Treat multiple detected faces as an embedding failure instead of using reps[0].",
    )
    parser.add_argument(
        "--fail-on-embedding-error",
        action="store_true",
        help="Write all reports, then return a nonzero exit status if any comparison failed.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Do not read or write the persistent SQLite embedding cache.",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Ignore cached embeddings for this run; newly computed successes update the cache.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate both directory trees and intended pairs, then exit before DeepFace inference.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    if not np.isfinite(args.threshold):
        raise ValueError("--threshold must be finite")
    if args.progress_every <= 0:
        raise ValueError("--progress-every must be greater than zero")
    if args.expected_identities_per_demographic <= 0:
        raise ValueError("--expected-identities-per-demographic must be positive")
    args.dataset_prefix = args.dataset_prefix.strip()
    if not args.dataset_prefix or any(
        character in args.dataset_prefix for character in "/\\"
    ):
        raise ValueError("--dataset-prefix must be a non-empty folder-safe name")

    selected = list(dict.fromkeys(args.datasets))
    specs: List[DatasetSpec] = []
    original_root = args.original_root.expanduser().resolve()
    if "delta28" in selected:
        specs.append(
            DatasetSpec(
                name=f"{args.dataset_prefix}_C_race_black_svm_c3_delta28",
                original_root=original_root,
                obfuscated_root=args.delta28_root.expanduser().resolve(),
                expected_identities_per_demographic=(
                    args.expected_identities_per_demographic
                ),
            )
        )
    if "delta32" in selected:
        specs.append(
            DatasetSpec(
                name=f"{args.dataset_prefix}_C_race_black_svm_c3_delta32",
                original_root=original_root,
                obfuscated_root=args.delta32_root.expanduser().resolve(),
                expected_identities_per_demographic=(
                    args.expected_identities_per_demographic
                ),
            )
        )
    if "delta32_vpush4" in selected:
        specs.append(
            DatasetSpec(
                name=(
                    f"{args.dataset_prefix}_C_race_black_svm_c3_"
                    "delta32_vpush4"
                ),
                original_root=original_root,
                obfuscated_root=args.delta32_vpush4_root.expanduser().resolve(),
                expected_identities_per_demographic=(
                    args.expected_identities_per_demographic
                ),
            )
        )
    if not specs:
        raise ValueError("no datasets selected")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    all_pairs: List[PairSpec] = []
    observed_structure: List[Dict[str, Any]] = []
    print(
        "[INFO] Validating dataset structures and exact original/edited path parity...",
        flush=True,
    )
    for spec in specs:
        original, obfuscated, pairs = build_pairs(spec)
        all_pairs.extend(pairs)
        observed_structure.append(
            {
                "dataset": spec.name,
                "original_root": str(original.root),
                "obfuscated_root": str(obfuscated.root),
                "expected_identities_per_demographic": spec.expected_identities_per_demographic,
                "original_images": len(original.images_by_relative_path),
                "obfuscated_images": len(obfuscated.images_by_relative_path),
                "intended_cross_photo_comparisons": len(pairs),
            }
        )
        print(
            f"[OK] {spec.name}: {len(original.images_by_relative_path):,} originals, "
            f"{len(obfuscated.images_by_relative_path):,} edited images, "
            f"{len(pairs):,} directed cross-photo comparisons",
            flush=True,
        )

    validation_payload = {
        "status": "PASS",
        "protocol": "edited(A) vs original(B); edited(B) vs original(A)",
        "datasets": observed_structure,
    }
    if args.validate_only:
        validation_path = output_dir / "validation_only.json"
        write_text_atomic(
            validation_path,
            json.dumps(validation_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        )
        print(f"[DONE] Validation passed. Report: {validation_path}", flush=True)
        return 0

    # A full run supersedes the fixed-name reports from any earlier run.  Remove
    # only those known report files (never the embedding cache), then publish an
    # in-progress marker.  If the process is interrupted, the marker remains and
    # no stale prior table can be mistaken for the new run.
    for filename in REPORT_FILENAMES:
        old_path = output_dir / filename
        if old_path.is_file():
            old_path.unlink()
    run_started_utc = datetime.now(timezone.utc).isoformat()
    status_path = output_dir / "run_status.json"
    write_text_atomic(
        status_path,
        json.dumps(
            {
                "status": "IN_PROGRESS",
                "started_utc": run_started_utc,
                "datasets": [spec.name for spec in specs],
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n",
    )
    validation_path = output_dir / "validation.json"
    write_text_atomic(
        validation_path,
        json.dumps(validation_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )

    # These environment variables must be set before importing DeepFace/TensorFlow.
    gpu_value = str(args.gpu).strip()
    os.environ["CUDA_VISIBLE_DEVICES"] = (
        "-1" if gpu_value.casefold() in {"cpu", "none", "-1"} else gpu_value
    )
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    random.seed(args.seed)
    np.random.seed(args.seed)

    print(
        f"[INFO] Loading DeepFace {MODEL_NAME}; detector={args.detector_backend}, "
        f"align=True, normalization={args.normalization}",
        flush=True,
    )
    from deepface import DeepFace  # imported only after CUDA environment selection

    # Build once now so model/download errors occur before the long dataset loop.
    DeepFace.build_model(MODEL_NAME)

    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "deepface": package_version("deepface"),
        "tensorflow": package_version("tensorflow"),
        "keras": package_version("keras"),
        "mtcnn": package_version("mtcnn"),
        "platform": platform.platform(),
    }
    weight_fingerprints = arcface_weight_fingerprints()
    config_signature = json.dumps(
        {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "model": MODEL_NAME,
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

    cache_path = output_dir / "arcface_embedding_cache.sqlite3"
    cache = SQLiteEmbeddingCache(cache_path, enabled=not args.no_cache)
    embeddings: Dict[str, EmbeddingResult] = {}
    path_contexts: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    for pair in all_pairs:
        path_contexts[str(pair.obfuscated_path)].add((pair.dataset, "obfuscated"))
        path_contexts[str(pair.reference_original_path)].add((pair.dataset, "reference_original"))
    unique_paths = sorted(path_contexts, key=str.casefold)

    try:
        for index, path_text in enumerate(unique_paths, start=1):
            path = Path(path_text)
            cached = None if args.recompute else cache.load(path, config_signature)
            if cached is not None:
                result = cached
            else:
                result = extract_embedding(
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
                success_count = sum(r.embedding is not None for r in embeddings.values())
                cache_hits = sum(r.cache_hit for r in embeddings.values())
                print(
                    f"[INFO] Embeddings {index:,}/{len(unique_paths):,}; "
                    f"successful={success_count:,}; failed={index - success_count:,}; "
                    f"cache_hits={cache_hits:,}",
                    flush=True,
                )
    finally:
        cache.close()

    pair_rows = evaluate_pairs(all_pairs, embeddings, args.threshold)
    demographic_rows, dataset_rows, wide_rows = summarize_rows(pair_rows, specs)

    demographic_fields = [
        "dataset", "method", "scenario", "demographic_code", "demographic",
        "expected_identities", "observed_identities",
        "identities_with_0_valid_comparisons",
        "identities_with_1_valid_comparison",
        "identities_with_2_valid_comparisons",
        "intended_comparisons", "valid_comparisons", "failed_comparisons",
        "coverage_percent", "attacker_verifications", "obfuscation_successes",
        "osr_percent", "mean_cosine_distance", "median_cosine_distance",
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
        "dataset", "method", "scenario",
        "AF", "AM", "BF", "BM", "IF", "IM", "WF", "WM",
        "Overall", "Micro_overall", "Coverage_percent",
    ]

    write_csv(output_dir / "arcface_crossphoto_pairs.csv", pair_rows, PAIR_FIELDS)
    write_csv(
        output_dir / "arcface_crossphoto_osr_by_demographic.csv",
        demographic_rows,
        demographic_fields,
    )
    write_csv(
        output_dir / "arcface_crossphoto_dataset_summary.csv",
        dataset_rows,
        dataset_fields,
    )
    write_csv(output_dir / "arcface_crossphoto_paper_table.csv", wide_rows, table_fields)

    failed_pair_rows = [row for row in pair_rows if row["status"] != "ok"]
    write_csv(output_dir / "arcface_crossphoto_failures.csv", failed_pair_rows, PAIR_FIELDS)

    embedding_failure_rows: List[Dict[str, Any]] = []
    for path_text in unique_paths:
        result = embeddings[path_text]
        if not result.error:
            continue
        contexts = sorted(path_contexts[path_text])
        embedding_failure_rows.append(
            {
                "image_path": path_text,
                "datasets": ";".join(sorted({item[0] for item in contexts})),
                "roles": ";".join(sorted({item[1] for item in contexts})),
                "error": result.error,
            }
        )
    write_csv(
        output_dir / "arcface_embedding_failures.csv",
        embedding_failure_rows,
        ["image_path", "datasets", "roles", "error"],
    )

    text_summary = make_text_summary(
        specs,
        demographic_rows,
        dataset_rows,
        threshold=args.threshold,
        detector_backend=args.detector_backend,
        normalization=args.normalization,
        collection_label=args.dataset_prefix.upper(),
    )
    write_text_atomic(
        output_dir / "arcface_crossphoto_summary.txt",
        text_summary,
    )

    any_failures = any(row["failed_comparisons"] > 0 for row in dataset_rows)
    any_missing_demo_osr = any(
        row["paper_overall_macro_osr_percent"] is None for row in dataset_rows
    )
    if any_missing_demo_osr:
        final_status = "COMPLETED_INVALID_MISSING_DEMOGRAPHIC_OSR"
    elif any_failures:
        final_status = "COMPLETED_WITH_EMBEDDING_FAILURES"
    else:
        final_status = "COMPLETE"
    completed_utc = datetime.now(timezone.utc).isoformat()

    multi_face_images = [
        path for path, result in embeddings.items()
        if result.embedding is not None and result.face_count > 1
    ]
    metadata = {
        "status": final_status,
        "started_utc": run_started_utc,
        "completed_utc": completed_utc,
        "protocol": {
            "method": METHOD_NAME,
            "scenario": SCENARIO_NAME,
            "pairing": "edited(A) vs original(B); edited(B) vs original(A)",
            "model": MODEL_NAME,
            "distance": "cosine distance = 1 - cosine similarity",
            "threshold": args.threshold,
            "obfuscation_success_rule": f"cosine_distance > {args.threshold}",
            "attacker_verified_rule_used_for_complete_partition": (
                f"cosine_distance <= {args.threshold}"
            ),
            "detector_backend": args.detector_backend,
            "enforce_detection": True,
            "align": True,
            "normalization": args.normalization,
            "multi_face_policy": (
                "fail unless exactly one face"
                if args.strict_single_face
                else "use DeepFace representations[0] and record face_count"
            ),
            "embedding_failure_policy": (
                "log separately and exclude failed comparisons from OSR denominator"
            ),
            "paper_overall_policy": "unweighted macro mean of eight demographic OSRs",
            "diagnostic_overall_policy": "pooled micro success rate over valid comparisons",
        },
        "environment": {
            **versions,
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "TF_FORCE_GPU_ALLOW_GROWTH": os.environ.get("TF_FORCE_GPU_ALLOW_GROWTH"),
            "seed": args.seed,
        },
        "arcface_weight_fingerprints": weight_fingerprints,
        "datasets": observed_structure,
        "results": dataset_rows,
        "demographic_results": demographic_rows,
        "embedding_audit": {
            "unique_images_requested": len(unique_paths),
            "successful_embeddings": sum(
                result.embedding is not None for result in embeddings.values()
            ),
            "failed_embeddings": len(embedding_failure_rows),
            "multiple_face_images_used": len(multi_face_images),
            "multiple_face_image_paths": multi_face_images,
            "cache_enabled": not args.no_cache,
            "cache_path": None if args.no_cache else str(cache_path),
            "recompute_requested": bool(args.recompute),
        },
        "outputs": {
            "pairs": str(output_dir / "arcface_crossphoto_pairs.csv"),
            "demographic_summary": str(
                output_dir / "arcface_crossphoto_osr_by_demographic.csv"
            ),
            "dataset_summary": str(
                output_dir / "arcface_crossphoto_dataset_summary.csv"
            ),
            "paper_table": str(output_dir / "arcface_crossphoto_paper_table.csv"),
            "failures": str(output_dir / "arcface_crossphoto_failures.csv"),
            "embedding_failures": str(output_dir / "arcface_embedding_failures.csv"),
            "text_summary": str(output_dir / "arcface_crossphoto_summary.txt"),
            "run_status": str(status_path),
        },
    }
    write_text_atomic(
        output_dir / "arcface_crossphoto_metadata.json",
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    write_text_atomic(
        status_path,
        json.dumps(
            {
                "status": final_status,
                "started_utc": run_started_utc,
                "completed_utc": completed_utc,
                "datasets": [spec.name for spec in specs],
                "results_metadata": str(
                    output_dir / "arcface_crossphoto_metadata.json"
                ),
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n",
    )

    print("\n" + text_summary, end="", flush=True)
    print(f"[DONE] Results written to: {output_dir}", flush=True)
    print(
        "[DONE] Send arcface_crossphoto_summary.txt and "
        "arcface_crossphoto_paper_table.csv for the paper text/table.",
        flush=True,
    )

    if args.fail_on_embedding_error and any_failures:
        print("[ERROR] Embedding failures occurred (--fail-on-embedding-error).", file=sys.stderr)
        return 2
    if any_missing_demo_osr:
        print(
            "[ERROR] At least one demographic had no valid comparisons; paper Overall is undefined.",
            file=sys.stderr,
        )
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
