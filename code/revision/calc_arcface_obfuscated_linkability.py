#!/usr/bin/env python3
"""Evaluate obfuscated-to-obfuscated face linkability with ArcFace.

For every method and identity, the evaluator compares the two obfuscated
photographs of that identity (edited A versus edited B).  These genuine pairs
measure whether an attacker can still link two independently obfuscated
photographs.  It also constructs within-demographic, cross-identity impostor
pairs so that false-match rate, ROC AUC, and EER can be reported alongside the
fixed-threshold link rate.

The evaluator deliberately matches the paper's existing ArcFace pipeline:
DeepFace ArcFace embeddings, MTCNN detection, alignment enabled, ``base``
normalization, and cosine-distance threshold 0.69.  Existing SQLite embedding
caches from the cross-photo evaluation can be supplied with ``--read-cache``.
Use ``--cache-only`` to reproduce metrics from those caches without access to
the image trees, DeepFace, or a GPU.

Example (cache-only)::

    python3 calc_arcface_obfuscated_linkability.py \
      --dataset BFW --expected-identities-per-demographic 82 \
      --method C3_delta28=/path/to/BFW_C_race_black_svm_c3_delta28 \
      --read-cache /path/to/arcface_embedding_cache.sqlite3 \
      --cache-only --output-dir results_linkability_bfw

Embedding caches contain biometric templates and should be protected.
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
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np


MODEL_NAME = "ArcFace"
PAPER_THRESHOLD = 0.69
CACHE_SCHEMA_VERSION = 2
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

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
DEMO_BY_CANONICAL = {canonical: (code, label) for code, canonical, label in DEMOGRAPHICS}


@dataclass(frozen=True)
class MethodSpec:
    label: str
    root_text: str


@dataclass
class EmbeddingRecord:
    image_path: str
    vector: np.ndarray
    face_count: int
    face_confidence: Optional[float]
    config_signature: str
    cache_key: str
    file_size: int
    mtime_ns: int
    created_utc: str


@dataclass
class ImageEmbedding:
    relative_path: str
    absolute_path: str
    vector: Optional[np.ndarray]
    error: str = ""
    cache_source: str = ""


def normalize_path_text(value: str) -> str:
    return value.replace("\\", "/").rstrip("/")


def normalize_demographic(value: str) -> str:
    cleaned = re.sub(r"[^a-z]", "", value.casefold())
    aliases = {
        "asianfemale": "asian_females",
        "asianfemales": "asian_females",
        "asianmale": "asian_males",
        "asianmales": "asian_males",
        "blackfemale": "black_females",
        "blackfemales": "black_females",
        "blackmale": "black_males",
        "blackmales": "black_males",
        "indianfemale": "indian_females",
        "indianfemales": "indian_females",
        "indianmale": "indian_males",
        "indianmales": "indian_males",
        "whitefemale": "white_females",
        "whitefemales": "white_females",
        "whitemale": "white_males",
        "whitemales": "white_males",
    }
    if cleaned not in aliases:
        raise ValueError(f"unrecognized demographic directory: {value}")
    return aliases[cleaned]


def parse_method(text: str) -> MethodSpec:
    if "=" not in text:
        raise argparse.ArgumentTypeError("--method must have the form LABEL=ROOT")
    label, root = text.split("=", 1)
    label = label.strip()
    root = normalize_path_text(root.strip())
    if not label or not root:
        raise argparse.ArgumentTypeError("--method requires non-empty LABEL and ROOT")
    return MethodSpec(label=label, root_text=root)


def package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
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
    weights_root = Path.home() / ".deepface" / "weights"
    if not weights_root.is_dir():
        return []
    candidates = sorted(
        (
            path
            for path in weights_root.rglob("*")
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


def cache_signature_is_compatible(signature: str) -> bool:
    try:
        value = json.loads(signature)
    except (TypeError, json.JSONDecodeError):
        return False
    return (
        value.get("cache_schema_version") == CACHE_SCHEMA_VERSION
        and value.get("model") == MODEL_NAME
        and value.get("detector_backend") == "mtcnn"
        and value.get("enforce_detection") is True
        and value.get("align") is True
        and value.get("normalization") == "base"
        and value.get("strict_single_face") is False
    )


def live_config_signature() -> str:
    value = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "model": MODEL_NAME,
        "detector_backend": "mtcnn",
        "enforce_detection": True,
        "align": True,
        "normalization": "base",
        "strict_single_face": False,
        "deepface_version": package_version("deepface"),
        "tensorflow_version": package_version("tensorflow"),
        "keras_version": package_version("keras"),
        "mtcnn_version": package_version("mtcnn"),
        "arcface_weight_fingerprints": arcface_weight_fingerprints(),
    }
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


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


def create_cache_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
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
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_embeddings_path_config "
        "ON embeddings(image_path, config_signature)"
    )
    connection.commit()


def row_to_record(row: Sequence[Any]) -> Optional[EmbeddingRecord]:
    (
        cache_key,
        image_path,
        file_size,
        mtime_ns,
        signature,
        dimension,
        blob,
        face_count,
        confidence,
        created_utc,
    ) = row
    vector = np.frombuffer(blob, dtype="<f4").copy()
    if (
        vector.size != int(dimension)
        or vector.size == 0
        or not np.all(np.isfinite(vector))
        or float(np.linalg.norm(vector)) <= 1e-12
    ):
        return None
    return EmbeddingRecord(
        image_path=normalize_path_text(str(image_path)),
        vector=vector,
        face_count=int(face_count),
        face_confidence=None if confidence is None else float(confidence),
        config_signature=str(signature),
        cache_key=str(cache_key),
        file_size=int(file_size),
        mtime_ns=int(mtime_ns),
        created_utc=str(created_utc),
    )


def read_cache_records(path: Path) -> Iterator[EmbeddingRecord]:
    if not path.is_file():
        raise FileNotFoundError(f"read cache not found: {path}")
    connection = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            """
            SELECT cache_key, image_path, file_size, mtime_ns, config_signature,
                   embedding_dim, embedding_blob, face_count, face_confidence,
                   created_utc
            FROM embeddings
            """
        )
        for row in rows:
            record = row_to_record(row)
            if record is not None:
                yield record
    finally:
        connection.close()


def read_connection_records(
    connection: sqlite3.Connection,
) -> Iterator[EmbeddingRecord]:
    rows = connection.execute(
        """
        SELECT cache_key, image_path, file_size, mtime_ns, config_signature,
               embedding_dim, embedding_blob, face_count, face_confidence,
               created_utc
        FROM embeddings
        """
    )
    for row in rows:
        record = row_to_record(row)
        if record is not None:
            yield record


def insert_record(connection: sqlite3.Connection, record: EmbeddingRecord) -> None:
    vector = np.asarray(record.vector, dtype="<f4").reshape(-1)
    connection.execute(
        """
        INSERT OR IGNORE INTO embeddings (
            cache_key, image_path, file_size, mtime_ns, config_signature,
            embedding_dim, embedding_blob, face_count, face_confidence,
            created_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.cache_key,
            record.image_path,
            record.file_size,
            record.mtime_ns,
            record.config_signature,
            int(vector.size),
            sqlite3.Binary(vector.tobytes()),
            record.face_count,
            record.face_confidence,
            record.created_utc,
        ),
    )


def load_caches(
    paths: Sequence[Path],
    writable_connection: sqlite3.Connection,
    writable_path: Path,
    selected_signature: Optional[str] = None,
) -> Tuple[Dict[str, List[EmbeddingRecord]], Dict[str, int]]:
    by_path: Dict[str, List[EmbeddingRecord]] = defaultdict(list)
    counts: Dict[str, int] = {}
    resumed = 0
    for record in read_connection_records(writable_connection):
        if not cache_signature_is_compatible(record.config_signature):
            continue
        if selected_signature is not None and record.config_signature != selected_signature:
            continue
        by_path[record.image_path].append(record)
        resumed += 1
    counts[f"{writable_path} (resumed)"] = resumed

    for path in paths:
        if path.resolve() == writable_path.resolve():
            continue
        count = 0
        for record in read_cache_records(path):
            if not cache_signature_is_compatible(record.config_signature):
                continue
            if selected_signature is not None and record.config_signature != selected_signature:
                continue
            by_path[record.image_path].append(record)
            insert_record(writable_connection, record)
            count += 1
        writable_connection.commit()
        counts[str(path)] = count
    return by_path, counts


def extract_embedding(path: Path, deepface: Any) -> Tuple[Optional[np.ndarray], int, Optional[float], str]:
    face_count = 0
    confidence: Optional[float] = None
    try:
        representations = deepface.represent(
            img_path=str(path),
            model_name=MODEL_NAME,
            detector_backend="mtcnn",
            enforce_detection=True,
            align=True,
            normalization="base",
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
        vector = np.asarray(first["embedding"], dtype=np.float32).reshape(-1)
        if vector.size == 0 or not np.all(np.isfinite(vector)):
            raise RuntimeError("ArcFace returned an empty or non-finite embedding")
        return vector, face_count, confidence, ""
    except Exception as exc:
        return None, face_count, confidence, f"{type(exc).__name__}: {exc}"


def cosine_distance(first: np.ndarray, second: np.ndarray) -> float:
    a = np.asarray(first, dtype=np.float32).reshape(-1)
    b = np.asarray(second, dtype=np.float32).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"embedding dimension mismatch: {a.shape} vs {b.shape}")
    a_norm = float(np.linalg.norm(a))
    b_norm = float(np.linalg.norm(b))
    if a_norm <= 1e-12 or b_norm <= 1e-12:
        raise ValueError("zero-norm ArcFace embedding")
    return 1.0 - float(np.dot(a / a_norm, b / b_norm))


def relative_components(path_text: str, root_text: str) -> Optional[Tuple[str, str, str]]:
    normalized_path = normalize_path_text(path_text)
    normalized_root = normalize_path_text(root_text)
    prefix = normalized_root + "/"
    if not normalized_path.casefold().startswith(prefix.casefold()):
        return None
    relative = normalized_path[len(prefix):]
    parts = relative.split("/")
    if len(parts) != 3 or not all(parts):
        return None
    canonical = normalize_demographic(parts[0])
    return canonical, parts[1], relative


def scan_live_tree(spec: MethodSpec) -> Dict[Tuple[str, str], List[Tuple[str, str]]]:
    root = Path(spec.root_text)
    if not root.is_dir():
        raise FileNotFoundError(f"method root not found: {root}")
    inventory: Dict[Tuple[str, str], List[Tuple[str, str]]] = defaultdict(list)
    for demo_dir in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name.casefold()):
        canonical = normalize_demographic(demo_dir.name)
        for identity_dir in sorted((p for p in demo_dir.iterdir() if p.is_dir()), key=lambda p: p.name.casefold()):
            images = sorted(
                (
                    p
                    for p in identity_dir.iterdir()
                    if p.is_file() and p.suffix.casefold() in IMAGE_SUFFIXES
                ),
                key=lambda p: p.name.casefold(),
            )
            for image in images:
                inventory[(canonical, identity_dir.name)].append(
                    (image.relative_to(root).as_posix(), normalize_path_text(str(image.resolve())))
                )
    return inventory


def inventory_from_cache(
    spec: MethodSpec,
    cache_records: Mapping[str, List[EmbeddingRecord]],
) -> Dict[Tuple[str, str], List[Tuple[str, str]]]:
    inventory: Dict[Tuple[str, str], List[Tuple[str, str]]] = defaultdict(list)
    for path_text in cache_records:
        components = relative_components(path_text, spec.root_text)
        if components is None:
            continue
        canonical, identity, relative = components
        inventory[(canonical, identity)].append((relative, path_text))
    for key in inventory:
        inventory[key] = sorted(set(inventory[key]), key=lambda item: item[0].casefold())
    return inventory


def select_cached_record(
    records: Sequence[EmbeddingRecord],
    selected_signature: str,
) -> Optional[EmbeddingRecord]:
    matching = [record for record in records if record.config_signature == selected_signature]
    if not matching:
        return None
    matching.sort(key=lambda record: record.created_utc)
    return matching[-1]


def calculate_auc_and_eer(
    genuine_distances: Sequence[float],
    impostor_distances: Sequence[float],
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not genuine_distances or not impostor_distances:
        return None, None, None
    genuine = np.sort(np.asarray(genuine_distances, dtype=np.float64))
    impostor = np.sort(np.asarray(impostor_distances, dtype=np.float64))

    lower = np.searchsorted(impostor, genuine, side="left")
    upper = np.searchsorted(impostor, genuine, side="right")
    auc = float(np.mean((len(impostor) - upper) + 0.5 * (upper - lower)) / len(impostor))

    thresholds = np.unique(np.concatenate((genuine, impostor)))
    false_nonmatch = 1.0 - np.searchsorted(genuine, thresholds, side="right") / len(genuine)
    false_match = np.searchsorted(impostor, thresholds, side="right") / len(impostor)
    index = int(np.argmin(np.abs(false_nonmatch - false_match)))
    eer = float((false_nonmatch[index] + false_match[index]) / 2.0)
    return auc, eer, float(thresholds[index])


def safe_percent(numerator: int, denominator: int) -> Optional[float]:
    return None if denominator == 0 else 100.0 * numerator / denominator


def safe_mean(values: Sequence[float]) -> Optional[float]:
    return None if not values else float(np.mean(np.asarray(values, dtype=np.float64)))


def safe_median(values: Sequence[float]) -> Optional[float]:
    return None if not values else float(np.median(np.asarray(values, dtype=np.float64)))


def atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def atomic_write_text(path: Path, value: str) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--dataset", required=True)
    result.add_argument("--expected-identities-per-demographic", required=True, type=int)
    result.add_argument("--method", action="append", type=parse_method, required=True, metavar="LABEL=ROOT")
    result.add_argument("--output-dir", required=True, type=Path)
    result.add_argument("--read-cache", action="append", type=Path, default=[])
    result.add_argument("--cache-only", action="store_true")
    result.add_argument(
        "--exclude-identities",
        type=Path,
        help=(
            "Optional text file containing one identity per line. Lines beginning "
            "with # are ignored."
        ),
    )
    result.add_argument("--threshold", type=float, default=PAPER_THRESHOLD)
    result.add_argument("--negative-mode", choices=("all", "cyclic"), default="all")
    result.add_argument(
        "--pair-log",
        choices=("genuine", "all"),
        default="genuine",
        help=(
            "Write only genuine edited--edited pairs by default. Use 'all' to "
            "also write every impostor pair; this can consume substantial disk space."
        ),
    )
    result.add_argument("--gpu", default="0")
    result.add_argument("--progress-every", type=int, default=100)
    return result


def load_excluded_identities(path: Optional[Path]) -> set[str]:
    if path is None:
        return set()
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"identity exclusion file not found: {path}")
    excluded: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        value = raw_line.split("#", 1)[0].strip()
        if value:
            excluded.add(value)
    return excluded


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parser().parse_args(argv)
    if args.expected_identities_per_demographic <= 0:
        raise SystemExit("--expected-identities-per-demographic must be positive")
    if not (0.0 <= args.threshold <= 2.0):
        raise SystemExit("--threshold must be in [0, 2]")
    labels = [spec.label for spec in args.method]
    if len(labels) != len(set(labels)):
        raise SystemExit("--method labels must be unique")
    excluded_identities = load_excluded_identities(args.exclude_identities)

    if args.cache_only:
        selected_signature: Optional[str] = None
        deepface = None
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.gpu.casefold() == "cpu" else args.gpu
        os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        from deepface import DeepFace

        DeepFace.build_model(MODEL_NAME)
        deepface = DeepFace
        selected_signature = live_config_signature()

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    writable_cache_path = output_dir / "arcface_embedding_cache.sqlite3"
    writable_cache = sqlite3.connect(str(writable_cache_path))
    create_cache_schema(writable_cache)

    cache_records, imported_cache_counts = load_caches(
        args.read_cache,
        writable_cache,
        writable_cache_path,
        selected_signature=selected_signature,
    )

    inventories: Dict[str, Dict[Tuple[str, str], List[Tuple[str, str]]]] = {}
    for spec in args.method:
        if args.cache_only:
            inventory = inventory_from_cache(spec, cache_records)
            if not inventory:
                raise SystemExit(
                    f"no compatible cached embeddings found below method root {spec.root_text}"
                )
        else:
            inventory = scan_live_tree(spec)
        inventories[spec.label] = inventory

    identity_demographics: Dict[str, set[str]] = defaultdict(set)
    for inventory in inventories.values():
        for demographic, identity in inventory:
            identity_demographics[identity].add(demographic)
    inconsistent = {
        identity: sorted(groups)
        for identity, groups in identity_demographics.items()
        if len(groups) != 1
    }
    if inconsistent:
        raise SystemExit(
            "identity identifiers map to inconsistent demographic folders across "
            f"methods: {inconsistent}"
        )
    unknown_exclusions = excluded_identities.difference(identity_demographics)
    if unknown_exclusions:
        raise SystemExit(
            "excluded identities do not occur in any selected method inventory: "
            + ", ".join(sorted(unknown_exclusions))
        )
    excluded_demographics = Counter(
        next(iter(identity_demographics[identity]))
        for identity in excluded_identities
    )
    if excluded_identities:
        inventories = {
            label: {
                key: images
                for key, images in inventory.items()
                if key[1] not in excluded_identities
            }
            for label, inventory in inventories.items()
        }

    relevant_signatures = {
        record.config_signature
        for spec in args.method
        for path_text, records in cache_records.items()
        if relative_components(path_text, spec.root_text) is not None
        for record in records
    }
    if args.cache_only:
        if len(relevant_signatures) != 1:
            raise SystemExit(
                "cache-only evaluation requires exactly one compatible ArcFace "
                f"configuration signature; found {len(relevant_signatures)}"
            )
        selected_signature = next(iter(relevant_signatures))
    assert selected_signature is not None

    failures: List[Dict[str, Any]] = []
    embeddings: Dict[str, Dict[Tuple[str, str], List[ImageEmbedding]]] = {}
    processed = 0
    for spec in args.method:
        method_embeddings: Dict[Tuple[str, str], List[ImageEmbedding]] = defaultdict(list)
        for (canonical, identity), images in sorted(inventories[spec.label].items()):
            if len(images) != 2:
                failures.append(
                    {
                        "dataset": args.dataset,
                        "method": spec.label,
                        "demographic": canonical,
                        "identity": identity,
                        "image_path": "",
                        "stage": "inventory",
                        "error": f"expected_2_images_found_{len(images)}",
                    }
                )
            for relative, path_text in images:
                cached = select_cached_record(cache_records.get(path_text, []), selected_signature)
                vector: Optional[np.ndarray]
                error = ""
                source = ""
                if cached is not None:
                    vector = cached.vector
                    source = "read_cache"
                elif args.cache_only:
                    vector = None
                    error = "embedding_not_present_in_supplied_cache"
                else:
                    image_path = Path(path_text)
                    vector, face_count, confidence, error = extract_embedding(image_path, deepface)
                    if vector is not None:
                        cache_key, file_size, mtime_ns = file_cache_key(image_path, selected_signature)
                        record = EmbeddingRecord(
                            image_path=normalize_path_text(str(image_path.resolve())),
                            vector=vector,
                            face_count=face_count,
                            face_confidence=confidence,
                            config_signature=selected_signature,
                            cache_key=cache_key,
                            file_size=file_size,
                            mtime_ns=mtime_ns,
                            created_utc=datetime.now(timezone.utc).isoformat(),
                        )
                        insert_record(writable_cache, record)
                        writable_cache.commit()
                        cache_records[record.image_path].append(record)
                        source = "computed"
                method_embeddings[(canonical, identity)].append(
                    ImageEmbedding(
                        relative_path=relative,
                        absolute_path=path_text,
                        vector=vector,
                        error=error,
                        cache_source=source,
                    )
                )
                if error:
                    failures.append(
                        {
                            "dataset": args.dataset,
                            "method": spec.label,
                            "demographic": canonical,
                            "identity": identity,
                            "image_path": path_text,
                            "stage": "embedding",
                            "error": error,
                        }
                    )
                processed += 1
                if processed % args.progress_every == 0:
                    print(f"[INFO] processed {processed:,} image embeddings", flush=True)
        embeddings[spec.label] = method_embeddings

    pair_fields = (
        "dataset",
        "method",
        "scenario",
        "pair_type",
        "demographic_code",
        "demographic",
        "identity_a",
        "identity_b",
        "image_a",
        "image_b",
        "cosine_distance",
        "threshold",
        "linked_at_fixed_threshold",
    )
    pair_temp = output_dir / ".obfuscated_linkability_pairs.csv.tmp"
    subgroup_rows: List[Dict[str, Any]] = []
    overall_rows: List[Dict[str, Any]] = []

    with pair_temp.open("w", newline="", encoding="utf-8") as pair_handle:
        pair_writer = csv.DictWriter(pair_handle, fieldnames=pair_fields)
        pair_writer.writeheader()

        for spec in args.method:
            method_embeddings = embeddings[spec.label]
            pooled_genuine: List[float] = []
            pooled_impostor: List[float] = []
            method_group_rows: List[Dict[str, Any]] = []

            for code, canonical, label in DEMOGRAPHICS:
                identities = {
                    identity: sorted(images, key=lambda item: item.relative_path.casefold())
                    for (demo, identity), images in method_embeddings.items()
                    if demo == canonical
                }
                valid = {
                    identity: images
                    for identity, images in identities.items()
                    if len(images) == 2 and all(item.vector is not None for item in images)
                }
                excluded_in_group = int(excluded_demographics.get(canonical, 0))
                eligible_expected = max(
                    0,
                    args.expected_identities_per_demographic - excluded_in_group,
                )
                genuine: List[float] = []
                impostor: List[float] = []

                for identity, images in sorted(valid.items()):
                    distance = cosine_distance(images[0].vector, images[1].vector)
                    genuine.append(distance)
                    pair_writer.writerow(
                        {
                            "dataset": args.dataset,
                            "method": spec.label,
                            "scenario": "obfuscated_to_obfuscated",
                            "pair_type": "genuine",
                            "demographic_code": code,
                            "demographic": label,
                            "identity_a": identity,
                            "identity_b": identity,
                            "image_a": images[0].absolute_path,
                            "image_b": images[1].absolute_path,
                            "cosine_distance": distance,
                            "threshold": args.threshold,
                            "linked_at_fixed_threshold": int(distance <= args.threshold),
                        }
                    )

                identity_names = sorted(valid, key=str.casefold)
                negative_pairs: Iterable[Tuple[str, str]]
                if args.negative_mode == "all":
                    negative_pairs = (
                        (identity_names[first], identity_names[second])
                        for first in range(len(identity_names))
                        for second in range(first + 1, len(identity_names))
                    )
                elif len(identity_names) >= 2:
                    negative_pairs = (
                        (identity_names[index], identity_names[(index + 1) % len(identity_names)])
                        for index in range(len(identity_names))
                    )
                else:
                    negative_pairs = ()

                for identity_a, identity_b in negative_pairs:
                    images_a = valid[identity_a]
                    images_b = valid[identity_b]
                    combinations = (
                        ((images_a[0], images_b[0]), (images_a[1], images_b[1]))
                        if args.negative_mode == "cyclic"
                        else tuple((a, b) for a in images_a for b in images_b)
                    )
                    for image_a, image_b in combinations:
                        distance = cosine_distance(image_a.vector, image_b.vector)
                        impostor.append(distance)
                        if args.pair_log == "all":
                            pair_writer.writerow(
                                {
                                    "dataset": args.dataset,
                                    "method": spec.label,
                                    "scenario": "obfuscated_to_obfuscated",
                                    "pair_type": "impostor",
                                    "demographic_code": code,
                                    "demographic": label,
                                    "identity_a": identity_a,
                                    "identity_b": identity_b,
                                    "image_a": image_a.absolute_path,
                                    "image_b": image_b.absolute_path,
                                    "cosine_distance": distance,
                                    "threshold": args.threshold,
                                    "linked_at_fixed_threshold": int(distance <= args.threshold),
                                }
                            )

                linked = sum(distance <= args.threshold for distance in genuine)
                false_matches = sum(distance <= args.threshold for distance in impostor)
                auc, eer, eer_threshold = calculate_auc_and_eer(genuine, impostor)
                row = {
                    "dataset": args.dataset,
                    "method": spec.label,
                    "demographic_code": code,
                    "demographic": label,
                    "expected_identities": eligible_expected,
                    "excluded_identities": excluded_in_group,
                    "observed_identities": len(identities),
                    "valid_genuine_pairs": len(genuine),
                    "coverage_percent": safe_percent(
                        len(genuine), eligible_expected
                    ),
                    "linked_genuine_pairs": linked,
                    "link_rate_percent": safe_percent(linked, len(genuine)),
                    "unlinkability_percent": safe_percent(len(genuine) - linked, len(genuine)),
                    "mean_genuine_distance": safe_mean(genuine),
                    "median_genuine_distance": safe_median(genuine),
                    "impostor_pairs": len(impostor),
                    "false_matches": false_matches,
                    "false_match_rate_percent": safe_percent(false_matches, len(impostor)),
                    "roc_auc": auc,
                    "eer_percent": None if eer is None else 100.0 * eer,
                    "eer_threshold": eer_threshold,
                }
                subgroup_rows.append(row)
                method_group_rows.append(row)
                pooled_genuine.extend(genuine)
                pooled_impostor.extend(impostor)

            pooled_linked = sum(distance <= args.threshold for distance in pooled_genuine)
            pooled_false_matches = sum(distance <= args.threshold for distance in pooled_impostor)
            pooled_auc, pooled_eer, pooled_eer_threshold = calculate_auc_and_eer(
                pooled_genuine, pooled_impostor
            )
            group_link_rates = [
                float(row["link_rate_percent"])
                for row in method_group_rows
                if row["link_rate_percent"] is not None
            ]
            overall_rows.append(
                {
                    "dataset": args.dataset,
                    "method": spec.label,
                    "expected_identities": sum(
                        int(row["expected_identities"]) for row in method_group_rows
                    ),
                    "excluded_identities": sum(
                        int(row["excluded_identities"]) for row in method_group_rows
                    ),
                    "observed_identities": sum(int(row["observed_identities"]) for row in method_group_rows),
                    "valid_genuine_pairs": len(pooled_genuine),
                    "coverage_percent": safe_percent(
                        len(pooled_genuine),
                        sum(int(row["expected_identities"]) for row in method_group_rows),
                    ),
                    "linked_genuine_pairs": pooled_linked,
                    "micro_link_rate_percent": safe_percent(pooled_linked, len(pooled_genuine)),
                    "macro_link_rate_percent": safe_mean(group_link_rates),
                    "micro_unlinkability_percent": safe_percent(
                        len(pooled_genuine) - pooled_linked, len(pooled_genuine)
                    ),
                    "mean_genuine_distance": safe_mean(pooled_genuine),
                    "median_genuine_distance": safe_median(pooled_genuine),
                    "impostor_pairs": len(pooled_impostor),
                    "false_matches": pooled_false_matches,
                    "false_match_rate_percent": safe_percent(
                        pooled_false_matches, len(pooled_impostor)
                    ),
                    "roc_auc": pooled_auc,
                    "eer_percent": None if pooled_eer is None else 100.0 * pooled_eer,
                    "eer_threshold": pooled_eer_threshold,
                }
            )

    os.replace(pair_temp, output_dir / "obfuscated_linkability_pairs.csv")

    subgroup_fields = (
        "dataset",
        "method",
        "demographic_code",
        "demographic",
        "expected_identities",
        "excluded_identities",
        "observed_identities",
        "valid_genuine_pairs",
        "coverage_percent",
        "linked_genuine_pairs",
        "link_rate_percent",
        "unlinkability_percent",
        "mean_genuine_distance",
        "median_genuine_distance",
        "impostor_pairs",
        "false_matches",
        "false_match_rate_percent",
        "roc_auc",
        "eer_percent",
        "eer_threshold",
    )
    overall_fields = (
        "dataset",
        "method",
        "expected_identities",
        "excluded_identities",
        "observed_identities",
        "valid_genuine_pairs",
        "coverage_percent",
        "linked_genuine_pairs",
        "micro_link_rate_percent",
        "macro_link_rate_percent",
        "micro_unlinkability_percent",
        "mean_genuine_distance",
        "median_genuine_distance",
        "impostor_pairs",
        "false_matches",
        "false_match_rate_percent",
        "roc_auc",
        "eer_percent",
        "eer_threshold",
    )
    failure_fields = ("dataset", "method", "demographic", "identity", "image_path", "stage", "error")
    atomic_write_csv(output_dir / "obfuscated_linkability_by_demographic.csv", subgroup_fields, subgroup_rows)
    atomic_write_csv(output_dir / "obfuscated_linkability_summary.csv", overall_fields, overall_rows)
    atomic_write_csv(output_dir / "obfuscated_linkability_failures.csv", failure_fields, failures)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": Path(__file__).name,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "dataset": args.dataset,
        "methods": [{"label": spec.label, "root": spec.root_text} for spec in args.method],
        "identity_exclusions": {
            "path": None if args.exclude_identities is None else str(args.exclude_identities.resolve()),
            "count": len(excluded_identities),
        },
        "expected_identities_per_demographic": args.expected_identities_per_demographic,
        "scenario": "obfuscated_to_obfuscated",
        "genuine_pair_definition": "two independently obfuscated photographs of the same identity",
        "impostor_pair_definition": "cross-identity obfuscated photographs within the same demographic group",
        "negative_mode": args.negative_mode,
        "pair_log": args.pair_log,
        "model": MODEL_NAME,
        "detector_backend": "mtcnn",
        "align": True,
        "enforce_detection": True,
        "normalization": "base",
        "strict_single_face": False,
        "fixed_cosine_distance_threshold": args.threshold,
        "cache_only": bool(args.cache_only),
        "selected_config_signature": json.loads(selected_signature),
        "read_caches": [str(path) for path in args.read_cache],
        "imported_compatible_cache_rows": imported_cache_counts,
        "writable_cache": str(writable_cache_path),
        "limitations": [
            "The fixed threshold is inherited from the paper's ArcFace protocol rather than recalibrated on these pairs.",
            "Pairs sharing identities and images are statistically dependent; AUC and EER are descriptive.",
            "Cache-only coverage counts identities with two successful cached embeddings; identities with no successful embedding are reflected only through the expected denominator.",
        ],
    }
    atomic_write_text(
        output_dir / "obfuscated_linkability_metadata.json",
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
    )

    lines = [
        "ARCFACE OBFUSCATED-TO-OBFUSCATED LINKABILITY",
        "=" * 52,
        f"Dataset: {args.dataset}",
        f"Fixed cosine-distance threshold: {args.threshold}",
        f"Negative pairs: {args.negative_mode} within-demographic cross-identity",
        "",
    ]
    for row in overall_rows:
        lines.append(
            f"{row['method']}: valid={row['valid_genuine_pairs']}/{row['expected_identities']} "
            f"({row['coverage_percent']:.2f}% coverage), "
            f"link={row['micro_link_rate_percent']:.2f}%, "
            f"unlinkability={row['micro_unlinkability_percent']:.2f}%, "
            f"FMR={row['false_match_rate_percent']:.2f}%, "
            f"AUC={row['roc_auc']:.4f}, EER={row['eer_percent']:.2f}%"
        )
    lines.extend(
        [
            "",
            "Interpretation: link rate is the fraction of valid same-identity",
            "edited-to-edited pairs accepted by the fixed ArcFace threshold.",
            "Lower link rate (higher unlinkability) indicates stronger protection",
            "against this non-adaptive obfuscated-to-obfuscated ArcFace attacker.",
        ]
    )
    atomic_write_text(output_dir / "obfuscated_linkability_summary.txt", "\n".join(lines) + "\n")
    writable_cache.close()

    print("[DONE] Obfuscated-to-obfuscated linkability evaluation complete.")
    print(f"[DONE] Results: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
