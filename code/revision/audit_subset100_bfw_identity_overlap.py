#!/usr/bin/env python3
"""Audit possible identity overlap between Subset100 and BFW.

The audit is intentionally cache-only: it reads the ArcFace embeddings already
stored by the cross-photo evaluation, extracts embeddings for the unedited
source images, builds one normalized centroid per identity, and screens every
Subset100--BFW centroid pair.

The candidate CSV is designed for manual review.  A reviewer may fill the
``manual_decision`` column with ``confirmed``, ``not_overlap``, or ``uncertain``
and optionally add a note.  On a later run, pass that reviewed file through
``--decisions-csv`` (or leave it at the default output path); the script will
preserve the decisions and generate a BFW exclusion list containing identities
marked ``confirmed`` or ``uncertain``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import numpy as np


SCRIPT_VERSION = "1.0"
VALID_DECISIONS = {"", "confirmed", "not_overlap", "uncertain"}
EXCLUSION_DECISIONS = {"confirmed", "uncertain"}


@dataclass(frozen=True)
class IdentityRecord:
    demographic: str
    identity: str
    image_paths: Tuple[str, ...]
    embeddings: np.ndarray
    centroid: np.ndarray

    @property
    def key(self) -> Tuple[str, str]:
        return self.demographic, self.identity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset-cache", type=Path, required=True)
    parser.add_argument("--bfw-cache", type=Path, required=True)
    parser.add_argument(
        "--subset-original-marker",
        default="Subset100_data/Subset100/",
        help="Path substring immediately before demographic/identity/file.",
    )
    parser.add_argument(
        "--bfw-original-marker",
        default="BFWsubset_balanced_82x2_after_human/BFW/",
        help="Path substring immediately before demographic/identity/file.",
    )
    parser.add_argument("--review-threshold", type=float, default=0.60)
    parser.add_argument("--high-confidence-threshold", type=float, default=0.70)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--decisions-csv",
        type=Path,
        help=(
            "Reviewed candidate CSV. If omitted, an existing candidate CSV in "
            "the output directory is used so manual decisions survive reruns."
        ),
    )
    parser.add_argument(
        "--require-complete-review",
        action="store_true",
        help=(
            "Fail if any candidate lacks a manual decision. Use this before "
            "producing final identity-disjoint evaluation results."
        ),
    )
    return parser.parse_args()


def normalize_marker(marker: str) -> str:
    marker = marker.replace("\\", "/")
    return marker if marker.endswith("/") else marker + "/"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("Encountered a zero or non-finite embedding norm")
    return vector / norm


def parse_config_signature(signature: str) -> object:
    try:
        return json.loads(signature)
    except json.JSONDecodeError:
        return signature


def load_original_identities(
    cache_path: Path, marker: str, dataset_name: str
) -> Tuple[List[IdentityRecord], Mapping[str, object]]:
    if not cache_path.is_file():
        raise FileNotFoundError(f"{dataset_name} cache not found: {cache_path}")

    marker = normalize_marker(marker)
    grouped_vectors: MutableMapping[Tuple[str, str], List[np.ndarray]] = defaultdict(list)
    grouped_paths: MutableMapping[Tuple[str, str], List[str]] = defaultdict(list)
    config_signatures: Counter[str] = Counter()
    total_rows = 0
    original_rows = 0

    connection = sqlite3.connect(f"file:{cache_path.resolve()}?mode=ro", uri=True)
    try:
        table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='embeddings'"
        ).fetchone()
        if table is None:
            raise ValueError(f"No embeddings table in {cache_path}")

        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(embeddings)")
        }
        required = {
            "image_path",
            "config_signature",
            "embedding_dim",
            "embedding_blob",
        }
        missing = sorted(required - columns)
        if missing:
            raise ValueError(f"Cache is missing required columns: {missing}")

        query = (
            "SELECT image_path, config_signature, embedding_dim, embedding_blob "
            "FROM embeddings ORDER BY image_path"
        )
        for image_path, signature, embedding_dim, embedding_blob in connection.execute(query):
            total_rows += 1
            normalized_path = str(image_path).replace("\\", "/")
            if marker not in normalized_path:
                continue
            original_rows += 1
            relative = normalized_path.split(marker, 1)[1]
            parts = [part for part in relative.split("/") if part]
            if len(parts) < 3:
                raise ValueError(
                    f"Cannot parse demographic/identity/file after marker in {image_path}"
                )
            demographic, identity = parts[0], parts[1]
            vector = np.frombuffer(embedding_blob, dtype=np.float32).copy()
            if vector.size != int(embedding_dim):
                raise ValueError(
                    f"Embedding dimension mismatch for {image_path}: "
                    f"blob={vector.size}, recorded={embedding_dim}"
                )
            vector = l2_normalize(vector)
            key = (demographic, identity)
            grouped_vectors[key].append(vector)
            grouped_paths[key].append(normalized_path)
            config_signatures[str(signature)] += 1
    finally:
        connection.close()

    if not grouped_vectors:
        raise ValueError(
            f"No {dataset_name} source embeddings matched marker {marker!r}"
        )
    if len(config_signatures) != 1:
        details = ", ".join(
            f"{count} row(s): {signature}"
            for signature, count in sorted(config_signatures.items())
        )
        raise ValueError(
            f"{dataset_name} source rows must use exactly one ArcFace "
            f"configuration signature; found {len(config_signatures)} ({details})"
        )
    selected_signature = next(iter(config_signatures))

    identity_to_demographics: MutableMapping[str, set[str]] = defaultdict(set)
    for demographic, identity in grouped_vectors:
        identity_to_demographics[identity].add(demographic)
    collisions = {
        identity: sorted(groups)
        for identity, groups in identity_to_demographics.items()
        if len(groups) > 1
    }
    if collisions:
        raise ValueError(
            f"{dataset_name} identity identifiers occur in multiple demographics: "
            f"{collisions}"
        )

    records: List[IdentityRecord] = []
    for key in sorted(grouped_vectors, key=lambda item: (item[0].lower(), item[1])):
        vectors = np.stack(grouped_vectors[key]).astype(np.float32, copy=False)
        centroid = l2_normalize(vectors.mean(axis=0)).astype(np.float32, copy=False)
        paths = tuple(grouped_paths[key])
        records.append(
            IdentityRecord(
                demographic=key[0],
                identity=key[1],
                image_paths=paths,
                embeddings=vectors,
                centroid=centroid,
            )
        )

    signature_summary = [
        {"row_count": count, "signature": parse_config_signature(signature)}
        for signature, count in sorted(config_signatures.items())
    ]
    images_per_identity = Counter(len(record.image_paths) for record in records)
    metadata: Dict[str, object] = {
        "path": str(cache_path.resolve()),
        "size_bytes": cache_path.stat().st_size,
        "sha256": sha256_file(cache_path),
        "total_cache_rows": total_rows,
        "matched_original_rows": original_rows,
        "identity_count": len(records),
        "embedding_dimension": int(records[0].centroid.size),
        "images_per_identity": {
            str(count): identities for count, identities in sorted(images_per_identity.items())
        },
        "config_signatures": signature_summary,
        "selected_config_signature_raw": selected_signature,
    }
    return records, metadata


def centroid_matrix(records: Sequence[IdentityRecord]) -> np.ndarray:
    matrix = np.stack([record.centroid for record in records])
    return matrix.astype(np.float32, copy=False)


def quantiles(values: np.ndarray) -> Mapping[str, float | None]:
    if values.size == 0:
        return {key: None for key in ("min", "p01", "p05", "median", "p95", "p99", "max")}
    levels = [0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0]
    names = ["min", "p01", "p05", "median", "p95", "p99", "max"]
    result = np.quantile(values, levels)
    return {name: float(value) for name, value in zip(names, result)}


def within_dataset_summary(
    records: Sequence[IdentityRecord], matrix: np.ndarray, thresholds: Iterable[float]
) -> Mapping[str, object]:
    upper_i, upper_j = np.triu_indices(len(records), k=1)
    impostor = matrix[upper_i, upper_j]
    same_demographic_mask = np.fromiter(
        (
            records[i].demographic.lower() == records[j].demographic.lower()
            for i, j in zip(upper_i, upper_j)
        ),
        dtype=bool,
        count=upper_i.size,
    )
    same_demographic = impostor[same_demographic_mask]
    genuine = np.asarray(
        [
            float(record.embeddings[0] @ record.embeddings[1])
            for record in records
            if record.embeddings.shape[0] == 2
        ],
        dtype=np.float64,
    )

    threshold_rows = []
    for threshold in sorted(set(float(value) for value in thresholds)):
        all_count = int(np.count_nonzero(impostor >= threshold))
        same_count = int(np.count_nonzero(same_demographic >= threshold))
        threshold_rows.append(
            {
                "threshold": threshold,
                "all_impostor_pairs_at_or_above": all_count,
                "all_impostor_empirical_far": (
                    all_count / int(impostor.size) if impostor.size else None
                ),
                "same_demographic_pairs_at_or_above": same_count,
                "same_demographic_empirical_far": (
                    same_count / int(same_demographic.size)
                    if same_demographic.size
                    else None
                ),
            }
        )

    return {
        "impostor_pair_count": int(impostor.size),
        "impostor_similarity": quantiles(impostor),
        "same_demographic_impostor_pair_count": int(same_demographic.size),
        "same_demographic_impostor_similarity": quantiles(same_demographic),
        "two_image_identity_count": int(genuine.size),
        "within_identity_image_similarity": quantiles(genuine),
        "threshold_counts": threshold_rows,
    }


def load_manual_decisions(path: Path | None) -> Mapping[Tuple[str, str], Tuple[str, str]]:
    if path is None or not path.is_file():
        return {}
    decisions: Dict[Tuple[str, str], Tuple[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"subset_identity", "bfw_identity", "manual_decision"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Decision CSV is missing columns: {sorted(missing)}")
        for row in reader:
            decision = (row.get("manual_decision") or "").strip().lower()
            if decision not in VALID_DECISIONS:
                raise ValueError(
                    f"Invalid manual_decision {decision!r}; expected one of "
                    f"{sorted(VALID_DECISIONS)}"
                )
            key = (row["subset_identity"].strip(), row["bfw_identity"].strip())
            note = (row.get("manual_note") or "").strip()
            decisions[key] = (decision, note)
    return decisions


def candidate_rows(
    subset_records: Sequence[IdentityRecord],
    bfw_records: Sequence[IdentityRecord],
    cross: np.ndarray,
    review_threshold: float,
    decisions: Mapping[Tuple[str, str], Tuple[str, str]],
) -> List[Mapping[str, object]]:
    subset_best = np.argmax(cross, axis=1)
    bfw_best = np.argmax(cross, axis=0)
    indices = np.argwhere(cross >= review_threshold)
    ordered = sorted(
        ((int(i), int(j)) for i, j in indices),
        key=lambda item: (-float(cross[item]), subset_records[item[0]].identity, bfw_records[item[1]].identity),
    )
    rows: List[Mapping[str, object]] = []
    for rank, (i, j) in enumerate(ordered, start=1):
        subset = subset_records[i]
        bfw = bfw_records[j]
        image_scores = subset.embeddings @ bfw.embeddings.T
        decision, note = decisions.get((subset.identity, bfw.identity), ("", ""))
        rows.append(
            {
                "rank": rank,
                "subset_demographic": subset.demographic,
                "subset_identity": subset.identity,
                "bfw_demographic": bfw.demographic,
                "bfw_identity": bfw.identity,
                "demographic_folders_match": int(
                    subset.demographic.lower() == bfw.demographic.lower()
                ),
                "centroid_cosine_similarity": float(cross[i, j]),
                "centroid_cosine_distance": float(1.0 - cross[i, j]),
                "image_pair_min_similarity": float(image_scores.min()),
                "image_pair_mean_similarity": float(image_scores.mean()),
                "image_pair_max_similarity": float(image_scores.max()),
                "image_pair_count": int(image_scores.size),
                "reciprocal_nearest_centroids": int(
                    int(subset_best[i]) == j and int(bfw_best[j]) == i
                ),
                "subset_image_paths": "|".join(subset.image_paths),
                "bfw_image_paths": "|".join(bfw.image_paths),
                "manual_decision": decision,
                "manual_note": note,
            }
        )
    return rows


def write_csv(path: Path, rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    if not -1.0 <= args.review_threshold <= 1.0:
        raise ValueError("--review-threshold must be between -1 and 1")
    if not -1.0 <= args.high_confidence_threshold <= 1.0:
        raise ValueError("--high-confidence-threshold must be between -1 and 1")
    if args.high_confidence_threshold < args.review_threshold:
        raise ValueError("--high-confidence-threshold must be >= --review-threshold")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidates_path = args.output_dir / "identity_overlap_candidates.csv"
    decisions_path = args.decisions_csv
    if decisions_path is None and candidates_path.is_file():
        decisions_path = candidates_path
    decisions = load_manual_decisions(decisions_path)

    subset_records, subset_metadata = load_original_identities(
        args.subset_cache, args.subset_original_marker, "Subset100"
    )
    bfw_records, bfw_metadata = load_original_identities(
        args.bfw_cache, args.bfw_original_marker, "BFW"
    )
    if subset_records[0].centroid.size != bfw_records[0].centroid.size:
        raise ValueError("The two caches use different embedding dimensions")
    if (
        subset_metadata["selected_config_signature_raw"]
        != bfw_metadata["selected_config_signature_raw"]
    ):
        raise ValueError(
            "Subset100 and BFW source embeddings use different ArcFace "
            "configuration signatures; refusing to compare them"
        )

    subset_matrix = centroid_matrix(subset_records)
    bfw_matrix = centroid_matrix(bfw_records)
    cross = subset_matrix @ bfw_matrix.T
    thresholds = [args.review_threshold, args.high_confidence_threshold]
    subset_within = within_dataset_summary(subset_records, subset_matrix @ subset_matrix.T, thresholds)
    bfw_within = within_dataset_summary(bfw_records, bfw_matrix @ bfw_matrix.T, thresholds)
    rows = candidate_rows(
        subset_records,
        bfw_records,
        cross,
        args.review_threshold,
        decisions,
    )
    if args.require_complete_review:
        unreviewed = [row for row in rows if not str(row["manual_decision"])]
        if unreviewed:
            raise ValueError(
                f"manual overlap review is incomplete: {len(unreviewed)} of "
                f"{len(rows)} candidate(s) have no decision"
            )

    fieldnames = [
        "rank",
        "subset_demographic",
        "subset_identity",
        "bfw_demographic",
        "bfw_identity",
        "demographic_folders_match",
        "centroid_cosine_similarity",
        "centroid_cosine_distance",
        "image_pair_min_similarity",
        "image_pair_mean_similarity",
        "image_pair_max_similarity",
        "image_pair_count",
        "reciprocal_nearest_centroids",
        "subset_image_paths",
        "bfw_image_paths",
        "manual_decision",
        "manual_note",
    ]
    write_csv(candidates_path, rows, fieldnames)

    exclusion_rows = [
        row for row in rows if str(row["manual_decision"]) in EXCLUSION_DECISIONS
    ]
    excluded_bfw = sorted({str(row["bfw_identity"]) for row in exclusion_rows})
    exclusion_path = args.output_dir / "bfw_identity_exclusions.txt"
    exclusion_path.write_text(
        "".join(f"{identity}\n" for identity in excluded_bfw), encoding="utf-8"
    )
    write_csv(
        args.output_dir / "identity_overlap_exclusion_evidence.csv",
        exclusion_rows,
        fieldnames,
    )

    cross_max_index = np.unravel_index(int(np.argmax(cross)), cross.shape)
    decision_counts = Counter(str(row["manual_decision"]) for row in rows)
    audit = {
        "audit_name": "Subset100--BFW ArcFace identity-overlap screen",
        "script_version": SCRIPT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "interpretation": (
            "This is an embedding-based candidate screen. Identity-disjointness "
            "is established only after candidates are manually or metadata-verified "
            "and confirmed/uncertain BFW identities are excluded."
        ),
        "settings": {
            "subset_original_marker": normalize_marker(args.subset_original_marker),
            "bfw_original_marker": normalize_marker(args.bfw_original_marker),
            "review_threshold": args.review_threshold,
            "high_confidence_threshold": args.high_confidence_threshold,
            "centroid": "mean of individually L2-normalized embeddings, then L2-normalized",
            "similarity": "cosine similarity (dot product of normalized vectors)",
            "exclusion_decisions": sorted(EXCLUSION_DECISIONS),
        },
        "subset100_cache": subset_metadata,
        "bfw_cache": bfw_metadata,
        "subset100_within_dataset": subset_within,
        "bfw_within_dataset": bfw_within,
        "cross_dataset": {
            "pair_count": int(cross.size),
            "similarity": quantiles(cross.ravel()),
            "maximum": {
                "similarity": float(cross[cross_max_index]),
                "subset_identity": subset_records[cross_max_index[0]].identity,
                "bfw_identity": bfw_records[cross_max_index[1]].identity,
            },
            "candidate_count_at_review_threshold": len(rows),
            "candidate_count_at_high_confidence_threshold": int(
                np.count_nonzero(cross >= args.high_confidence_threshold)
            ),
            "reciprocal_candidate_count": sum(
                int(row["reciprocal_nearest_centroids"]) for row in rows
            ),
        },
        "manual_review": {
            "decisions_source": str(decisions_path.resolve()) if decisions_path else None,
            "decision_counts": {
                (key if key else "unreviewed"): value
                for key, value in sorted(decision_counts.items())
            },
            "excluded_bfw_identity_count": len(excluded_bfw),
            "excluded_bfw_identities": excluded_bfw,
        },
        "outputs": {
            "candidate_csv": str(candidates_path.resolve()),
            "bfw_exclusion_list": str(exclusion_path.resolve()),
            "exclusion_evidence_csv": str(
                (args.output_dir / "identity_overlap_exclusion_evidence.csv").resolve()
            ),
        },
    }
    audit_path = args.output_dir / "identity_overlap_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print("SUBSET100--BFW IDENTITY OVERLAP AUDIT")
    print(f"Subset100 identities: {len(subset_records):,}")
    print(f"BFW identities with cached source embeddings: {len(bfw_records):,}")
    print(f"Cross-dataset pairs: {cross.size:,}")
    print(
        f"Candidates >= {args.review_threshold:.3f}: {len(rows):,}; "
        f">= {args.high_confidence_threshold:.3f}: "
        f"{int(np.count_nonzero(cross >= args.high_confidence_threshold)):,}"
    )
    print(
        "Within-dataset impostor centroid maxima: "
        f"Subset100={subset_within['impostor_similarity']['max']:.6f}, "
        f"BFW={bfw_within['impostor_similarity']['max']:.6f}"
    )
    print(
        f"Cross-dataset maximum: {float(cross[cross_max_index]):.6f} "
        f"({subset_records[cross_max_index[0]].identity} vs "
        f"{bfw_records[cross_max_index[1]].identity})"
    )
    print(f"Manual exclusions generated: {len(excluded_bfw):,}")
    print(f"Candidates: {candidates_path}")
    print(f"Audit metadata: {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
