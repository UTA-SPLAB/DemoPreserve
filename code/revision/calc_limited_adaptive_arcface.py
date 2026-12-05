#!/usr/bin/env python3
"""Cache-only limited adaptive ArcFace verifier evaluation.

This program evaluates two verification scenarios for already generated edits:

* edited-clean: an edited photograph is compared with the clean alternate
  photograph of the same identity;
* edited-edited: the two edited photographs of the same identity are compared.

The attacker keeps the ArcFace backbone frozen and learns a regularized linear
verification head over squared differences of L2-normalized embeddings.  All
attacker training, hyperparameter selection, and final evaluation identities
are disjoint.  Splits are assigned before unavailable embeddings are removed.

Only an ArcFace SQLite embedding cache and its audited pair manifest are read;
no image, model, or network access is required.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sqlite3
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


SCHEMA_VERSION = 1
SCENARIOS = ("edited_clean", "edited_edited")


@dataclass(frozen=True)
class IdentityRecord:
    demographic: str
    identity: str
    relative_paths: Tuple[str, str]


@dataclass
class PairSet:
    features: np.ndarray
    frozen_scores: np.ndarray
    labels: np.ndarray
    demographics: np.ndarray
    expected_positive_by_demographic: Dict[str, int]
    expected_negative_by_demographic: Dict[str, int]


@dataclass
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, matrix: np.ndarray) -> "Standardizer":
        mean = np.mean(matrix, axis=0, dtype=np.float64)
        scale = np.std(matrix, axis=0, dtype=np.float64)
        scale[scale < 1e-8] = 1.0
        return cls(mean=mean.astype(np.float32), scale=scale.astype(np.float32))

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        return ((matrix - self.mean) / self.scale).astype(np.float32, copy=False)


@dataclass
class LogisticModel:
    weights: np.ndarray
    bias: float
    l2: float
    epochs: int
    final_loss: float

    def score(self, standardized_features: np.ndarray) -> np.ndarray:
        return standardized_features @ self.weights + self.bias


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate identity-disjoint limited adaptive ArcFace "
            "verification heads from an existing embedding cache."
        )
    )
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument(
        "--linkability-metadata",
        type=Path,
        help=(
            "Metadata JSON from calc_arcface_obfuscated_linkability.py. When "
            "provided, the adaptive attack uses exactly the ArcFace cache "
            "configuration selected by that evaluation."
        ),
    )
    parser.add_argument("--pair-manifest", required=True, type=Path)
    parser.add_argument(
        "--root-marker",
        required=True,
        help="Directory name immediately above the clean and edited roots.",
    )
    parser.add_argument("--original-root-name", required=True)
    parser.add_argument(
        "--method",
        action="append",
        required=True,
        metavar="NAME=ROOT_NAME",
        help="Repeat once per edited root.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--exclude-identities",
        type=Path,
        help=(
            "Optional text file containing one identity per line. Lines beginning "
            "with # are ignored. Exclusions are applied before identity splitting."
        ),
    )
    parser.add_argument("--seed", default="popets166-adaptive-v1")
    parser.add_argument("--train-per-group", type=int, default=50)
    parser.add_argument("--validation-per-group", type=int, default=16)
    parser.add_argument("--test-per-group", type=int, default=16)
    parser.add_argument(
        "--auto-split",
        action="store_true",
        help=(
            "After exclusions, use the smallest demographic group size and "
            "allocate approximately 60/20/20 percent to train/validation/test. "
            "This overrides the three per-group counts."
        ),
    )
    parser.add_argument("--target-fmr", type=float, default=0.01)
    parser.add_argument("--train-negatives-per-positive", type=int, default=10)
    parser.add_argument(
        "--l2-grid",
        default="1e-4,1e-3,1e-2,1e-1,1,10",
        help="Comma-separated L2 coefficients selected on validation AUC.",
    )
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--early-stop-patience", type=int, default=20)
    parser.add_argument("--early-stop-tolerance", type=float, default=1e-7)
    return parser.parse_args()


def parse_methods(raw: Sequence[str]) -> Dict[str, str]:
    methods: Dict[str, str] = {}
    roots: set[str] = set()
    for item in raw:
        if "=" not in item:
            raise ValueError(f"invalid --method {item!r}; expected NAME=ROOT_NAME")
        name, root = (part.strip() for part in item.split("=", 1))
        if not name or not root:
            raise ValueError(f"invalid --method {item!r}; empty name or root")
        if name in methods:
            raise ValueError(f"duplicate method name: {name}")
        if root in roots:
            raise ValueError(f"duplicate method root: {root}")
        methods[name] = root
        roots.add(root)
    return methods


def parse_l2_grid(text: str) -> List[float]:
    values = [float(value.strip()) for value in text.split(",") if value.strip()]
    if not values or any(value < 0 or not math.isfinite(value) for value in values):
        raise ValueError("--l2-grid must contain finite nonnegative values")
    return sorted(set(values))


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


def normalize_relative_path(text: str) -> str:
    value = str(text).replace("\\", "/").strip().lstrip("/")
    while "//" in value:
        value = value.replace("//", "/")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_identity_manifest(path: Path) -> List[IdentityRecord]:
    required = {
        "demographic",
        "identity",
        "source_original_relative_path",
        "reference_original_relative_path",
    }
    identities: Dict[Tuple[str, str], set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"pair manifest is missing columns: {sorted(missing)}")
        for row in reader:
            demographic = row["demographic"].strip()
            identity = row["identity"].strip()
            if not demographic or not identity:
                raise ValueError("pair manifest contains an empty demographic or identity")
            key = (demographic, identity)
            identities[key].add(normalize_relative_path(row["source_original_relative_path"]))
            identities[key].add(normalize_relative_path(row["reference_original_relative_path"]))

    records: List[IdentityRecord] = []
    for (demographic, identity), paths in sorted(identities.items()):
        clean_paths = sorted(path for path in paths if path)
        if len(clean_paths) != 2:
            raise ValueError(
                f"expected exactly two photographs for {demographic}/{identity}; "
                f"found {len(clean_paths)}: {clean_paths}"
            )
        records.append(
            IdentityRecord(
                demographic=demographic,
                identity=identity,
                relative_paths=(clean_paths[0], clean_paths[1]),
            )
        )
    if not records:
        raise ValueError("pair manifest yielded no identities")
    return records


def split_identities(
    records: Sequence[IdentityRecord],
    *,
    seed: str,
    train_per_group: int,
    validation_per_group: int,
    test_per_group: int,
) -> Tuple[Dict[Tuple[str, str], str], List[dict]]:
    needed = train_per_group + validation_per_group + test_per_group
    by_demographic: Dict[str, List[IdentityRecord]] = defaultdict(list)
    for record in records:
        by_demographic[record.demographic].append(record)

    assignments: Dict[Tuple[str, str], str] = {}
    rows: List[dict] = []
    for demographic, group in sorted(by_demographic.items()):
        if len(group) < needed:
            raise ValueError(
                f"{demographic} contains {len(group)} identities; {needed} are required"
            )
        ranked = sorted(
            group,
            key=lambda record: hashlib.sha256(
                (seed + "\0" + demographic + "\0" + record.identity).encode("utf-8")
            ).hexdigest(),
        )
        boundaries = (
            ("train", 0, train_per_group),
            ("validation", train_per_group, train_per_group + validation_per_group),
            (
                "test",
                train_per_group + validation_per_group,
                train_per_group + validation_per_group + test_per_group,
            ),
        )
        selected: set[Tuple[str, str]] = set()
        for split, start, end in boundaries:
            for rank_within_split, record in enumerate(ranked[start:end], start=1):
                key = (record.demographic, record.identity)
                if key in selected or key in assignments:
                    raise AssertionError(f"identity assigned more than once: {key}")
                selected.add(key)
                assignments[key] = split
                rows.append(
                    {
                        "demographic": demographic,
                        "identity": record.identity,
                        "split": split,
                        "rank_within_split": rank_within_split,
                        "split_hash": hashlib.sha256(
                            (seed + "\0" + demographic + "\0" + record.identity).encode(
                                "utf-8"
                            )
                        ).hexdigest(),
                    }
                )
        for record in ranked[needed:]:
            rows.append(
                {
                    "demographic": demographic,
                    "identity": record.identity,
                    "split": "unused",
                    "rank_within_split": "",
                    "split_hash": hashlib.sha256(
                        (seed + "\0" + demographic + "\0" + record.identity).encode(
                            "utf-8"
                        )
                    ).hexdigest(),
                }
            )
    return assignments, rows


def extract_root_and_relative_path(
    image_path: str,
    *,
    root_marker: str,
    allowed_roots: set[str],
) -> Optional[Tuple[str, str]]:
    parts = [part for part in image_path.replace("\\", "/").split("/") if part]
    try:
        marker_index = parts.index(root_marker)
    except ValueError:
        return None
    if marker_index + 2 >= len(parts):
        return None
    root_name = parts[marker_index + 1]
    if root_name not in allowed_roots:
        return None
    relative_path = "/".join(parts[marker_index + 2 :])
    return root_name, normalize_relative_path(relative_path)


def load_embeddings(
    cache_path: Path,
    *,
    root_marker: str,
    allowed_roots: set[str],
    expected_signature: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[dict], List[str]]:
    by_root: Dict[str, Dict[str, np.ndarray]] = {root: {} for root in allowed_roots}
    connection = sqlite3.connect(f"file:{cache_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(embeddings)").fetchall()
        }
        required = {"image_path", "embedding_dim", "embedding_blob", "config_signature"}
        if not required.issubset(columns):
            raise ValueError(f"cache embeddings table lacks columns: {sorted(required-columns)}")
        relevant_signatures: set[str] = set()
        for image_path, signature in connection.execute(
            "SELECT image_path, config_signature FROM embeddings"
        ):
            if extract_root_and_relative_path(
                str(image_path), root_marker=root_marker, allowed_roots=allowed_roots
            ) is not None:
                relevant_signatures.add(str(signature))
        if expected_signature is not None:
            if expected_signature not in relevant_signatures:
                raise ValueError(
                    "the ArcFace configuration selected by the linkability "
                    "evaluation is absent from the adaptive-verifier cache"
                )
            selected_signature = expected_signature
        else:
            if len(relevant_signatures) != 1:
                raise ValueError(
                    "adaptive evaluation requires one ArcFace configuration "
                    f"for the selected roots; found {len(relevant_signatures)}. "
                    "Pass --linkability-metadata to select it explicitly."
                )
            selected_signature = next(iter(relevant_signatures))
        duplicate_paths: List[dict] = []
        for image_path, dim, blob in connection.execute(
            "SELECT image_path, embedding_dim, embedding_blob FROM embeddings "
            "WHERE config_signature = ?",
            (selected_signature,),
        ):
            parsed = extract_root_and_relative_path(
                str(image_path), root_marker=root_marker, allowed_roots=allowed_roots
            )
            if parsed is None:
                continue
            root_name, relative_path = parsed
            vector = np.frombuffer(blob, dtype="<f4").copy()
            if vector.size != int(dim) or vector.size == 0 or not np.all(np.isfinite(vector)):
                raise ValueError(f"invalid cached embedding: {image_path}")
            norm = float(np.linalg.norm(vector))
            if norm <= 1e-12:
                raise ValueError(f"zero-norm cached embedding: {image_path}")
            vector = (vector / norm).astype(np.float32, copy=False)
            if relative_path in by_root[root_name]:
                duplicate_paths.append(
                    {"root": root_name, "relative_path": relative_path, "image_path": image_path}
                )
                continue
            by_root[root_name][relative_path] = vector
    finally:
        connection.close()
    if duplicate_paths:
        raise ValueError(f"cache contains duplicate root-relative paths: {duplicate_paths[:5]}")
    inventory = [
        {"root": root, "valid_embeddings": len(vectors)}
        for root, vectors in sorted(by_root.items())
    ]
    return by_root, inventory, [selected_signature]


def signature_from_linkability_metadata(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"linkability metadata not found: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if "selected_config_signature" not in value:
        raise ValueError(
            f"linkability metadata lacks selected_config_signature: {path}"
        )
    signature = value["selected_config_signature"]
    if isinstance(signature, str):
        try:
            signature = json.loads(signature)
        except json.JSONDecodeError:
            return signature
    return json.dumps(signature, sort_keys=True, separators=(",", ":"))


def squared_difference(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    if first.shape != second.shape:
        raise ValueError(f"embedding shape mismatch: {first.shape} vs {second.shape}")
    return np.square(first - second, dtype=np.float32)


def frozen_similarity(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.dot(first, second))


def rng_for(seed: str, *parts: str) -> np.random.Generator:
    digest = hashlib.sha256((seed + "\0" + "\0".join(parts)).encode("utf-8")).digest()
    integer = int.from_bytes(digest[:8], "little", signed=False)
    return np.random.default_rng(integer)


def build_pair_set(
    records: Sequence[IdentityRecord],
    assignments: Mapping[Tuple[str, str], str],
    embeddings: Mapping[str, Mapping[str, np.ndarray]],
    *,
    original_root: str,
    edited_root: str,
    split: str,
    scenario: str,
    seed: str,
    train_negatives_per_positive: int,
) -> PairSet:
    selected = [
        record
        for record in records
        if assignments.get((record.demographic, record.identity)) == split
    ]
    by_demographic: Dict[str, List[IdentityRecord]] = defaultdict(list)
    for record in selected:
        by_demographic[record.demographic].append(record)

    positive_items: List[Tuple[np.ndarray, np.ndarray, str]] = []
    negative_candidates: List[Tuple[np.ndarray, np.ndarray, str]] = []
    expected_positive: Dict[str, int] = defaultdict(int)
    expected_negative: Dict[str, int] = defaultdict(int)
    clean = embeddings[original_root]
    edited = embeddings[edited_root]

    for demographic, group in sorted(by_demographic.items()):
        group = sorted(group, key=lambda record: record.identity)
        for record in group:
            first_path, second_path = record.relative_paths
            if scenario == "edited_clean":
                expected_positive[demographic] += 2
                candidates = (
                    (edited.get(first_path), clean.get(second_path)),
                    (edited.get(second_path), clean.get(first_path)),
                )
            elif scenario == "edited_edited":
                expected_positive[demographic] += 1
                candidates = ((edited.get(first_path), edited.get(second_path)),)
            else:
                raise ValueError(f"unsupported scenario: {scenario}")
            for first, second in candidates:
                if first is not None and second is not None:
                    positive_items.append((first, second, demographic))

        if scenario == "edited_clean":
            expected_negative[demographic] += len(group) * (len(group) - 1) * 4
            for source in group:
                for reference in group:
                    if source.identity == reference.identity:
                        continue
                    for source_path in source.relative_paths:
                        for reference_path in reference.relative_paths:
                            first = edited.get(source_path)
                            second = clean.get(reference_path)
                            if first is not None and second is not None:
                                negative_candidates.append((first, second, demographic))
        else:
            expected_negative[demographic] += (len(group) * (len(group) - 1) // 2) * 4
            for source_index, source in enumerate(group):
                for reference in group[source_index + 1 :]:
                    for source_path in source.relative_paths:
                        for reference_path in reference.relative_paths:
                            first = edited.get(source_path)
                            second = edited.get(reference_path)
                            if first is not None and second is not None:
                                negative_candidates.append((first, second, demographic))

    if split == "train":
        maximum = train_negatives_per_positive * len(positive_items)
        if len(negative_candidates) > maximum:
            generator = rng_for(seed, edited_root, scenario, split, "negative-sample")
            indices = generator.choice(len(negative_candidates), size=maximum, replace=False)
            negative_items = [negative_candidates[int(index)] for index in indices]
        else:
            negative_items = negative_candidates
    else:
        negative_items = negative_candidates

    items = positive_items + negative_items
    if not positive_items or not negative_items:
        raise ValueError(
            f"{edited_root}/{scenario}/{split} has {len(positive_items)} positives and "
            f"{len(negative_items)} negatives"
        )
    features = np.stack([squared_difference(first, second) for first, second, _ in items])
    scores = np.asarray(
        [frozen_similarity(first, second) for first, second, _ in items], dtype=np.float64
    )
    labels = np.concatenate(
        (
            np.ones(len(positive_items), dtype=np.int8),
            np.zeros(len(negative_items), dtype=np.int8),
        )
    )
    demographics = np.asarray([demographic for _, _, demographic in items], dtype=object)
    return PairSet(
        features=features,
        frozen_scores=scores,
        labels=labels,
        demographics=demographics,
        expected_positive_by_demographic=dict(expected_positive),
        expected_negative_by_demographic=dict(expected_negative),
    )


def sigmoid(values: np.ndarray) -> np.ndarray:
    output = np.empty_like(values, dtype=np.float64)
    positive = values >= 0
    output[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponential = np.exp(values[~positive])
    output[~positive] = exponential / (1.0 + exponential)
    return output


def balanced_logistic_loss(
    matrix: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    bias: float,
    l2: float,
) -> float:
    logits = matrix @ weights + bias
    probabilities = sigmoid(logits)
    positive = labels == 1
    negative = ~positive
    epsilon = 1e-12
    positive_loss = -np.mean(np.log(np.clip(probabilities[positive], epsilon, 1.0)))
    negative_loss = -np.mean(np.log(np.clip(1.0 - probabilities[negative], epsilon, 1.0)))
    return float(0.5 * (positive_loss + negative_loss) + 0.5 * l2 * np.dot(weights, weights))


def fit_logistic(
    matrix: np.ndarray,
    labels: np.ndarray,
    *,
    l2: float,
    max_epochs: int,
    learning_rate: float,
    patience: int,
    tolerance: float,
) -> LogisticModel:
    labels_float = labels.astype(np.float64)
    positive = labels == 1
    negative = ~positive
    if not np.any(positive) or not np.any(negative):
        raise ValueError("logistic training requires both classes")
    sample_weights = np.empty(labels.size, dtype=np.float64)
    sample_weights[positive] = 0.5 / int(np.sum(positive))
    sample_weights[negative] = 0.5 / int(np.sum(negative))

    dimensions = matrix.shape[1]
    weights = np.zeros(dimensions, dtype=np.float64)
    bias = 0.0
    first_weights = np.zeros_like(weights)
    second_weights = np.zeros_like(weights)
    first_bias = 0.0
    second_bias = 0.0
    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8
    best_loss = math.inf
    best_weights = weights.copy()
    best_bias = bias
    stale = 0
    epochs_run = 0

    matrix64 = np.asarray(matrix, dtype=np.float64)
    for epoch in range(1, max_epochs + 1):
        logits = matrix64 @ weights + bias
        probabilities = sigmoid(logits)
        residual = (probabilities - labels_float) * sample_weights
        gradient_weights = matrix64.T @ residual + l2 * weights
        gradient_bias = float(np.sum(residual))

        first_weights = beta1 * first_weights + (1.0 - beta1) * gradient_weights
        second_weights = beta2 * second_weights + (1.0 - beta2) * np.square(
            gradient_weights
        )
        first_bias = beta1 * first_bias + (1.0 - beta1) * gradient_bias
        second_bias = beta2 * second_bias + (1.0 - beta2) * gradient_bias * gradient_bias
        first_weights_hat = first_weights / (1.0 - beta1**epoch)
        second_weights_hat = second_weights / (1.0 - beta2**epoch)
        first_bias_hat = first_bias / (1.0 - beta1**epoch)
        second_bias_hat = second_bias / (1.0 - beta2**epoch)
        weights -= learning_rate * first_weights_hat / (np.sqrt(second_weights_hat) + epsilon)
        bias -= learning_rate * first_bias_hat / (math.sqrt(second_bias_hat) + epsilon)

        loss = balanced_logistic_loss(matrix64, labels, weights, bias, l2)
        epochs_run = epoch
        if best_loss - loss > tolerance:
            best_loss = loss
            best_weights = weights.copy()
            best_bias = bias
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    return LogisticModel(
        weights=best_weights.astype(np.float32),
        bias=float(best_bias),
        l2=float(l2),
        epochs=epochs_run,
        final_loss=float(best_loss),
    )


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    positive_count = int(np.sum(labels == 1))
    negative_count = int(np.sum(labels == 0))
    if positive_count == 0 or negative_count == 0:
        return math.nan
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    start = 0
    while start < scores.size:
        end = start + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = 0.5 * ((start + 1) + end)
        ranks[order[start:end]] = average_rank
        start = end
    positive_rank_sum = float(np.sum(ranks[labels == 1]))
    return (
        positive_rank_sum - positive_count * (positive_count + 1) / 2.0
    ) / (positive_count * negative_count)


def eer(labels: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    positive_count = int(np.sum(labels == 1))
    negative_count = int(np.sum(labels == 0))
    if positive_count == 0 or negative_count == 0:
        return math.nan, math.nan
    thresholds = np.unique(scores)
    thresholds = np.concatenate(
        ([np.nextafter(thresholds[-1], np.inf)], thresholds[::-1], [np.nextafter(thresholds[0], -np.inf)])
    )
    best_difference = math.inf
    best_eer = math.nan
    best_threshold = math.nan
    for threshold in thresholds:
        accepted = scores >= threshold
        false_match_rate = float(np.mean(accepted[labels == 0]))
        false_nonmatch_rate = float(np.mean(~accepted[labels == 1]))
        difference = abs(false_match_rate - false_nonmatch_rate)
        if difference < best_difference:
            best_difference = difference
            best_eer = 0.5 * (false_match_rate + false_nonmatch_rate)
            best_threshold = float(threshold)
    return best_eer, best_threshold


def conservative_fmr_threshold(negative_scores: np.ndarray, target_fmr: float) -> float:
    negative_scores = np.asarray(negative_scores, dtype=np.float64)
    if negative_scores.size == 0:
        raise ValueError("threshold selection requires negative validation scores")
    if not 0 < target_fmr < 1:
        raise ValueError("target FMR must be strictly between zero and one")
    quantile = float(np.quantile(negative_scores, 1.0 - target_fmr, method="higher"))
    return float(np.nextafter(quantile, np.inf))


def metric_row(
    *,
    method: str,
    scenario: str,
    model_name: str,
    split: str,
    demographic: str,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    expected_positive: int,
    expected_negative: int,
    l2: Optional[float],
) -> dict:
    positive = labels == 1
    negative = labels == 0
    valid_positive = int(np.sum(positive))
    valid_negative = int(np.sum(negative))
    accepted = scores >= threshold
    tar = float(np.mean(accepted[positive])) if valid_positive else math.nan
    fmr = float(np.mean(accepted[negative])) if valid_negative else math.nan
    equal_error_rate, equal_error_threshold = eer(labels, scores)
    return {
        "method": method,
        "scenario": scenario,
        "model": model_name,
        "split": split,
        "demographic": demographic,
        "threshold": threshold,
        "selected_l2": "" if l2 is None else l2,
        "positive_pairs_expected": expected_positive,
        "positive_pairs_valid": valid_positive,
        "positive_coverage_percent": 100.0 * valid_positive / expected_positive
        if expected_positive
        else math.nan,
        "negative_pairs_expected": expected_negative,
        "negative_pairs_valid": valid_negative,
        "negative_coverage_percent": 100.0 * valid_negative / expected_negative
        if expected_negative
        else math.nan,
        "auc": binary_auc(labels, scores),
        "eer": equal_error_rate,
        "eer_threshold": equal_error_threshold,
        "tar_at_target_fmr": tar,
        "fmr_at_threshold": fmr,
        "adaptive_osr_percent": 100.0 * (1.0 - tar) if math.isfinite(tar) else math.nan,
    }


def rows_for_scores(
    *,
    method: str,
    scenario: str,
    model_name: str,
    split: str,
    pair_set: PairSet,
    scores: np.ndarray,
    threshold: float,
    l2: Optional[float],
) -> Tuple[dict, List[dict]]:
    overall = metric_row(
        method=method,
        scenario=scenario,
        model_name=model_name,
        split=split,
        demographic="ALL",
        labels=pair_set.labels,
        scores=scores,
        threshold=threshold,
        expected_positive=sum(pair_set.expected_positive_by_demographic.values()),
        expected_negative=sum(pair_set.expected_negative_by_demographic.values()),
        l2=l2,
    )
    demographic_rows: List[dict] = []
    for demographic in sorted(pair_set.expected_positive_by_demographic):
        mask = pair_set.demographics == demographic
        demographic_rows.append(
            metric_row(
                method=method,
                scenario=scenario,
                model_name=model_name,
                split=split,
                demographic=demographic,
                labels=pair_set.labels[mask],
                scores=scores[mask],
                threshold=threshold,
                expected_positive=pair_set.expected_positive_by_demographic[demographic],
                expected_negative=pair_set.expected_negative_by_demographic[demographic],
                l2=l2,
            )
        )
    valid_tar = [row["tar_at_target_fmr"] for row in demographic_rows if math.isfinite(row["tar_at_target_fmr"])]
    valid_fmr = [row["fmr_at_threshold"] for row in demographic_rows if math.isfinite(row["fmr_at_threshold"])]
    valid_osr = [row["adaptive_osr_percent"] for row in demographic_rows if math.isfinite(row["adaptive_osr_percent"])]
    overall["subgroup_tar_max_minus_min"] = max(valid_tar) - min(valid_tar) if valid_tar else math.nan
    overall["subgroup_fmr_max_minus_min"] = max(valid_fmr) - min(valid_fmr) if valid_fmr else math.nan
    overall["subgroup_osr_max_minus_min_points"] = max(valid_osr) - min(valid_osr) if valid_osr else math.nan
    return overall, demographic_rows


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> int:
    args = parse_args()
    methods = parse_methods(args.method)
    l2_grid = parse_l2_grid(args.l2_grid)
    if args.train_negatives_per_positive < 1:
        raise ValueError("--train-negatives-per-positive must be positive")
    for value, name in (
        (args.train_per_group, "train-per-group"),
        (args.validation_per_group, "validation-per-group"),
        (args.test_per_group, "test-per-group"),
    ):
        if value < 1:
            raise ValueError(f"--{name} must be positive")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = load_identity_manifest(args.pair_manifest.resolve())
    excluded_identities = load_excluded_identities(args.exclude_identities)
    known_identities = {record.identity for record in records}
    unknown_exclusions = sorted(excluded_identities.difference(known_identities))
    if unknown_exclusions:
        raise ValueError(
            "identity exclusion file contains identities absent from the manifest: "
            f"{unknown_exclusions[:12]}"
        )
    records = [
        record for record in records if record.identity not in excluded_identities
    ]
    if args.auto_split:
        remaining_by_demographic: Dict[str, int] = defaultdict(int)
        for record in records:
            remaining_by_demographic[record.demographic] += 1
        if not remaining_by_demographic:
            raise ValueError("no identities remain after exclusions")
        smallest_group = min(remaining_by_demographic.values())
        validation_per_group = max(1, smallest_group // 5)
        test_per_group = max(1, smallest_group // 5)
        train_per_group = smallest_group - validation_per_group - test_per_group
        if train_per_group < 1:
            raise ValueError(
                "too few identities remain for an automatic train/validation/test split"
            )
    else:
        train_per_group = args.train_per_group
        validation_per_group = args.validation_per_group
        test_per_group = args.test_per_group
    assignments, split_rows = split_identities(
        records,
        seed=args.seed,
        train_per_group=train_per_group,
        validation_per_group=validation_per_group,
        test_per_group=test_per_group,
    )
    allowed_roots = {args.original_root_name, *methods.values()}
    expected_signature = signature_from_linkability_metadata(
        args.linkability_metadata
    )
    embeddings, cache_inventory, config_signatures = load_embeddings(
        args.cache.resolve(),
        root_marker=args.root_marker,
        allowed_roots=allowed_roots,
        expected_signature=expected_signature,
    )
    dimensions = {
        vector.size for root in embeddings.values() for vector in root.values()
    }
    if len(dimensions) != 1:
        raise ValueError(f"cache contains inconsistent embedding dimensions: {dimensions}")

    summary_rows: List[dict] = []
    demographic_rows: List[dict] = []
    selection_rows: List[dict] = []
    coefficient_rows: List[dict] = []
    pair_counts: List[dict] = []

    for method_name, edited_root in methods.items():
        print(f"[METHOD] {method_name}: {edited_root}", flush=True)
        for scenario in SCENARIOS:
            print(f"  [SCENARIO] {scenario}", flush=True)
            train_pairs = build_pair_set(
                records,
                assignments,
                embeddings,
                original_root=args.original_root_name,
                edited_root=edited_root,
                split="train",
                scenario=scenario,
                seed=args.seed,
                train_negatives_per_positive=args.train_negatives_per_positive,
            )
            validation_pairs = build_pair_set(
                records,
                assignments,
                embeddings,
                original_root=args.original_root_name,
                edited_root=edited_root,
                split="validation",
                scenario=scenario,
                seed=args.seed,
                train_negatives_per_positive=args.train_negatives_per_positive,
            )
            test_pairs = build_pair_set(
                records,
                assignments,
                embeddings,
                original_root=args.original_root_name,
                edited_root=edited_root,
                split="test",
                scenario=scenario,
                seed=args.seed,
                train_negatives_per_positive=args.train_negatives_per_positive,
            )
            for split_name, pair_set in (
                ("train", train_pairs),
                ("validation", validation_pairs),
                ("test", test_pairs),
            ):
                pair_counts.append(
                    {
                        "method": method_name,
                        "scenario": scenario,
                        "split": split_name,
                        "positive_pairs_valid": int(np.sum(pair_set.labels == 1)),
                        "negative_pairs_valid": int(np.sum(pair_set.labels == 0)),
                        "positive_pairs_expected": sum(
                            pair_set.expected_positive_by_demographic.values()
                        ),
                        "negative_pairs_expected": sum(
                            pair_set.expected_negative_by_demographic.values()
                        ),
                    }
                )

            standardizer = Standardizer.fit(train_pairs.features)
            train_matrix = standardizer.transform(train_pairs.features)
            validation_matrix = standardizer.transform(validation_pairs.features)
            test_matrix = standardizer.transform(test_pairs.features)

            candidates: List[Tuple[float, float, float, LogisticModel]] = []
            for l2 in l2_grid:
                model = fit_logistic(
                    train_matrix,
                    train_pairs.labels,
                    l2=l2,
                    max_epochs=args.max_epochs,
                    learning_rate=args.learning_rate,
                    patience=args.early_stop_patience,
                    tolerance=args.early_stop_tolerance,
                )
                validation_scores = model.score(validation_matrix)
                validation_auc = binary_auc(validation_pairs.labels, validation_scores)
                validation_eer, _ = eer(validation_pairs.labels, validation_scores)
                candidates.append((validation_auc, -validation_eer, l2, model))
                selection_rows.append(
                    {
                        "method": method_name,
                        "scenario": scenario,
                        "l2": l2,
                        "validation_auc": validation_auc,
                        "validation_eer": validation_eer,
                        "epochs": model.epochs,
                        "training_loss": model.final_loss,
                        "selected": 0,
                    }
                )
                print(
                    f"    l2={l2:g} val_auc={validation_auc:.6f} "
                    f"val_eer={validation_eer:.6f} epochs={model.epochs}",
                    flush=True,
                )
            # Prefer higher AUC, lower EER, and then stronger regularization.
            _, _, selected_l2, selected_model = max(
                candidates, key=lambda item: (item[0], item[1], item[2])
            )
            for row in selection_rows:
                if (
                    row["method"] == method_name
                    and row["scenario"] == scenario
                    and float(row["l2"]) == selected_l2
                ):
                    row["selected"] = 1

            adaptive_validation_scores = selected_model.score(validation_matrix)
            adaptive_threshold = conservative_fmr_threshold(
                adaptive_validation_scores[validation_pairs.labels == 0], args.target_fmr
            )
            adaptive_test_scores = selected_model.score(test_matrix)
            frozen_threshold = conservative_fmr_threshold(
                validation_pairs.frozen_scores[validation_pairs.labels == 0], args.target_fmr
            )

            for model_name, scores, threshold, selected in (
                (
                    "frozen_arcface_cosine",
                    test_pairs.frozen_scores,
                    frozen_threshold,
                    None,
                ),
                (
                    "limited_adaptive_head",
                    adaptive_test_scores,
                    adaptive_threshold,
                    selected_l2,
                ),
            ):
                overall, per_demographic = rows_for_scores(
                    method=method_name,
                    scenario=scenario,
                    model_name=model_name,
                    split="test",
                    pair_set=test_pairs,
                    scores=scores,
                    threshold=threshold,
                    l2=selected,
                )
                if model_name == "frozen_arcface_cosine":
                    validation_scores = validation_pairs.frozen_scores
                else:
                    validation_scores = adaptive_validation_scores
                validation_negative = validation_pairs.labels == 0
                validation_positive = validation_pairs.labels == 1
                overall["validation_fmr_at_selected_threshold"] = float(
                    np.mean(validation_scores[validation_negative] >= threshold)
                )
                overall["validation_tar_at_selected_threshold"] = float(
                    np.mean(validation_scores[validation_positive] >= threshold)
                )
                summary_rows.append(overall)
                demographic_rows.extend(per_demographic)

            for index, (weight, mean, scale) in enumerate(
                zip(selected_model.weights, standardizer.mean, standardizer.scale)
            ):
                coefficient_rows.append(
                    {
                        "method": method_name,
                        "scenario": scenario,
                        "feature_index": index,
                        "weight": float(weight),
                        "training_mean": float(mean),
                        "training_scale": float(scale),
                    }
                )
            coefficient_rows.append(
                {
                    "method": method_name,
                    "scenario": scenario,
                    "feature_index": "bias",
                    "weight": selected_model.bias,
                    "training_mean": "",
                    "training_scale": "",
                }
            )
            print(
                f"    selected l2={selected_l2:g}; adaptive threshold={adaptive_threshold:.6f}; "
                f"frozen threshold={frozen_threshold:.6f}",
                flush=True,
            )

    write_csv(output_dir / "identity_splits.csv", split_rows)
    write_csv(output_dir / "pair_counts.csv", pair_counts)
    write_csv(output_dir / "model_selection.csv", selection_rows)
    write_csv(output_dir / "adaptive_verifier_summary.csv", summary_rows)
    write_csv(output_dir / "adaptive_verifier_by_demographic.csv", demographic_rows)
    write_csv(output_dir / "adaptive_verifier_coefficients.csv", coefficient_rows)

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": (
            "Frozen ArcFace embeddings; identity-disjoint demographic-stratified "
            "train/validation/test split; regularized linear verification head on "
            "squared differences; L2 and target-FMR threshold selected only on "
            "validation identities; held-out test evaluated once."
        ),
        "interpretation": (
            "This is a limited adaptive verifier with a frozen ArcFace backbone, "
            "not end-to-end recognizer retraining."
        ),
        "inputs": {
            "cache": str(args.cache.resolve()),
            "cache_sha256": sha256_file(args.cache.resolve()),
            "linkability_metadata": (
                None
                if args.linkability_metadata is None
                else str(args.linkability_metadata.resolve())
            ),
            "pair_manifest": str(args.pair_manifest.resolve()),
            "pair_manifest_sha256": sha256_file(args.pair_manifest.resolve()),
            "identity_exclusions": (
                None
                if args.exclude_identities is None
                else str(args.exclude_identities.resolve())
            ),
            "identity_exclusions_sha256": (
                None
                if args.exclude_identities is None
                else sha256_file(args.exclude_identities.resolve())
            ),
            "excluded_identity_count": len(excluded_identities),
        },
        "cache_config_signatures": config_signatures,
        "cache_inventory": cache_inventory,
        "root_marker": args.root_marker,
        "original_root_name": args.original_root_name,
        "methods": methods,
        "embedding_dimension": next(iter(dimensions)),
        "identity_count": len(records),
        "demographics": sorted({record.demographic for record in records}),
        "split": {
            "seed": args.seed,
            "auto_split": args.auto_split,
            "train_per_group": train_per_group,
            "validation_per_group": validation_per_group,
            "test_per_group": test_per_group,
            "assignment_rule": "SHA-256 ordering within demographic before missing embeddings are removed",
        },
        "training": {
            "feature": "squared coordinate difference of L2-normalized embeddings",
            "same_demographic_negatives": True,
            "train_negatives_per_positive": args.train_negatives_per_positive,
            "l2_grid": l2_grid,
            "max_epochs": args.max_epochs,
            "learning_rate": args.learning_rate,
            "early_stop_patience": args.early_stop_patience,
            "early_stop_tolerance": args.early_stop_tolerance,
        },
        "evaluation": {
            "target_fmr": args.target_fmr,
            "threshold_selection": "conservative validation-negative quantile",
            "scenarios": list(SCENARIOS),
            "negative_pairing": "within-demographic, cross-identity only",
        },
        "outputs": {
            "summary_rows": len(summary_rows),
            "demographic_rows": len(demographic_rows),
            "model_selection_rows": len(selection_rows),
        },
    }
    with (output_dir / "adaptive_verifier_metadata.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(json_safe(metadata), stream, indent=2, sort_keys=True)
        stream.write("\n")

    lines = [
        "LIMITED ADAPTIVE ARCFACE VERIFIER",
        "=================================",
        metadata["protocol"],
        metadata["interpretation"],
        "",
    ]
    for row in summary_rows:
        lines.append(
            f"{row['method']} | {row['scenario']} | {row['model']}: "
            f"AUC={row['auc']:.4f}, EER={100.0*row['eer']:.2f}%, "
            f"TAR@{100.0*args.target_fmr:.1f}%FMR={100.0*row['tar_at_target_fmr']:.2f}%, "
            f"OSR={row['adaptive_osr_percent']:.2f}%, "
            f"positive coverage={row['positive_coverage_percent']:.2f}%"
        )
    (output_dir / "adaptive_verifier_summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"[DONE] Results written to {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"[FATAL] {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise
