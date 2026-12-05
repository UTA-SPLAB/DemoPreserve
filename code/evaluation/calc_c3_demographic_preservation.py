#!/usr/bin/env python3
"""Measure demographic preservation for three proposed-method C3 edits.

For every image, the script compares the demographic predictions for the
original image and the edited image at the same relative path. Results
are reported separately for race, gender, and their conjunction for the eight
race-gender groups used in the paper.

The paper uses two related descriptions of preservation, so both are emitted:

1. paired prediction agreement (primary): prediction(edited) == prediction(original)
2. source-label preservation: prediction(edited) == demographic folder label

The first matches Section 5.1 and the requested original-vs-edited comparison.
The second matches the captions of the paper's source-label result tables.

No images are copied, changed, or deleted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torchvision
from torchvision import models, transforms
from ultralytics import YOLO
import ultralytics


METHOD = "Proposed_C3"
COMPARISON = "same_image_original_vs_edited"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VALID_RACES = {"Asian", "Black", "Indian", "White"}
VALID_GENDERS = {"Male", "Female"}
FAIRFACE_GENDERS = ("Male", "Female")

# Paper order: Asian/Black/Indian/White x Female/Male.
DEMOGRAPHICS: Sequence[Tuple[str, str, str, str, str]] = (
    ("AF", "asian_females", "Asian Females", "Asian", "Female"),
    ("AM", "asian_males", "Asian Males", "Asian", "Male"),
    ("BF", "black_females", "Black Females", "Black", "Female"),
    ("BM", "black_males", "Black Males", "Black", "Male"),
    ("IF", "indian_females", "Indian Females", "Indian", "Female"),
    ("IM", "indian_males", "Indian Males", "Indian", "Male"),
    ("WF", "white_females", "White Females", "White", "Female"),
    ("WM", "white_males", "White Males", "White", "Male"),
)
DEMO_BY_CANONICAL = {
    canonical: {
        "code": code,
        "label": label,
        "race": race,
        "gender": gender,
    }
    for code, canonical, label, race, gender in DEMOGRAPHICS
}
DEMO_ORDER = {canonical: index for index, (_, canonical, _, _, _) in enumerate(DEMOGRAPHICS)}

REPORT_FILENAMES = (
    "c3_demographic_preservation_pairs.csv",
    "c3_demographic_preservation_by_demographic.csv",
    "c3_demographic_preservation_dataset_summary.csv",
    "c3_demographic_preservation_paper_table.csv",
    "c3_demographic_preservation_failures.csv",
    "c3_demographic_preservation_summary.txt",
    "c3_demographic_preservation_metadata.json",
)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    original_root: Path
    edited_root: Path
    expected_identities_per_demographic: int


@dataclass(frozen=True)
class ImagePair:
    dataset: str
    demographic_code: str
    demographic_canonical: str
    demographic: str
    identity: str
    relative_path: str
    original_path: Path
    edited_path: Path
    expected_race: str
    expected_gender: str


@dataclass
class Prediction:
    label: str = ""
    confidence: Optional[float] = None
    error: str = ""


class StructureError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def natural_key(value: str) -> List[Any]:
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", str(value))
    ]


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


def normalize_race(label: Any) -> str:
    """Normalize RFW/YOLO names to the four folder-label names."""
    normalized = re.sub(r"[^a-z]+", "", str(label).casefold())
    if "african" in normalized:
        return "Black"
    if "caucasian" in normalized:
        return "White"
    for candidate in ("Asian", "Black", "Indian", "White"):
        if candidate.casefold() in normalized:
            return candidate
    return "Unknown"


def safe_percent(numerator: int, denominator: int) -> Optional[float]:
    if denominator <= 0:
        return None
    return 100.0 * numerator / denominator


def display_percent(value: Optional[float]) -> str:
    return "NA" if value is None else f"{value:.2f}%"


def bool_cell(value: Optional[bool]) -> Any:
    return "" if value is None else int(value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_devices(requested: str) -> Tuple[torch.device, str]:
    requested = str(requested).strip()
    if requested.casefold() == "cpu":
        return torch.device("cpu"), "cpu"
    if requested.isdigit():
        if torch.cuda.is_available():
            return torch.device(f"cuda:{requested}"), requested
        print("[WARN] CUDA unavailable; using CPU.", file=sys.stderr, flush=True)
        return torch.device("cpu"), "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA unavailable; using CPU.", file=sys.stderr, flush=True)
        return torch.device("cpu"), "cpu"
    return torch.device(requested), requested


def load_fairface_gender_model(checkpoint_path: Path, device: torch.device):
    """Load the same standard 18-output FairFace ResNet34 as the prior filter."""
    try:
        model = models.resnet34(weights=None)
    except TypeError:  # older torchvision
        model = models.resnet34(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 18)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Unsupported FairFace checkpoint: {checkpoint_path}")

    state_dict = {}
    for key, value in checkpoint.items():
        state_dict[key[7:] if key.startswith("module.") else key] = value
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


FAIRFACE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ]
)


@torch.inference_mode()
def _predict_gender_batch(model, images: Sequence[Image.Image], device: torch.device) -> List[Prediction]:
    batch = torch.stack([FAIRFACE_TRANSFORM(image) for image in images]).to(device)
    logits = model(batch)
    if logits.ndim != 2 or logits.shape[1] < 9:
        raise RuntimeError(f"Expected at least 9 FairFace outputs; got {tuple(logits.shape)}")
    probabilities = torch.softmax(logits[:, 7:9], dim=1)
    confidences, indices = probabilities.max(dim=1)
    return [
        Prediction(FAIRFACE_GENDERS[int(index)], float(confidence), "")
        for index, confidence in zip(indices.cpu(), confidences.cpu())
    ]


def predict_genders_safely(model, images: Sequence[Image.Image], device: torch.device) -> List[Prediction]:
    try:
        return _predict_gender_batch(model, images, device)
    except Exception as batch_error:
        predictions: List[Prediction] = []
        for image in images:
            try:
                predictions.extend(_predict_gender_batch(model, [image], device))
            except Exception as error:
                predictions.append(
                    Prediction(error=f"{type(error).__name__}: {error}; batch={batch_error}")
                )
        return predictions


def _predict_race_batch(
    model,
    images: Sequence[Image.Image],
    yolo_device: str,
    batch_size: int,
    image_size: int,
) -> List[Prediction]:
    results = model.predict(
        source=list(images),
        device=yolo_device,
        batch=max(1, batch_size),
        imgsz=image_size,
        verbose=False,
    )
    if len(results) != len(images):
        raise RuntimeError(f"YOLO returned {len(results)} results for {len(images)} images")
    predictions: List[Prediction] = []
    for result in results:
        if result.probs is None:
            predictions.append(Prediction(label="Unknown", confidence=0.0, error="no_probs"))
            continue
        class_index = int(result.probs.top1)
        raw_label = result.names[class_index]
        confidence = float(result.probs.top1conf.item())
        label = normalize_race(raw_label)
        error = "" if label in VALID_RACES else f"unsupported_label:{raw_label}"
        predictions.append(Prediction(label=label, confidence=confidence, error=error))
    return predictions


def predict_races_safely(
    model,
    images: Sequence[Image.Image],
    yolo_device: str,
    batch_size: int,
    image_size: int,
) -> List[Prediction]:
    try:
        return _predict_race_batch(model, images, yolo_device, batch_size, image_size)
    except Exception as batch_error:
        predictions: List[Prediction] = []
        for image in images:
            try:
                predictions.extend(
                    _predict_race_batch(model, [image], yolo_device, 1, image_size)
                )
            except Exception as error:
                predictions.append(
                    Prediction(error=f"{type(error).__name__}: {error}; batch={batch_error}")
                )
        return predictions


def scan_tree(
    root: Path,
    dataset_name: str,
    tree_name: str,
    expected_identities_per_demographic: int,
) -> Dict[str, Path]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise StructureError(f"{dataset_name} {tree_name} root not found: {root}")

    image_paths = sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
        ),
        key=lambda path: natural_key(path.relative_to(root).as_posix()),
    )
    if not image_paths:
        raise StructureError(f"{dataset_name} {tree_name}: no images under {root}")

    errors: List[str] = []
    inventory: Dict[str, Path] = {}
    identities_by_demo: Dict[str, set] = defaultdict(set)
    counts_by_identity: Dict[Tuple[str, str], int] = defaultdict(int)
    actual_demo_names: Dict[str, str] = {}

    for path in image_paths:
        relative = path.relative_to(root)
        if path.suffix.casefold() != ".jpg":
            errors.append(f"non-JPG image: {relative.as_posix()}")
        if len(relative.parts) != 3:
            errors.append(
                f"expected demographic/identity/file.jpg, found: {relative.as_posix()}"
            )
            continue
        demo_name, identity, _filename = relative.parts
        canonical = canonicalize_demographic(demo_name)
        if canonical not in DEMO_BY_CANONICAL:
            errors.append(f"unexpected demographic folder: {demo_name}")
            continue
        previous_name = actual_demo_names.setdefault(canonical, demo_name)
        if previous_name != demo_name:
            errors.append(
                f"demographic collision after normalization: {previous_name} vs {demo_name}"
            )
        key = relative.as_posix()
        if key in inventory:
            errors.append(f"duplicate relative path: {key}")
            continue
        inventory[key] = path
        identities_by_demo[canonical].add(identity)
        counts_by_identity[(canonical, identity)] += 1

    expected_demo_set = set(DEMO_BY_CANONICAL)
    observed_demo_set = set(identities_by_demo)
    missing_demos = sorted(expected_demo_set - observed_demo_set)
    if missing_demos:
        errors.append(f"missing demographic folders: {', '.join(missing_demos)}")
    for canonical in sorted(expected_demo_set & observed_demo_set, key=DEMO_ORDER.get):
        identity_count = len(identities_by_demo[canonical])
        if identity_count != expected_identities_per_demographic:
            errors.append(
                f"{canonical}: expected {expected_identities_per_demographic} identities, "
                f"found {identity_count}"
            )
        for identity in sorted(identities_by_demo[canonical], key=natural_key):
            image_count = counts_by_identity[(canonical, identity)]
            if image_count != 2:
                errors.append(
                    f"{canonical}/{identity}: expected 2 JPG images, found {image_count}"
                )

    expected_total = 8 * expected_identities_per_demographic * 2
    if len(inventory) != expected_total:
        errors.append(f"expected {expected_total} JPG images, found {len(inventory)}")
    if errors:
        shown = "\n  - ".join(errors[:40])
        remainder = "" if len(errors) <= 40 else f"\n  - ... {len(errors) - 40} more"
        raise StructureError(
            f"{dataset_name} {tree_name} validation failed ({len(errors)} issue(s)):\n"
            f"  - {shown}{remainder}"
        )
    return inventory


def build_pairs(spec: DatasetSpec) -> List[ImagePair]:
    original = scan_tree(
        spec.original_root,
        spec.name,
        "original",
        spec.expected_identities_per_demographic,
    )
    edited = scan_tree(
        spec.edited_root,
        spec.name,
        "EDITED",
        spec.expected_identities_per_demographic,
    )
    original_paths = set(original)
    edited_paths = set(edited)
    if original_paths != edited_paths:
        missing = sorted(original_paths - edited_paths, key=natural_key)
        extra = sorted(edited_paths - original_paths, key=natural_key)
        raise StructureError(
            f"{spec.name}: original/EDITED relative paths differ. "
            f"Missing EDITED={len(missing)} {missing[:10]}; extra EDITED={len(extra)} {extra[:10]}"
        )

    pairs: List[ImagePair] = []
    for relative_path in sorted(original, key=natural_key):
        parts = Path(relative_path).parts
        demo_name, identity = parts[0], parts[1]
        canonical = canonicalize_demographic(demo_name)
        metadata = DEMO_BY_CANONICAL[canonical]
        pairs.append(
            ImagePair(
                dataset=spec.name,
                demographic_code=metadata["code"],
                demographic_canonical=canonical,
                demographic=metadata["label"],
                identity=identity,
                relative_path=relative_path,
                original_path=original[relative_path],
                edited_path=edited[relative_path],
                expected_race=metadata["race"],
                expected_gender=metadata["gender"],
            )
        )
    return pairs


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB").copy()


PAIR_FIELDS = [
    "dataset", "method", "comparison", "demographic_code", "demographic",
    "identity", "relative_path", "expected_race", "expected_gender",
    "original_path", "edited_path",
    "original_race", "original_race_confidence", "edited_race", "edited_race_confidence",
    "original_gender", "original_gender_confidence", "edited_gender", "edited_gender_confidence",
    "original_race_valid", "edited_race_valid", "race_pair_valid", "race_preserved",
    "original_gender_valid", "edited_gender_valid", "gender_pair_valid", "gender_preserved",
    "joint_pair_valid", "joint_preserved",
    "original_race_matches_expected", "edited_race_matches_expected",
    "original_gender_matches_expected", "edited_gender_matches_expected",
    "original_joint_matches_expected", "edited_joint_matches_expected",
    "status", "error",
]


def error_row(pair: ImagePair, error: Exception) -> Dict[str, Any]:
    row = {field: "" for field in PAIR_FIELDS}
    row.update(
        {
            "dataset": pair.dataset,
            "method": METHOD,
            "comparison": COMPARISON,
            "demographic_code": pair.demographic_code,
            "demographic": pair.demographic,
            "identity": pair.identity,
            "relative_path": pair.relative_path,
            "expected_race": pair.expected_race,
            "expected_gender": pair.expected_gender,
            "original_path": str(pair.original_path),
            "edited_path": str(pair.edited_path),
            "original_race_valid": 0,
            "edited_race_valid": 0,
            "race_pair_valid": 0,
            "original_gender_valid": 0,
            "edited_gender_valid": 0,
            "gender_pair_valid": 0,
            "joint_pair_valid": 0,
            "status": "image_error",
            "error": f"{type(error).__name__}: {error}",
        }
    )
    return row


def make_result_row(
    pair: ImagePair,
    original_race: Prediction,
    edited_race: Prediction,
    original_gender: Prediction,
    edited_gender: Prediction,
) -> Dict[str, Any]:
    original_race_valid = not original_race.error and original_race.label in VALID_RACES
    edited_race_valid = not edited_race.error and edited_race.label in VALID_RACES
    original_gender_valid = not original_gender.error and original_gender.label in VALID_GENDERS
    edited_gender_valid = not edited_gender.error and edited_gender.label in VALID_GENDERS

    race_pair_valid = original_race_valid and edited_race_valid
    gender_pair_valid = original_gender_valid and edited_gender_valid
    joint_pair_valid = race_pair_valid and gender_pair_valid

    race_preserved = (
        original_race.label == edited_race.label if race_pair_valid else None
    )
    gender_preserved = (
        original_gender.label == edited_gender.label if gender_pair_valid else None
    )
    joint_preserved = (
        bool(race_preserved and gender_preserved) if joint_pair_valid else None
    )

    original_race_expected = (
        original_race.label == pair.expected_race if original_race_valid else None
    )
    edited_race_expected = edited_race.label == pair.expected_race if edited_race_valid else None
    original_gender_expected = (
        original_gender.label == pair.expected_gender if original_gender_valid else None
    )
    edited_gender_expected = (
        edited_gender.label == pair.expected_gender if edited_gender_valid else None
    )
    original_joint_expected = (
        bool(original_race_expected and original_gender_expected)
        if original_race_valid and original_gender_valid
        else None
    )
    edited_joint_expected = (
        bool(edited_race_expected and edited_gender_expected)
        if edited_race_valid and edited_gender_valid
        else None
    )

    errors = []
    for role, prediction in (
        ("original_race", original_race),
        ("edited_race", edited_race),
        ("original_gender", original_gender),
        ("edited_gender", edited_gender),
    ):
        if prediction.error:
            errors.append(f"{role}:{prediction.error}")
    if race_pair_valid and gender_pair_valid:
        status = "ok"
    elif race_pair_valid or gender_pair_valid:
        status = "partial"
    else:
        status = "failed"

    return {
        "dataset": pair.dataset,
        "method": METHOD,
        "comparison": COMPARISON,
        "demographic_code": pair.demographic_code,
        "demographic": pair.demographic,
        "identity": pair.identity,
        "relative_path": pair.relative_path,
        "expected_race": pair.expected_race,
        "expected_gender": pair.expected_gender,
        "original_path": str(pair.original_path),
        "edited_path": str(pair.edited_path),
        "original_race": original_race.label,
        "original_race_confidence": "" if original_race.confidence is None else original_race.confidence,
        "edited_race": edited_race.label,
        "edited_race_confidence": "" if edited_race.confidence is None else edited_race.confidence,
        "original_gender": original_gender.label,
        "original_gender_confidence": "" if original_gender.confidence is None else original_gender.confidence,
        "edited_gender": edited_gender.label,
        "edited_gender_confidence": "" if edited_gender.confidence is None else edited_gender.confidence,
        "original_race_valid": int(original_race_valid),
        "edited_race_valid": int(edited_race_valid),
        "race_pair_valid": int(race_pair_valid),
        "race_preserved": bool_cell(race_preserved),
        "original_gender_valid": int(original_gender_valid),
        "edited_gender_valid": int(edited_gender_valid),
        "gender_pair_valid": int(gender_pair_valid),
        "gender_preserved": bool_cell(gender_preserved),
        "joint_pair_valid": int(joint_pair_valid),
        "joint_preserved": bool_cell(joint_preserved),
        "original_race_matches_expected": bool_cell(original_race_expected),
        "edited_race_matches_expected": bool_cell(edited_race_expected),
        "original_gender_matches_expected": bool_cell(original_gender_expected),
        "edited_gender_matches_expected": bool_cell(edited_gender_expected),
        "original_joint_matches_expected": bool_cell(original_joint_expected),
        "edited_joint_matches_expected": bool_cell(edited_joint_expected),
        "status": status,
        "error": "; ".join(errors),
    }


def evaluate_pairs(
    pairs: Sequence[ImagePair],
    race_model,
    gender_model,
    torch_device: torch.device,
    yolo_device: str,
    batch_size: int,
    race_image_size: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    ranges = range(0, len(pairs), batch_size)
    for start in tqdm(ranges, desc="Classifying original/EDITED pairs"):
        batch_pairs = list(pairs[start:start + batch_size])
        valid_pairs: List[ImagePair] = []
        originals: List[Image.Image] = []
        edited_images: List[Image.Image] = []
        for pair in batch_pairs:
            try:
                original_image = load_rgb(pair.original_path)
                edited_image = load_rgb(pair.edited_path)
                originals.append(original_image)
                edited_images.append(edited_image)
                valid_pairs.append(pair)
            except Exception as error:
                rows.append(error_row(pair, error))

        if not valid_pairs:
            continue
        images = originals + edited_images
        race_predictions = predict_races_safely(
            race_model,
            images,
            yolo_device,
            batch_size=len(images),
            image_size=race_image_size,
        )
        gender_predictions = predict_genders_safely(gender_model, images, torch_device)
        count = len(valid_pairs)
        for index, pair in enumerate(valid_pairs):
            rows.append(
                make_result_row(
                    pair,
                    race_predictions[index],
                    race_predictions[index + count],
                    gender_predictions[index],
                    gender_predictions[index + count],
                )
            )
    rows.sort(
        key=lambda row: (
            row["dataset"],
            DEMO_ORDER[canonicalize_demographic(row["demographic"])],
            natural_key(row["identity"]),
            natural_key(row["relative_path"]),
        )
    )
    return rows


def metric_stats(rows: Sequence[Dict[str, Any]], valid_field: str, success_field: str):
    valid_rows = [row for row in rows if str(row.get(valid_field, "")) == "1"]
    successes = sum(int(row[success_field]) for row in valid_rows)
    return len(valid_rows), successes, safe_percent(successes, len(valid_rows))


def expected_stats(rows: Sequence[Dict[str, Any]], valid_field: str, match_field: str):
    valid_rows = [row for row in rows if str(row.get(valid_field, "")) == "1"]
    successes = sum(int(row[match_field]) for row in valid_rows)
    return len(valid_rows), successes, safe_percent(successes, len(valid_rows))


def summarize(
    rows: Sequence[Dict[str, Any]], specs: Sequence[DatasetSpec]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    demographic_rows: List[Dict[str, Any]] = []
    dataset_rows: List[Dict[str, Any]] = []
    paper_rows: List[Dict[str, Any]] = []

    for spec in specs:
        dataset_items = [row for row in rows if row["dataset"] == spec.name]
        group_outputs: List[Dict[str, Any]] = []
        for code, canonical, label, _race, _gender in DEMOGRAPHICS:
            group = [row for row in dataset_items if row["demographic_code"] == code]
            race_valid, race_success, race_rate = metric_stats(
                group, "race_pair_valid", "race_preserved"
            )
            gender_valid, gender_success, gender_rate = metric_stats(
                group, "gender_pair_valid", "gender_preserved"
            )
            joint_valid, joint_success, joint_rate = metric_stats(
                group, "joint_pair_valid", "joint_preserved"
            )
            original_race_valid, original_race_match, original_race_rate = expected_stats(
                group, "original_race_valid", "original_race_matches_expected"
            )
            edited_race_valid, edited_race_match, edited_race_rate = expected_stats(
                group, "edited_race_valid", "edited_race_matches_expected"
            )
            original_gender_valid, original_gender_match, original_gender_rate = expected_stats(
                group, "original_gender_valid", "original_gender_matches_expected"
            )
            edited_gender_valid, edited_gender_match, edited_gender_rate = expected_stats(
                group, "edited_gender_valid", "edited_gender_matches_expected"
            )
            original_joint_valid = sum(
                int(row.get("original_race_valid", 0))
                and int(row.get("original_gender_valid", 0))
                for row in group
            )
            original_joint_match = sum(
                int(row["original_joint_matches_expected"])
                for row in group
                if row.get("original_joint_matches_expected", "") != ""
            )
            edited_joint_valid = sum(
                int(row.get("edited_race_valid", 0)) and int(row.get("edited_gender_valid", 0))
                for row in group
            )
            edited_joint_match = sum(
                int(row["edited_joint_matches_expected"])
                for row in group
                if row.get("edited_joint_matches_expected", "") != ""
            )
            output = {
                "dataset": spec.name,
                "method": METHOD,
                "comparison": COMPARISON,
                "demographic_code": code,
                "demographic": label,
                "expected_images": spec.expected_identities_per_demographic * 2,
                "observed_pairs": len(group),
                "observed_identities": len({row["identity"] for row in group}),
                "race_valid_pairs": race_valid,
                "race_failed_pairs": len(group) - race_valid,
                "race_coverage_percent": safe_percent(race_valid, len(group)),
                "race_preserved_pairs": race_success,
                "race_pair_preservation_percent": race_rate,
                "gender_valid_pairs": gender_valid,
                "gender_failed_pairs": len(group) - gender_valid,
                "gender_coverage_percent": safe_percent(gender_valid, len(group)),
                "gender_preserved_pairs": gender_success,
                "gender_pair_preservation_percent": gender_rate,
                "joint_valid_pairs": joint_valid,
                "joint_failed_pairs": len(group) - joint_valid,
                "joint_coverage_percent": safe_percent(joint_valid, len(group)),
                "joint_preserved_pairs": joint_success,
                "joint_pair_preservation_percent": joint_rate,
                "original_race_valid": original_race_valid,
                "original_race_matches_expected": original_race_match,
                "original_race_expected_accuracy_percent": original_race_rate,
                "edited_race_valid": edited_race_valid,
                "edited_race_matches_expected": edited_race_match,
                "edited_race_source_label_preservation_percent": edited_race_rate,
                "original_gender_valid": original_gender_valid,
                "original_gender_matches_expected": original_gender_match,
                "original_gender_expected_accuracy_percent": original_gender_rate,
                "edited_gender_valid": edited_gender_valid,
                "edited_gender_matches_expected": edited_gender_match,
                "edited_gender_source_label_preservation_percent": edited_gender_rate,
                "original_joint_valid": original_joint_valid,
                "original_joint_matches_expected": original_joint_match,
                "original_joint_expected_accuracy_percent": safe_percent(
                    original_joint_match, original_joint_valid
                ),
                "edited_joint_valid": edited_joint_valid,
                "edited_joint_matches_expected": edited_joint_match,
                "edited_joint_source_label_preservation_percent": safe_percent(
                    edited_joint_match, edited_joint_valid
                ),
            }
            demographic_rows.append(output)
            group_outputs.append(output)

        def sum_field(field: str) -> int:
            return sum(int(row[field]) for row in group_outputs)

        def macro(field: str) -> Optional[float]:
            values = [row[field] for row in group_outputs]
            return statistics.fmean(values) if all(value is not None for value in values) else None

        summary = {
            "dataset": spec.name,
            "method": METHOD,
            "comparison": COMPARISON,
            "demographics": 8,
            "expected_identities_per_demographic": spec.expected_identities_per_demographic,
            "expected_total_identities": spec.expected_identities_per_demographic * 8,
            "expected_total_images": spec.expected_identities_per_demographic * 16,
            "observed_pairs": len(dataset_items),
        }
        for prefix, valid_field, success_field, rate_field in (
            ("race_pair", "race_valid_pairs", "race_preserved_pairs", "race_pair_preservation_percent"),
            ("gender_pair", "gender_valid_pairs", "gender_preserved_pairs", "gender_pair_preservation_percent"),
            ("joint_pair", "joint_valid_pairs", "joint_preserved_pairs", "joint_pair_preservation_percent"),
        ):
            valid = sum_field(valid_field)
            successes = sum_field(success_field)
            summary[f"{prefix}_valid"] = valid
            summary[f"{prefix}_failed"] = len(dataset_items) - valid
            summary[f"{prefix}_coverage_percent"] = safe_percent(valid, len(dataset_items))
            summary[f"{prefix}_preserved"] = successes
            summary[f"{prefix}_micro_preservation_percent"] = safe_percent(successes, valid)
            summary[f"{prefix}_macro_preservation_percent"] = macro(rate_field)

        for prefix, valid_field, success_field, rate_field in (
            ("original_race_expected", "original_race_valid", "original_race_matches_expected", "original_race_expected_accuracy_percent"),
            ("edited_race_source_label", "edited_race_valid", "edited_race_matches_expected", "edited_race_source_label_preservation_percent"),
            ("original_gender_expected", "original_gender_valid", "original_gender_matches_expected", "original_gender_expected_accuracy_percent"),
            ("edited_gender_source_label", "edited_gender_valid", "edited_gender_matches_expected", "edited_gender_source_label_preservation_percent"),
            ("original_joint_expected", "original_joint_valid", "original_joint_matches_expected", "original_joint_expected_accuracy_percent"),
            ("edited_joint_source_label", "edited_joint_valid", "edited_joint_matches_expected", "edited_joint_source_label_preservation_percent"),
        ):
            valid = sum_field(valid_field)
            successes = sum_field(success_field)
            summary[f"{prefix}_valid"] = valid
            summary[f"{prefix}_matches"] = successes
            summary[f"{prefix}_micro_percent"] = safe_percent(successes, valid)
            summary[f"{prefix}_macro_percent"] = macro(rate_field)
        dataset_rows.append(summary)

        wide_specs = (
            ("paired_race", "race_pair_preservation_percent", "race_pair"),
            ("paired_gender", "gender_pair_preservation_percent", "gender_pair"),
            ("paired_joint", "joint_pair_preservation_percent", "joint_pair"),
            ("source_label_race", "edited_race_source_label_preservation_percent", "edited_race_source_label"),
            ("source_label_gender", "edited_gender_source_label_preservation_percent", "edited_gender_source_label"),
            ("source_label_joint", "edited_joint_source_label_preservation_percent", "edited_joint_source_label"),
        )
        for metric, group_field, summary_prefix in wide_specs:
            wide: Dict[str, Any] = {
                "dataset": spec.name,
                "method": METHOD,
                "metric": metric,
            }
            for group in group_outputs:
                wide[group["demographic_code"]] = group[group_field]
            if summary_prefix.endswith("_pair"):
                wide["Overall_macro"] = summary[f"{summary_prefix}_macro_preservation_percent"]
                wide["Micro_overall"] = summary[f"{summary_prefix}_micro_preservation_percent"]
                wide["Coverage_percent"] = summary[f"{summary_prefix}_coverage_percent"]
            else:
                wide["Overall_macro"] = summary[f"{summary_prefix}_macro_percent"]
                wide["Micro_overall"] = summary[f"{summary_prefix}_micro_percent"]
                wide["Coverage_percent"] = safe_percent(
                    int(summary[f"{summary_prefix}_valid"]), len(dataset_items)
                )
            paper_rows.append(wide)

    return demographic_rows, dataset_rows, paper_rows


def write_csv_atomic(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def write_text_atomic(path: Path, text: str):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def make_text_summary(
    demographic_rows: Sequence[Dict[str, Any]],
    dataset_rows: Sequence[Dict[str, Any]],
    collection_label: str,
) -> str:
    lines = [
        f"{collection_label} C3 DEMOGRAPHIC PRESERVATION",
        "=" * 78,
        "Primary metric: classifier prediction(edited) == classifier prediction(original)",
        "Source-label diagnostic: classifier prediction(edited) == source folder label",
        "No confidence threshold is applied to preservation predictions.",
        "",
    ]
    for summary in dataset_rows:
        dataset = summary["dataset"]
        lines.extend(
            [
                dataset,
                "-" * len(dataset),
                f"Matched image pairs: {summary['observed_pairs']:,}",
                "Paired prediction agreement (paper Section 5.1 / requested metric):",
                f"  Race:  macro={display_percent(summary['race_pair_macro_preservation_percent'])}, "
                f"micro={display_percent(summary['race_pair_micro_preservation_percent'])}, "
                f"coverage={display_percent(summary['race_pair_coverage_percent'])}",
                f"  Gender: macro={display_percent(summary['gender_pair_macro_preservation_percent'])}, "
                f"micro={display_percent(summary['gender_pair_micro_preservation_percent'])}, "
                f"coverage={display_percent(summary['gender_pair_coverage_percent'])}",
                f"  Joint:  macro={display_percent(summary['joint_pair_macro_preservation_percent'])}, "
                f"micro={display_percent(summary['joint_pair_micro_preservation_percent'])}, "
                f"coverage={display_percent(summary['joint_pair_coverage_percent'])}",
                "Source-folder label preservation (paper result-table convention):",
                f"  Race:  macro={display_percent(summary['edited_race_source_label_macro_percent'])}, "
                f"micro={display_percent(summary['edited_race_source_label_micro_percent'])}",
                f"  Gender: macro={display_percent(summary['edited_gender_source_label_macro_percent'])}, "
                f"micro={display_percent(summary['edited_gender_source_label_micro_percent'])}",
                "Per demographic (paired race / paired gender / paired joint):",
            ]
        )
        for code, _canonical, label, _race, _gender in DEMOGRAPHICS:
            row = next(
                item
                for item in demographic_rows
                if item["dataset"] == dataset and item["demographic_code"] == code
            )
            lines.append(
                f"  {code} {label:<15} "
                f"{display_percent(row['race_pair_preservation_percent']):>8} / "
                f"{display_percent(row['gender_pair_preservation_percent']):>8} / "
                f"{display_percent(row['joint_pair_preservation_percent']):>8}"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare race and gender predictions for original images and the "
            "three proposed-method C3 edit settings."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("delta28", "delta32", "delta32_vpush4"),
        default=("delta28", "delta32", "delta32_vpush4"),
        help="C3 edit settings to evaluate (default: all three).",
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
        "--race-model",
        type=Path,
        default=Path("/home/sadegh/Demographic_Preserving/yolo11l_rfw_4race2.pt"),
    )
    parser.add_argument(
        "--gender-model",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/FairFace_gender/"
            "res34_fair_align_multi_7_20190809.pt"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "results_bfw_c3_demographic_preservation"
        ),
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--race-imgsz", type=int, default=224)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    if args.batch < 1:
        raise ValueError("--batch must be positive")
    if args.race_imgsz < 1:
        raise ValueError("--race-imgsz must be positive")
    if args.expected_identities_per_demographic <= 0:
        raise ValueError("--expected-identities-per-demographic must be positive")
    args.dataset_prefix = args.dataset_prefix.strip()
    if not args.dataset_prefix or any(
        character in args.dataset_prefix for character in "/\\"
    ):
        raise ValueError("--dataset-prefix must be a non-empty folder-safe name")

    selected = list(dict.fromkeys(args.datasets))
    specs: List[DatasetSpec] = []
    if "delta28" in selected:
        specs.append(
            DatasetSpec(
                f"{args.dataset_prefix}_C_race_black_svm_c3_delta28",
                args.original_root.expanduser().resolve(),
                args.delta28_root.expanduser().resolve(),
                args.expected_identities_per_demographic,
            )
        )
    if "delta32" in selected:
        specs.append(
            DatasetSpec(
                f"{args.dataset_prefix}_C_race_black_svm_c3_delta32",
                args.original_root.expanduser().resolve(),
                args.delta32_root.expanduser().resolve(),
                args.expected_identities_per_demographic,
            )
        )
    if "delta32_vpush4" in selected:
        specs.append(
            DatasetSpec(
                (
                    f"{args.dataset_prefix}_C_race_black_svm_c3_"
                    "delta32_vpush4"
                ),
                args.original_root.expanduser().resolve(),
                args.delta32_vpush4_root.expanduser().resolve(),
                args.expected_identities_per_demographic,
            )
        )

    print("[INFO] Validating exact original/edited structure and path parity...", flush=True)
    all_pairs: List[ImagePair] = []
    validation_datasets = []
    for spec in specs:
        pairs = build_pairs(spec)
        all_pairs.extend(pairs)
        validation_datasets.append(
            {
                "dataset": spec.name,
                "original_root": str(spec.original_root),
                "edited_root": str(spec.edited_root),
                "matched_pairs": len(pairs),
                "expected_identities_per_demographic": spec.expected_identities_per_demographic,
            }
        )
        print(f"[OK] {spec.name}: {len(pairs):,} matched JPG pairs", flush=True)
    if args.validate_only:
        print(json.dumps({"status": "PASS", "datasets": validation_datasets}, indent=2))
        return 0

    race_model_path = args.race_model.resolve()
    gender_model_path = args.gender_model.resolve()
    if not race_model_path.is_file():
        raise FileNotFoundError(f"race model not found: {race_model_path}")
    if not gender_model_path.is_file():
        raise FileNotFoundError(f"gender model not found: {gender_model_path}")
    output_dir = args.output_dir.resolve()
    existing_reports = [output_dir / name for name in REPORT_FILENAMES if (output_dir / name).exists()]
    if existing_reports and not args.overwrite:
        raise FileExistsError(
            "Output reports already exist; use --overwrite to replace them atomically: "
            + ", ".join(str(path) for path in existing_reports)
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    torch_device, yolo_device = resolve_devices(args.device)
    print(f"[INFO] Torch device: {torch_device}", flush=True)
    print(f"[INFO] Race model: {race_model_path}", flush=True)
    print(f"[INFO] Gender model: {gender_model_path}", flush=True)
    race_model = YOLO(str(race_model_path))
    gender_model = load_fairface_gender_model(gender_model_path, torch_device)

    started = utc_now()
    rows = evaluate_pairs(
        all_pairs,
        race_model,
        gender_model,
        torch_device,
        yolo_device,
        args.batch,
        args.race_imgsz,
    )
    demographic_rows, dataset_rows, paper_rows = summarize(rows, specs)

    demographic_fields = list(demographic_rows[0].keys())
    dataset_fields = list(dataset_rows[0].keys())
    paper_fields = [
        "dataset", "method", "metric", "AF", "AM", "BF", "BM",
        "IF", "IM", "WF", "WM", "Overall_macro", "Micro_overall",
        "Coverage_percent",
    ]
    failures = [row for row in rows if row["status"] != "ok"]

    write_csv_atomic(output_dir / REPORT_FILENAMES[0], rows, PAIR_FIELDS)
    write_csv_atomic(output_dir / REPORT_FILENAMES[1], demographic_rows, demographic_fields)
    write_csv_atomic(output_dir / REPORT_FILENAMES[2], dataset_rows, dataset_fields)
    write_csv_atomic(output_dir / REPORT_FILENAMES[3], paper_rows, paper_fields)
    write_csv_atomic(output_dir / REPORT_FILENAMES[4], failures, PAIR_FIELDS)
    summary_text = make_text_summary(
        demographic_rows,
        dataset_rows,
        args.dataset_prefix.upper(),
    )
    write_text_atomic(output_dir / REPORT_FILENAMES[5], summary_text)

    metadata = {
        "status": "COMPLETED_WITH_PARTIAL_OR_FAILED_PREDICTIONS" if failures else "PASS",
        "started_utc": started,
        "completed_utc": utc_now(),
        "definitions": {
            "primary_race": "YOLO(edited image) == YOLO(original image)",
            "primary_gender": "FairFace(edited image) == FairFace(original image)",
            "primary_joint": "primary race AND primary gender",
            "source_label_race": "YOLO(edited image) == race encoded by source folder",
            "source_label_gender": "FairFace(edited image) == gender encoded by source folder",
            "denominator": "metric-specific valid matched original/edited image pairs",
            "confidence_threshold": None,
        },
        "datasets": validation_datasets,
        "race_model": {
            "path": str(race_model_path),
            "sha256": sha256_file(race_model_path),
            "image_size": args.race_imgsz,
            "taxonomy": ["Asian", "Black/African", "Indian", "White/Caucasian"],
        },
        "gender_model": {
            "path": str(gender_model_path),
            "sha256": sha256_file(gender_model_path),
            "architecture": "ResNet34, FairFace 18-output checkpoint, logits 7:9",
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "ultralytics": ultralytics.__version__,
            "pillow": getattr(Image, "__version__", "unknown"),
        },
        "device": str(torch_device),
        "batch": args.batch,
        "rows": len(rows),
        "non_ok_rows": len(failures),
        "outputs": {name: str(output_dir / name) for name in REPORT_FILENAMES[:-1]},
    }
    write_text_atomic(
        output_dir / REPORT_FILENAMES[6],
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )

    print("\n" + summary_text, flush=True)
    print(f"[DONE] Reports: {output_dir}", flush=True)
    print(f"[DONE] Non-OK rows: {len(failures):,}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"[ERROR] {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise
