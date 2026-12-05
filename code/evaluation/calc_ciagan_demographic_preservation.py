#!/usr/bin/env python3

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
}

DEMOS = {
    "asianfemales": ("AF", "Asian Females", "Asian", "Female"),
    "asianmales": ("AM", "Asian Males", "Asian", "Male"),
    "blackfemales": ("BF", "Black Females", "Black", "Female"),
    "blackmales": ("BM", "Black Males", "Black", "Male"),
    "indianfemales": ("IF", "Indian Females", "Indian", "Female"),
    "indianmales": ("IM", "Indian Males", "Indian", "Male"),
    "whitefemales": ("WF", "White Females", "White", "Female"),
    "whitemales": ("WM", "White Males", "White", "Male"),
}

ORDER = ["AF", "AM", "BF", "BM", "IF", "IM", "WF", "WM"]
BY_CODE = {value[0]: value for value in DEMOS.values()}

METRICS = [
    ("paired_race", "paired_race_valid", "paired_race_agreement"),
    ("paired_gender", "paired_gender_valid", "paired_gender_agreement"),
    ("paired_joint", "paired_joint_valid", "paired_joint_agreement"),
    ("source_race", "source_race_valid", "source_race_preserved"),
    ("source_gender", "source_gender_valid", "source_gender_preserved"),
    (
        "original_folder_race",
        "original_folder_race_valid",
        "original_folder_race_preserved",
    ),
    (
        "original_folder_gender",
        "original_folder_gender_valid",
        "original_folder_gender_preserved",
    ),
]


def token(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def demographic(folder):
    return DEMOS.get(token(folder))


def canonical_race(label):
    value = token(label)

    if "asian" in value and "southasian" not in value:
        return "Asian"
    if "black" in value or "afric" in value:
        return "Black"
    if "indian" in value or "southasian" in value:
        return "Indian"
    if "white" in value or "caucas" in value:
        return "White"

    return None


def images(root):
    return sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS
        ),
        key=lambda path: path.as_posix(),
    )


def percentage(successes, denominator):
    if denominator == 0:
        return ""
    return round(100.0 * successes / denominator, 4)


def macro(values):
    values = [
        float(value)
        for value in values
        if value != "" and value is not None
    ]

    # Do not report a misleading macro if an entire demographic
    # has no valid classifier predictions.
    if len(values) != 8:
        return ""

    return round(sum(values) / len(values), 4)


def write_csv(path, rows, initial_fields):
    fields = list(initial_fields)

    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")

    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)

    os.replace(temporary, path)


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def inventory(spec):
    original_root = spec["original"]
    ciagan_root = spec["ciagan"]

    if not original_root.is_dir():
        raise FileNotFoundError(
            f"Original root not found: {original_root}"
        )

    if not ciagan_root.is_dir():
        raise FileNotFoundError(
            f"CIAGAN root not found: {ciagan_root}"
        )

    original = {
        path.relative_to(original_root).as_posix(): path
        for path in images(original_root)
    }

    ciagan = {
        path.relative_to(ciagan_root).as_posix(): path
        for path in images(ciagan_root)
    }

    common = sorted(set(original) & set(ciagan))
    missing = sorted(set(original) - set(ciagan))
    unexpected = sorted(set(ciagan) - set(original))

    identities = {code: set() for code in ORDER}
    original_counts = Counter()
    matched_counts = Counter()
    identity_image_counts = Counter()
    invalid_paths = []

    for relative in sorted(original):
        parts = Path(relative).parts
        demo = demographic(parts[0]) if parts else None

        if demo is None or len(parts) < 3:
            invalid_paths.append(relative)
            continue

        code = demo[0]
        identity = parts[1]

        identities[code].add(identity)
        original_counts[code] += 1
        identity_image_counts[(code, identity)] += 1

    for relative in common:
        parts = Path(relative).parts
        demo = demographic(parts[0]) if parts else None

        if demo is not None:
            matched_counts[demo[0]] += 1

    per_demo = {}

    for code in ORDER:
        details = BY_CODE[code]

        wrong_identity_counts = {
            identity: count
            for (demo_code, identity), count
            in identity_image_counts.items()
            if demo_code == code and count != 2
        }

        per_demo[code] = {
            "demographic": details[1],
            "expected_race": details[2],
            "expected_gender": details[3],
            "identities": len(identities[code]),
            "original_images": original_counts[code],
            "matched_images": matched_counts[code],
            "missing_ciagan": (
                original_counts[code] - matched_counts[code]
            ),
            "path_coverage_percent": percentage(
                matched_counts[code],
                original_counts[code],
            ),
            "identities_not_having_two_images":
                wrong_identity_counts,
        }

    summary = {
        "dataset": spec["name"],
        "original_root": str(original_root),
        "ciagan_root": str(ciagan_root),
        "expected_identities_per_demographic": spec["expected"],
        "original_images": len(original),
        "ciagan_images": len(ciagan),
        "matched_paths": len(common),
        "missing_ciagan": len(missing),
        "unexpected_ciagan": len(unexpected),
        "path_coverage_percent": percentage(
            len(common), len(original)
        ),
        "invalid_source_paths": invalid_paths,
        "missing_ciagan_paths": missing,
        "unexpected_ciagan_paths": unexpected,
        "per_demographic": per_demo,
    }

    records = []
    pairs = []

    for relative in common:
        parts = Path(relative).parts
        demo = demographic(parts[0]) if parts else None

        if demo is None or len(parts) < 3:
            continue

        code, name, expected_race, expected_gender = demo
        identity = parts[1]

        shared = {
            "dataset": spec["name"],
            "relative_path": relative,
            "demographic_code": code,
            "demographic": name,
            "identity": identity,
            "expected_race": expected_race,
            "expected_gender": expected_gender,
        }

        original_key = (
            f"{spec['name']}|original|{relative}"
        )
        ciagan_key = (
            f"{spec['name']}|ciagan|{relative}"
        )

        records.append({
            **shared,
            "key": original_key,
            "role": "original",
            "absolute_path": str(original[relative]),
        })

        records.append({
            **shared,
            "key": ciagan_key,
            "role": "ciagan",
            "absolute_path": str(ciagan[relative]),
        })

        pairs.append({
            **shared,
            "original_key": original_key,
            "ciagan_key": ciagan_key,
            "original_path": str(original[relative]),
            "ciagan_path": str(ciagan[relative]),
        })

    return records, pairs, summary


def class_name(names, class_id):
    if isinstance(names, dict):
        return names.get(
            class_id,
            names.get(str(class_id), str(class_id)),
        )

    if isinstance(names, (list, tuple)):
        return names[class_id]

    return str(class_id)


def interpret_yolo(result, fallback_names):
    names = getattr(result, "names", None) or fallback_names
    probabilities = getattr(result, "probs", None)

    if probabilities is None:
        raise RuntimeError(
            "Race model did not return classification probabilities"
        )

    class_id = int(probabilities.top1)
    confidence = float(
        probabilities.top1conf.detach().cpu().item()
    )

    raw_label = str(class_name(names, class_id))
    race = canonical_race(raw_label)

    if race is None:
        raise RuntimeError(
            f"Unrecognized race class: {raw_label!r}"
        )

    return race, raw_label, class_id, confidence


def prediction_row(record):
    return {
        **record,
        "race_prediction": "",
        "race_raw_label": "",
        "race_class_id": "",
        "race_confidence": "",
        "race_error": "",
        "gender_prediction": "",
        "gender_class_id": "",
        "gender_confidence": "",
        "gender_error": "",
    }


def predict_race(
    records,
    predictions,
    model_path,
    device,
    image_size,
    batch_size,
):
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    print(
        f"[INFO] Race model classes: {model.names}",
        flush=True,
    )

    def run(chunk, allow_fallback=True):
        paths = [
            record["absolute_path"]
            for record in chunk
        ]

        try:
            results = list(model.predict(
                source=paths,
                device=device,
                imgsz=image_size,
                batch=min(batch_size, len(paths)),
                verbose=False,
                save=False,
            ))

            if len(results) != len(chunk):
                raise RuntimeError(
                    f"YOLO returned {len(results)} results for "
                    f"{len(chunk)} images"
                )

            for record, result in zip(chunk, results):
                try:
                    race, raw, class_id, confidence = (
                        interpret_yolo(result, model.names)
                    )

                    predictions[record["key"]].update({
                        "race_prediction": race,
                        "race_raw_label": raw,
                        "race_class_id": class_id,
                        "race_confidence": confidence,
                    })

                except Exception as error:
                    predictions[
                        record["key"]
                    ]["race_error"] = (
                        f"{type(error).__name__}: {error}"
                    )

        except Exception as error:
            if allow_fallback and len(chunk) > 1:
                print(
                    "[WARN] Race batch failed; retrying "
                    f"one image at a time: {error}",
                    flush=True,
                )

                for record in chunk:
                    run([record], allow_fallback=False)

            else:
                for record in chunk:
                    predictions[
                        record["key"]
                    ]["race_error"] = (
                        f"{type(error).__name__}: {error}"
                    )

    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        run(chunk)

        completed = min(
            len(records),
            start + len(chunk),
        )

        if completed % 100 == 0 or completed == len(records):
            print(
                f"[RACE] {completed}/{len(records)}",
                flush=True,
            )

    names = model.names
    del model

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    return names


def torch_device(device_argument):
    import torch

    value = str(device_argument).strip().lower()

    if value == "cpu":
        return torch.device("cpu")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but PyTorch cannot access it"
        )

    if value.startswith("cuda:"):
        return torch.device(value)

    first_device = value.split(",")[0]
    return torch.device(f"cuda:{int(first_device)}")


def load_fairface(path, device):
    import torch
    import torch.nn as nn
    from torchvision import models

    try:
        model = models.resnet34(weights=None)
    except TypeError:
        model = models.resnet34(pretrained=False)

    model.fc = nn.Linear(model.fc.in_features, 18)

    try:
        state = torch.load(
            str(path),
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        state = torch.load(
            str(path),
            map_location="cpu",
        )

    if isinstance(state, dict):
        for key in (
            "state_dict",
            "model_state_dict",
            "model",
        ):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break

    cleaned = {}

    for key, value in state.items():
        if key.startswith("module."):
            key = key[7:]
        cleaned[key] = value

    model.load_state_dict(cleaned, strict=True)
    model.eval()
    model.to(device)

    return model


def predict_gender(
    records,
    predictions,
    model_path,
    device_argument,
    batch_size,
):
    import torch
    from PIL import Image, ImageFile
    from torchvision import transforms

    ImageFile.LOAD_TRUNCATED_IMAGES = True

    device = torch_device(device_argument)
    model = load_fairface(model_path, device)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    def run_batch(valid_records, tensors):
        inputs = torch.stack(tensors).to(device)

        with torch.no_grad():
            outputs = model(inputs)
            probabilities = torch.softmax(
                outputs[:, 7:9],
                dim=1,
            )
            confidences, indices = probabilities.max(dim=1)

        for record, index, confidence in zip(
            valid_records,
            indices.detach().cpu().tolist(),
            confidences.detach().cpu().tolist(),
        ):
            predictions[record["key"]].update({
                "gender_prediction": (
                    "Male"
                    if int(index) == 0
                    else "Female"
                ),
                "gender_class_id": int(index),
                "gender_confidence": float(confidence),
            })

    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        valid_records = []
        tensors = []

        for record in chunk:
            try:
                with Image.open(
                    record["absolute_path"]
                ) as image:
                    tensor = transform(image.convert("RGB"))

                tensors.append(tensor)
                valid_records.append(record)

            except Exception as error:
                predictions[
                    record["key"]
                ]["gender_error"] = (
                    f"{type(error).__name__}: {error}"
                )

        if tensors:
            try:
                run_batch(valid_records, tensors)

            except Exception as batch_error:
                print(
                    "[WARN] Gender batch failed; retrying "
                    f"one image at a time: {batch_error}",
                    flush=True,
                )

                for record, tensor in zip(
                    valid_records,
                    tensors,
                ):
                    try:
                        run_batch([record], [tensor])
                    except Exception as error:
                        predictions[
                            record["key"]
                        ]["gender_error"] = (
                            f"{type(error).__name__}: {error}"
                        )

        completed = min(
            len(records),
            start + len(chunk),
        )

        if completed % 100 == 0 or completed == len(records):
            print(
                f"[GENDER] {completed}/{len(records)}",
                flush=True,
            )

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def make_pair_rows(pair_descriptors, predictions):
    output = []

    for pair in pair_descriptors:
        original = predictions[pair["original_key"]]
        ciagan = predictions[pair["ciagan_key"]]

        paired_race_valid = bool(
            original["race_prediction"]
            and ciagan["race_prediction"]
        )

        paired_gender_valid = bool(
            original["gender_prediction"]
            and ciagan["gender_prediction"]
        )

        paired_joint_valid = (
            paired_race_valid
            and paired_gender_valid
        )

        source_race_valid = bool(
            ciagan["race_prediction"]
        )

        source_gender_valid = bool(
            ciagan["gender_prediction"]
        )

        original_race_valid = bool(
            original["race_prediction"]
        )

        original_gender_valid = bool(
            original["gender_prediction"]
        )

        row = {
            **pair,

            "original_race":
                original["race_prediction"],
            "original_race_confidence":
                original["race_confidence"],
            "ciagan_race":
                ciagan["race_prediction"],
            "ciagan_race_confidence":
                ciagan["race_confidence"],

            "original_gender":
                original["gender_prediction"],
            "original_gender_confidence":
                original["gender_confidence"],
            "ciagan_gender":
                ciagan["gender_prediction"],
            "ciagan_gender_confidence":
                ciagan["gender_confidence"],

            "paired_race_valid":
                int(paired_race_valid),
            "paired_race_agreement": (
                int(
                    original["race_prediction"]
                    == ciagan["race_prediction"]
                )
                if paired_race_valid
                else ""
            ),

            "paired_gender_valid":
                int(paired_gender_valid),
            "paired_gender_agreement": (
                int(
                    original["gender_prediction"]
                    == ciagan["gender_prediction"]
                )
                if paired_gender_valid
                else ""
            ),

            "paired_joint_valid":
                int(paired_joint_valid),
            "paired_joint_agreement": (
                int(
                    original["race_prediction"]
                    == ciagan["race_prediction"]
                    and original["gender_prediction"]
                    == ciagan["gender_prediction"]
                )
                if paired_joint_valid
                else ""
            ),

            "source_race_valid":
                int(source_race_valid),
            "source_race_preserved": (
                int(
                    ciagan["race_prediction"]
                    == pair["expected_race"]
                )
                if source_race_valid
                else ""
            ),

            "source_gender_valid":
                int(source_gender_valid),
            "source_gender_preserved": (
                int(
                    ciagan["gender_prediction"]
                    == pair["expected_gender"]
                )
                if source_gender_valid
                else ""
            ),

            "original_folder_race_valid":
                int(original_race_valid),
            "original_folder_race_preserved": (
                int(
                    original["race_prediction"]
                    == pair["expected_race"]
                )
                if original_race_valid
                else ""
            ),

            "original_folder_gender_valid":
                int(original_gender_valid),
            "original_folder_gender_preserved": (
                int(
                    original["gender_prediction"]
                    == pair["expected_gender"]
                )
                if original_gender_valid
                else ""
            ),

            "original_race_error":
                original["race_error"],
            "ciagan_race_error":
                ciagan["race_error"],
            "original_gender_error":
                original["gender_error"],
            "ciagan_gender_error":
                ciagan["gender_error"],
        }

        output.append(row)

    return output


def metric(rows, valid_field, success_field):
    valid_rows = [
        row
        for row in rows
        if int(row[valid_field]) == 1
    ]

    successes = sum(
        int(row[success_field])
        for row in valid_rows
    )

    return (
        successes,
        len(valid_rows),
        percentage(successes, len(valid_rows)),
    )


def summarize(pair_rows, inventories):
    inventory_map = {
        item["dataset"]: item
        for item in inventories
    }

    per_demographic = []
    dataset_summary = []
    metric_summary = []
    paper_table = []

    for dataset in sorted(inventory_map):
        dataset_pairs = [
            row
            for row in pair_rows
            if row["dataset"] == dataset
        ]

        inventory_data = inventory_map[dataset]
        dataset_demo_rows = []

        for code in ORDER:
            details = BY_CODE[code]

            rows = [
                row
                for row in dataset_pairs
                if row["demographic_code"] == code
            ]

            summary = {
                "dataset": dataset,
                "demographic_code": code,
                "demographic": details[1],
                "expected_race": details[2],
                "expected_gender": details[3],
                "source_identities":
                    inventory_data[
                        "per_demographic"
                    ][code]["identities"],
                "source_images":
                    inventory_data[
                        "per_demographic"
                    ][code]["original_images"],
                "matched_paths": len(rows),
                "missing_ciagan":
                    inventory_data[
                        "per_demographic"
                    ][code]["missing_ciagan"],
                "path_coverage_percent":
                    inventory_data[
                        "per_demographic"
                    ][code]["path_coverage_percent"],
            }

            for name, valid_field, success_field in METRICS:
                successes, valid, rate = metric(
                    rows,
                    valid_field,
                    success_field,
                )

                summary[f"{name}_successes"] = successes
                summary[f"{name}_valid"] = valid
                summary[f"{name}_rate_percent"] = rate
                summary[f"{name}_coverage_percent"] = (
                    percentage(valid, len(rows))
                )

            dataset_demo_rows.append(summary)
            per_demographic.append(summary)

        wide = {
            "dataset": dataset,
            "demographic_groups": 8,
            "source_identities": sum(
                row["source_identities"]
                for row in dataset_demo_rows
            ),
            "source_images":
                inventory_data["original_images"],
            "ciagan_images":
                inventory_data["ciagan_images"],
            "matched_paths":
                inventory_data["matched_paths"],
            "missing_ciagan":
                inventory_data["missing_ciagan"],
            "unexpected_ciagan":
                inventory_data["unexpected_ciagan"],
            "path_coverage_percent":
                inventory_data["path_coverage_percent"],
        }

        for name, valid_field, success_field in METRICS:
            successes, valid, micro_rate = metric(
                dataset_pairs,
                valid_field,
                success_field,
            )

            macro_rate = macro(
                row[f"{name}_rate_percent"]
                for row in dataset_demo_rows
            )

            classifier_coverage = percentage(
                valid,
                len(dataset_pairs),
            )

            wide[f"{name}_successes"] = successes
            wide[f"{name}_valid"] = valid
            wide[f"{name}_macro_percent"] = macro_rate
            wide[f"{name}_micro_percent"] = micro_rate
            wide[f"{name}_coverage_percent"] = (
                classifier_coverage
            )

            metric_summary.append({
                "dataset": dataset,
                "metric": name,
                "macro_percent": macro_rate,
                "micro_percent": micro_rate,
                "successes": successes,
                "valid": valid,
                "matched_paths": len(dataset_pairs),
                "classification_coverage_percent":
                    classifier_coverage,
                "path_coverage_percent":
                    inventory_data[
                        "path_coverage_percent"
                    ],
            })

        dataset_summary.append(wide)

        for row in dataset_demo_rows:
            paper_table.append({
                "dataset": dataset,
                "demographic_code":
                    row["demographic_code"],
                "demographic":
                    row["demographic"],
                "matched_paths":
                    row["matched_paths"],
                "path_coverage_percent":
                    row["path_coverage_percent"],
                "paired_race_percent":
                    row["paired_race_rate_percent"],
                "paired_gender_percent":
                    row["paired_gender_rate_percent"],
                "paired_joint_percent":
                    row["paired_joint_rate_percent"],
                "source_race_percent":
                    row["source_race_rate_percent"],
                "source_gender_percent":
                    row["source_gender_rate_percent"],
                "original_folder_race_percent":
                    row[
                        "original_folder_race_rate_percent"
                    ],
                "original_folder_gender_percent":
                    row[
                        "original_folder_gender_rate_percent"
                    ],
            })

        paper_table.append({
            "dataset": dataset,
            "demographic_code": "OVERALL_MACRO",
            "demographic": "Overall macro",
            "matched_paths":
                inventory_data["matched_paths"],
            "path_coverage_percent":
                inventory_data["path_coverage_percent"],
            "paired_race_percent":
                wide["paired_race_macro_percent"],
            "paired_gender_percent":
                wide["paired_gender_macro_percent"],
            "paired_joint_percent":
                wide["paired_joint_macro_percent"],
            "source_race_percent":
                wide["source_race_macro_percent"],
            "source_gender_percent":
                wide["source_gender_macro_percent"],
            "original_folder_race_percent":
                wide[
                    "original_folder_race_macro_percent"
                ],
            "original_folder_gender_percent":
                wide[
                    "original_folder_gender_macro_percent"
                ],
        })

        paper_table.append({
            "dataset": dataset,
            "demographic_code": "OVERALL_MICRO",
            "demographic": "Overall micro",
            "matched_paths":
                inventory_data["matched_paths"],
            "path_coverage_percent":
                inventory_data["path_coverage_percent"],
            "paired_race_percent":
                wide["paired_race_micro_percent"],
            "paired_gender_percent":
                wide["paired_gender_micro_percent"],
            "paired_joint_percent":
                wide["paired_joint_micro_percent"],
            "source_race_percent":
                wide["source_race_micro_percent"],
            "source_gender_percent":
                wide["source_gender_micro_percent"],
            "original_folder_race_percent":
                wide[
                    "original_folder_race_micro_percent"
                ],
            "original_folder_gender_percent":
                wide[
                    "original_folder_gender_micro_percent"
                ],
        })

    return (
        per_demographic,
        dataset_summary,
        metric_summary,
        paper_table,
    )


def confusion_rows(pair_rows):
    definitions = [
        ("paired_race", "original_race", "ciagan_race"),
        (
            "paired_gender",
            "original_gender",
            "ciagan_gender",
        ),
        ("source_race", "expected_race", "ciagan_race"),
        (
            "source_gender",
            "expected_gender",
            "ciagan_gender",
        ),
        (
            "original_folder_race",
            "expected_race",
            "original_race",
        ),
        (
            "original_folder_gender",
            "expected_gender",
            "original_gender",
        ),
    ]

    output = []

    datasets = sorted({
        row["dataset"]
        for row in pair_rows
    })

    for dataset in datasets:
        for code in ORDER:
            rows = [
                row
                for row in pair_rows
                if row["dataset"] == dataset
                and row["demographic_code"] == code
            ]

            for comparison, reference_field, prediction_field in (
                definitions
            ):
                counts = Counter(
                    (
                        row[reference_field],
                        row[prediction_field],
                    )
                    for row in rows
                    if row[reference_field]
                    and row[prediction_field]
                )

                total = sum(counts.values())

                for (
                    reference,
                    prediction,
                ), count in sorted(counts.items()):
                    output.append({
                        "dataset": dataset,
                        "demographic_code": code,
                        "demographic": BY_CODE[code][1],
                        "comparison": comparison,
                        "reference_label": reference,
                        "predicted_label": prediction,
                        "count": count,
                        "percent_of_valid": percentage(
                            count,
                            total,
                        ),
                    })

    return output


def summary_text(dataset_rows, demo_rows):
    lines = [
        "CIAGAN RACE AND GENDER PRESERVATION",
        "=" * 70,
        (
            "Paired agreement compares predictions for each "
            "original image and its CIAGAN version."
        ),
        (
            "Source-folder preservation compares CIAGAN "
            "predictions with the demographic folder labels."
        ),
        (
            "Original-folder agreement is reported as a "
            "classifier/source-label diagnostic."
        ),
        (
            "Classifier failures are excluded from agreement "
            "denominators and reported through coverage."
        ),
        "",
    ]

    for row in dataset_rows:
        lines.extend([
            row["dataset"],
            "-" * len(row["dataset"]),
            f"Original images: {row['source_images']}",
            f"CIAGAN images: {row['ciagan_images']}",
            f"Matched paths: {row['matched_paths']}",
            f"Missing CIAGAN paths: "
            f"{row['missing_ciagan']}",
            f"Unexpected CIAGAN paths: "
            f"{row['unexpected_ciagan']}",
            f"Path coverage: "
            f"{row['path_coverage_percent']}%",
            "",
            "Paired original-versus-CIAGAN agreement:",
            (
                "  Race: "
                f"macro={row['paired_race_macro_percent']}%, "
                f"micro={row['paired_race_micro_percent']}%, "
                f"coverage="
                f"{row['paired_race_coverage_percent']}%"
            ),
            (
                "  Gender: "
                f"macro={row['paired_gender_macro_percent']}%, "
                f"micro={row['paired_gender_micro_percent']}%, "
                f"coverage="
                f"{row['paired_gender_coverage_percent']}%"
            ),
            (
                "  Joint: "
                f"macro={row['paired_joint_macro_percent']}%, "
                f"micro={row['paired_joint_micro_percent']}%, "
                f"coverage="
                f"{row['paired_joint_coverage_percent']}%"
            ),
            "",
            "CIAGAN-versus-folder-label preservation:",
            (
                "  Race: "
                f"macro={row['source_race_macro_percent']}%, "
                f"micro={row['source_race_micro_percent']}%"
            ),
            (
                "  Gender: "
                f"macro={row['source_gender_macro_percent']}%, "
                f"micro={row['source_gender_micro_percent']}%"
            ),
            "",
            "Original-versus-folder-label diagnostic:",
            (
                "  Race: "
                f"macro="
                f"{row['original_folder_race_macro_percent']}%, "
                f"micro="
                f"{row['original_folder_race_micro_percent']}%"
            ),
            (
                "  Gender: "
                f"macro="
                f"{row['original_folder_gender_macro_percent']}%, "
                f"micro="
                f"{row['original_folder_gender_micro_percent']}%"
            ),
            "",
            (
                "Per demographic "
                "(paired race / paired gender / paired joint):"
            ),
        ])

        for demo in demo_rows:
            if demo["dataset"] != row["dataset"]:
                continue

            lines.append(
                f"  {demo['demographic_code']} "
                f"{demo['demographic']}: "
                f"{demo['paired_race_rate_percent']}% / "
                f"{demo['paired_gender_rate_percent']}% / "
                f"{demo['paired_joint_rate_percent']}% "
                f"(matched={demo['matched_paths']}, "
                f"path coverage="
                f"{demo['path_coverage_percent']}%)"
            )

        lines.append("")

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate race and gender preservation for "
            "CIAGAN outputs."
        )
    )

    parser.add_argument(
        "--bfw-original",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFWsubset_balanced_82x2_after_human/BFW"
        ),
    )

    parser.add_argument(
        "--bfw-ciagan",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFWsubset_balanced_82x2_after_human/"
            "BFW_CIAGAN"
        ),
    )

    parser.add_argument(
        "--subset100-original",
        type=Path,
        default=Path(
            "/home/sadegh/stylegan2-ada-pytorch/"
            "Subset100_data/Subset100"
        ),
    )

    parser.add_argument(
        "--subset100-ciagan",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "Subset100_CIAGAN"
        ),
    )

    parser.add_argument(
        "--race-model",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "yolo11l_rfw_4race2.pt"
        ),
    )

    parser.add_argument(
        "--gender-model",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "FairFace_gender/"
            "res34_fair_align_multi_7_20190809.pt"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "results_ciagan_demographic_preservation"
        ),
    )

    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--race-imgsz", type=int, default=224)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--strict-parity", action="store_true")
    parser.add_argument(
        "--strict-source-layout",
        action="store_true",
    )
    parser.add_argument(
        "--fail-on-prediction-error",
        action="store_true",
    )

    args = parser.parse_args()

    if args.batch < 1:
        parser.error("--batch must be at least 1")

    specs = [
        {
            "name": "BFW_CIAGAN",
            "original": args.bfw_original.resolve(),
            "ciagan": args.bfw_ciagan.resolve(),
            "expected": 82,
        },
        {
            "name": "Subset100_CIAGAN",
            "original": args.subset100_original.resolve(),
            "ciagan": args.subset100_ciagan.resolve(),
            "expected": 100,
        },
    ]

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []
    pair_descriptors = []
    inventories = []
    path_issues = []

    for spec in specs:
        (
            dataset_records,
            dataset_pairs,
            inventory_data,
        ) = inventory(spec)

        records.extend(dataset_records)
        pair_descriptors.extend(dataset_pairs)
        inventories.append(inventory_data)

        print(
            f"[INVENTORY] {spec['name']}: "
            f"original={inventory_data['original_images']}, "
            f"CIAGAN={inventory_data['ciagan_images']}, "
            f"matched={inventory_data['matched_paths']}, "
            f"missing={inventory_data['missing_ciagan']}, "
            f"unexpected="
            f"{inventory_data['unexpected_ciagan']}",
            flush=True,
        )

        for relative in (
            inventory_data["missing_ciagan_paths"]
        ):
            path_issues.append({
                "dataset": spec["name"],
                "issue": "missing_ciagan_output",
                "relative_path": relative,
            })

        for relative in (
            inventory_data["unexpected_ciagan_paths"]
        ):
            path_issues.append({
                "dataset": spec["name"],
                "issue": "unexpected_ciagan_output",
                "relative_path": relative,
            })

        for relative in (
            inventory_data["invalid_source_paths"]
        ):
            path_issues.append({
                "dataset": spec["name"],
                "issue": "invalid_source_path",
                "relative_path": relative,
            })

        if args.strict_parity and (
            inventory_data["missing_ciagan"]
            or inventory_data["unexpected_ciagan"]
        ):
            raise RuntimeError(
                f"{spec['name']} failed strict path parity"
            )

        if args.strict_source_layout:
            problems = []

            for code in ORDER:
                demo = inventory_data[
                    "per_demographic"
                ][code]

                expected_images = spec["expected"] * 2

                if demo["identities"] != spec["expected"]:
                    problems.append(
                        f"{code}: {demo['identities']} "
                        "identities"
                    )

                if demo["original_images"] != expected_images:
                    problems.append(
                        f"{code}: {demo['original_images']} "
                        "images"
                    )

                if demo[
                    "identities_not_having_two_images"
                ]:
                    problems.append(
                        f"{code}: identities without exactly "
                        "two images"
                    )

            if problems:
                raise RuntimeError(
                    f"{spec['name']} source-layout mismatch: "
                    + "; ".join(problems)
                )

    write_text(
        args.output_dir / "ciagan_inventory.json",
        json.dumps(inventories, indent=2) + "\n",
    )

    write_csv(
        args.output_dir / "ciagan_path_issues.csv",
        path_issues,
        ["dataset", "issue", "relative_path"],
    )

    if args.validate_only:
        print(
            f"[DONE] Inventory written to "
            f"{args.output_dir}",
            flush=True,
        )
        return

    if not args.race_model.is_file():
        raise FileNotFoundError(args.race_model)

    if not args.gender_model.is_file():
        raise FileNotFoundError(args.gender_model)

    predictions = {
        record["key"]: prediction_row(record)
        for record in records
    }

    race_names = predict_race(
        records=records,
        predictions=predictions,
        model_path=args.race_model.resolve(),
        device=args.device,
        image_size=args.race_imgsz,
        batch_size=args.batch,
    )

    predict_gender(
        records=records,
        predictions=predictions,
        model_path=args.gender_model.resolve(),
        device_argument=args.device,
        batch_size=args.batch,
    )

    image_rows = [
        predictions[record["key"]]
        for record in records
    ]

    pair_rows = make_pair_rows(
        pair_descriptors,
        predictions,
    )

    (
        demographic_rows,
        dataset_rows,
        metric_rows,
        paper_rows,
    ) = summarize(pair_rows, inventories)

    matrices = confusion_rows(pair_rows)

    failure_rows = [
        row
        for row in image_rows
        if row["race_error"]
        or row["gender_error"]
    ]

    write_csv(
        args.output_dir /
        "ciagan_image_predictions.csv",
        image_rows,
        [
            "dataset",
            "role",
            "relative_path",
            "absolute_path",
        ],
    )

    write_csv(
        args.output_dir /
        "ciagan_prediction_failures.csv",
        failure_rows,
        [
            "dataset",
            "role",
            "relative_path",
            "absolute_path",
        ],
    )

    write_csv(
        args.output_dir /
        "ciagan_pair_results.csv",
        pair_rows,
        [
            "dataset",
            "relative_path",
            "demographic_code",
        ],
    )

    write_csv(
        args.output_dir /
        "ciagan_preservation_by_demographic.csv",
        demographic_rows,
        [
            "dataset",
            "demographic_code",
            "demographic",
        ],
    )

    write_csv(
        args.output_dir /
        "ciagan_preservation_dataset_summary.csv",
        dataset_rows,
        ["dataset"],
    )

    write_csv(
        args.output_dir /
        "ciagan_preservation_metric_summary.csv",
        metric_rows,
        ["dataset", "metric"],
    )

    write_csv(
        args.output_dir /
        "ciagan_preservation_paper_table.csv",
        paper_rows,
        [
            "dataset",
            "demographic_code",
            "demographic",
        ],
    )

    write_csv(
        args.output_dir /
        "ciagan_confusion_matrices.csv",
        matrices,
        [
            "dataset",
            "demographic_code",
            "comparison",
            "reference_label",
            "predicted_label",
            "count",
            "percent_of_valid",
        ],
    )

    metadata = {
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "race": {
            "model_path":
                str(args.race_model.resolve()),
            "model_sha256":
                sha256(args.race_model),
            "framework":
                "Ultralytics YOLO classification",
            "class_names":
                race_names,
            "image_size":
                args.race_imgsz,
            "preprocessing":
                "YOLO model-native preprocessing",
            "confidence_threshold":
                None,
        },
        "gender": {
            "model_path":
                str(args.gender_model.resolve()),
            "model_sha256":
                sha256(args.gender_model),
            "architecture":
                "torchvision ResNet-34",
            "output_dimensions": 18,
            "gender_logit_slice": "7:9",
            "gender_labels": ["Male", "Female"],
            "resize": [224, 224],
            "normalization_mean":
                [0.485, 0.456, 0.406],
            "normalization_std":
                [0.229, 0.224, 0.225],
            "confidence_threshold": None,
            "additional_face_detector": None,
        },
        "pairing":
            "Exact relative-path match",
        "macro_definition":
            "Unweighted mean over all eight demographics",
        "micro_definition":
            "Pooled successes divided by pooled valid predictions",
        "failure_handling":
            (
                "Classifier failures are excluded from "
                "preservation denominators and reflected "
                "in classifier coverage. Missing CIAGAN "
                "images are reflected in path coverage."
            ),
    }

    write_text(
        args.output_dir /
        "ciagan_model_metadata.json",
        json.dumps(
            metadata,
            indent=2,
            default=str,
        ) + "\n",
    )

    text = summary_text(
        dataset_rows,
        demographic_rows,
    )

    write_text(
        args.output_dir /
        "ciagan_preservation_summary.txt",
        text,
    )

    print("\n" + text, flush=True)

    print(
        f"[DONE] Reports saved in: "
        f"{args.output_dir}",
        flush=True,
    )

    if (
        args.fail_on_prediction_error
        and failure_rows
    ):
        raise RuntimeError(
            f"{len(failure_rows)} images had "
            "classifier failures"
        )


if __name__ == "__main__":
    main()