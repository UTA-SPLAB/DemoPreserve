#!/usr/bin/env python3
"""Keep BFW pairs whose two halves preserve both race and gender.

For every image under INPUT_ROOT/BFW_Pairs, this script:
  1. Splits the pair image into its left and right halves.
  2. Predicts race for both halves with the supplied YOLO classifier.
  3. Predicts gender for both halves with the supplied FairFace checkpoint.
  4. Keeps the item only when both halves agree with one another and both match
     the race and gender encoded by the top-level demographic folder.
  5. Copies the corresponding artifacts from BFW, BFW_aligned, BFW_Pairs,
     BFW_reconstruct, and BFW_W into OUTPUT_ROOT with the same hierarchy.

All copied image artifacts are encoded as .jpg. W vectors remain .npy.
"""

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
IMAGE_SUBDIRS = ("BFW", "BFW_aligned", "BFW_Pairs", "BFW_reconstruct")
LATENT_SUBDIR = "BFW_W"
FAIRFACE_GENDERS = ("Male", "Female")


def natural_key(value):
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", str(value))
    ]


def demographic_labels(folder_name: str):
    """Return expected (race, gender) from names such as asian_females."""
    normalized = re.sub(r"[^a-z]+", "_", folder_name.casefold()).strip("_")

    race = None
    for candidate in ("Asian", "Black", "Indian", "White"):
        if candidate.casefold() in normalized:
            race = candidate
            break

    # Test female first because the text "female" contains "male".
    if "female" in normalized:
        gender = "Female"
    elif "male" in normalized:
        gender = "Male"
    else:
        gender = None

    if race is None or gender is None:
        raise ValueError(
            f"Cannot infer race and gender from demographic folder: {folder_name}"
        )
    return race, gender


def normalize_race(label):
    """Normalize YOLO class labels to the four BFW race names."""
    normalized = re.sub(r"[^a-z]+", "", str(label).casefold())
    # RFW commonly names these classes African and Caucasian, whereas BFW
    # demographic folders use Black and White.
    if "african" in normalized:
        return "Black"
    if "caucasian" in normalized:
        return "White"
    for candidate in ("Asian", "Black", "Indian", "White"):
        if candidate.casefold() in normalized:
            return candidate
    return "Unknown"


def resolve_devices(requested: str):
    """Return (torch_device, ultralytics_device)."""
    requested = str(requested).strip()
    if requested.isdigit():
        if torch.cuda.is_available():
            return torch.device(f"cuda:{requested}"), requested
        return torch.device("cpu"), "cpu"

    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA is unavailable; using CPU.", file=sys.stderr, flush=True)
        return torch.device("cpu"), "cpu"

    torch_device = torch.device(requested)
    return torch_device, requested


def load_fairface_gender_model(checkpoint_path: Path, device: torch.device):
    """Load the standard 18-output FairFace ResNet34 checkpoint."""
    try:
        model = models.resnet34(weights=None)
    except TypeError:  # Compatibility with older torchvision releases.
        model = models.resnet34(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 18)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            f"Unsupported FairFace checkpoint structure: {checkpoint_path}"
        )

    state_dict = {}
    for key, value in checkpoint.items():
        clean_key = key[7:] if key.startswith("module.") else key
        state_dict[clean_key] = value

    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model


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
def predict_genders(model, images, device):
    batch = torch.stack([FAIRFACE_TRANSFORM(image) for image in images]).to(device)
    logits = model(batch)
    if logits.ndim != 2 or logits.shape[1] < 9:
        raise RuntimeError(
            f"Expected at least 9 FairFace outputs, received shape {tuple(logits.shape)}"
        )

    gender_probs = torch.softmax(logits[:, 7:9], dim=1)
    confidences, indices = gender_probs.max(dim=1)
    return [
        (FAIRFACE_GENDERS[int(index)], float(confidence))
        for index, confidence in zip(indices.cpu(), confidences.cpu())
    ]


def predict_races(model, images, device, batch_size: int, image_size: int):
    results = model.predict(
        source=images,
        device=device,
        batch=batch_size,
        imgsz=image_size,
        verbose=False,
    )
    predictions = []
    for result in results:
        if result.probs is None:
            predictions.append(("Unknown", 0.0))
            continue

        class_index = int(result.probs.top1)
        raw_label = result.names[class_index]
        confidence = float(result.probs.top1conf.item())
        predictions.append((normalize_race(raw_label), confidence))
    return predictions


def split_pair(pair_path: Path):
    with Image.open(pair_path) as opened:
        image = opened.convert("RGB")
        width, height = image.size
        if width < 2 or height < 1:
            raise ValueError(f"Invalid pair dimensions {image.size}: {pair_path}")
        midpoint = width // 2
        left = image.crop((0, 0, midpoint, height))
        right = image.crop((midpoint, 0, width, height))
    return left, right


def find_image(root: Path, relative_jpg: Path):
    exact = root / relative_jpg
    if exact.is_file():
        return exact

    stem_path = exact.with_suffix("")
    for extension in IMAGE_EXTENSIONS:
        candidate = Path(f"{stem_path}{extension}")
        if candidate.is_file():
            return candidate
    return None


def save_as_jpg(source: Path, destination: Path, quality: int):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as opened:
        opened.convert("RGB").save(
            destination,
            format="JPEG",
            quality=quality,
            subsampling=0,
        )


def copy_corresponding_artifacts(
    input_root: Path,
    output_root: Path,
    relative_path: Path,
    jpeg_quality: int,
):
    """Copy all image versions plus the matching W vector for one accepted pair."""
    output_relative = relative_path.with_suffix(".jpg")

    for subdir in IMAGE_SUBDIRS:
        source = find_image(input_root / subdir, relative_path)
        if source is None:
            raise FileNotFoundError(
                f"Missing corresponding image in {subdir}: {relative_path}"
            )
        save_as_jpg(source, output_root / subdir / output_relative, jpeg_quality)

    latent_source = input_root / LATENT_SUBDIR / relative_path.with_suffix(".npy")
    if not latent_source.is_file():
        raise FileNotFoundError(f"Missing corresponding latent vector: {latent_source}")
    latent_destination = output_root / LATENT_SUBDIR / relative_path.with_suffix(".npy")
    latent_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(latent_source, latent_destination)


def rejection_reason(expected_race, expected_gender, left_race, right_race,
                     left_gender, right_gender):
    reasons = []
    if left_race != right_race:
        reasons.append("race_halves_disagree")
    if left_gender != right_gender:
        reasons.append("gender_halves_disagree")
    if left_race != expected_race or right_race != expected_race:
        reasons.append("race_mismatches_folder")
    if left_gender != expected_gender or right_gender != expected_gender:
        reasons.append("gender_mismatches_folder")
    return ";".join(reasons)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Filter BFW pairs where race and gender agree across both halves and "
            "match the demographic folder."
        )
    )
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--race-model", type=Path, required=True)
    parser.add_argument("--gender-model", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--race-imgsz", type=int, default=224)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    return parser.parse_args()


def main():
    args = parse_args()
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    race_model_path = args.race_model.resolve()
    gender_model_path = args.gender_model.resolve()

    if args.batch < 1:
        raise SystemExit("[ERROR] --batch must be at least 1")
    if not 1 <= args.jpeg_quality <= 100:
        raise SystemExit("[ERROR] --jpeg-quality must be between 1 and 100")
    if not input_root.is_dir():
        raise SystemExit(f"[ERROR] input root not found: {input_root}")
    if input_root == output_root:
        raise SystemExit("[ERROR] input and output roots must be different")
    if not race_model_path.is_file():
        raise SystemExit(f"[ERROR] race model not found: {race_model_path}")
    if not gender_model_path.is_file():
        raise SystemExit(f"[ERROR] gender model not found: {gender_model_path}")

    pairs_root = input_root / "BFW_Pairs"
    if not pairs_root.is_dir():
        raise SystemExit(f"[ERROR] pair folder not found: {pairs_root}")

    pair_paths = sorted(
        (
            path
            for path in pairs_root.rglob("*")
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
        ),
        key=lambda path: natural_key(path.relative_to(pairs_root).as_posix()),
    )
    if not pair_paths:
        raise SystemExit(f"[ERROR] no pair images found under: {pairs_root}")

    torch_device, yolo_device = resolve_devices(args.device)
    print(f"[INFO] Input: {input_root}", flush=True)
    print(f"[INFO] Output: {output_root}", flush=True)
    print(f"[INFO] Pairs: {len(pair_paths)}", flush=True)
    print(f"[INFO] Device: {torch_device}", flush=True)
    print(f"[INFO] Race model: {race_model_path}", flush=True)
    print(f"[INFO] Gender model: {gender_model_path}", flush=True)

    race_model = YOLO(str(race_model_path))
    gender_model = load_fairface_gender_model(gender_model_path, torch_device)

    manifest_rows = []
    accepted_count = 0
    rejected_count = 0
    unreadable_count = 0

    for start in tqdm(range(0, len(pair_paths), args.batch), desc="Filtering pairs"):
        batch_paths = pair_paths[start:start + args.batch]
        valid_paths = []
        left_images = []
        right_images = []

        for pair_path in batch_paths:
            relative_path = pair_path.relative_to(pairs_root)
            try:
                left, right = split_pair(pair_path)
                demographic_labels(relative_path.parts[0])
            except Exception as error:
                unreadable_count += 1
                rejected_count += 1
                manifest_rows.append(
                    {
                        "relative_path": relative_path.as_posix(),
                        "expected_race": "",
                        "expected_gender": "",
                        "left_race": "",
                        "left_race_conf": "",
                        "right_race": "",
                        "right_race_conf": "",
                        "left_gender": "",
                        "left_gender_conf": "",
                        "right_gender": "",
                        "right_gender_conf": "",
                        "accepted": 0,
                        "reason": f"input_error:{error}",
                    }
                )
                continue

            valid_paths.append(pair_path)
            left_images.append(left)
            right_images.append(right)

        if not valid_paths:
            continue

        all_images = left_images + right_images
        race_predictions = predict_races(
            race_model,
            all_images,
            yolo_device,
            batch_size=args.batch * 2,
            image_size=args.race_imgsz,
        )
        gender_predictions = predict_genders(gender_model, all_images, torch_device)

        count = len(valid_paths)
        left_races = race_predictions[:count]
        right_races = race_predictions[count:]
        left_genders = gender_predictions[:count]
        right_genders = gender_predictions[count:]

        for pair_path, left_race_result, right_race_result, left_gender_result, right_gender_result in zip(
            valid_paths, left_races, right_races, left_genders, right_genders
        ):
            relative_path = pair_path.relative_to(pairs_root)
            expected_race, expected_gender = demographic_labels(relative_path.parts[0])
            left_race, left_race_conf = left_race_result
            right_race, right_race_conf = right_race_result
            left_gender, left_gender_conf = left_gender_result
            right_gender, right_gender_conf = right_gender_result

            reason = rejection_reason(
                expected_race,
                expected_gender,
                left_race,
                right_race,
                left_gender,
                right_gender,
            )
            accepted = not reason

            if accepted:
                copy_corresponding_artifacts(
                    input_root,
                    output_root,
                    relative_path,
                    args.jpeg_quality,
                )
                accepted_count += 1
            else:
                rejected_count += 1

            manifest_rows.append(
                {
                    "relative_path": relative_path.as_posix(),
                    "expected_race": expected_race,
                    "expected_gender": expected_gender,
                    "left_race": left_race,
                    "left_race_conf": f"{left_race_conf:.6f}",
                    "right_race": right_race,
                    "right_race_conf": f"{right_race_conf:.6f}",
                    "left_gender": left_gender,
                    "left_gender_conf": f"{left_gender_conf:.6f}",
                    "right_gender": right_gender,
                    "right_gender_conf": f"{right_gender_conf:.6f}",
                    "accepted": int(accepted),
                    "reason": reason,
                }
            )

    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "demographic_filter_manifest.csv"
    fieldnames = [
        "relative_path",
        "expected_race",
        "expected_gender",
        "left_race",
        "left_race_conf",
        "right_race",
        "right_race_conf",
        "left_gender",
        "left_gender_conf",
        "right_gender",
        "right_gender_conf",
        "accepted",
        "reason",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"[DONE] Evaluated: {len(pair_paths)}", flush=True)
    print(f"[DONE] Accepted and copied: {accepted_count}", flush=True)
    print(f"[DONE] Rejected: {rejected_count}", flush=True)
    print(f"[DONE] Input/demographic errors: {unreadable_count}", flush=True)
    print(f"[DONE] Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
