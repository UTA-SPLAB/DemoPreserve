#!/usr/bin/env python3
import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NUM_CLASSES = 1200


def trailing_slash(path):
    return str(path.resolve()) + os.sep


def numeric_jpgs(directory):
    if not directory.is_dir():
        return []
    files = [
        p for p in directory.iterdir()
        if p.is_file() and p.suffix == ".jpg"
    ]
    return sorted(files, key=lambda p: int(p.stem))


def run_command(command, cwd):
    print("[RUN]", " ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd), check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ciagan-root", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--work-root", required=True, type=Path)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ciagan_root = args.ciagan_root.resolve()
    ciagan_source = ciagan_root / "source"
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    work_root = args.work_root.resolve()

    model_path = args.model.resolve()
    if model_path.suffix != ".pth":
        model_path = Path(str(model_path) + ".pth")
    model_base = model_path.with_suffix("")

    required = [
        ciagan_source / "process_data.py",
        ciagan_source / "test.py",
        ciagan_source / "shape_predictor_68_face_landmarks.dat",
        model_path,
        source_root,
    ]

    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit(
            "[ERROR] Missing required paths:\n  " + "\n  ".join(missing)
        )

    if work_root.exists() and any(work_root.iterdir()):
        raise SystemExit(
            f"[ERROR] Work directory must be new or empty: {work_root}"
        )

    raw_root = work_root / "raw"
    prepared_root = work_root / "prepared"
    flat_output = work_root / "flat_output"

    raw_root.mkdir(parents=True)
    prepared_root.mkdir()
    flat_output.mkdir()
    output_root.mkdir(parents=True, exist_ok=True)

    # Expected structure:
    # source_root / demographic / identity / image.jpg
    identities = []

    for demographic in sorted(
        [p for p in source_root.iterdir() if p.is_dir()],
        key=lambda p: p.name
    ):
        for subject in sorted(
            [p for p in demographic.iterdir() if p.is_dir()],
            key=lambda p: p.name
        ):
            images = sorted(
                [
                    p for p in subject.rglob("*")
                    if p.is_file() and p.suffix.lower() in EXTS
                ],
                key=lambda p: p.relative_to(subject).as_posix()
            )

            if images:
                identities.append((subject, images))

    if not identities:
        raise SystemExit(
            f"[ERROR] No demographic/identity images found under {source_root}"
        )

    manifest = {}
    rows = []

    # CIAGAN requires numeric identity folders and numeric JPG filenames.
    for identity_index, (subject, images) in enumerate(identities):
        staged_identity = raw_root / str(identity_index)
        staged_identity.mkdir()

        identity_relative = subject.relative_to(source_root).as_posix()
        target_label = (identity_index + 1) % NUM_CLASSES

        for image_index, source_path in enumerate(images):
            staged_name = f"{image_index:06d}.jpg"
            staged_path = staged_identity / staged_name

            with Image.open(source_path) as image:
                image.convert("RGB").save(
                    staged_path,
                    "JPEG",
                    quality=args.jpeg_quality,
                    subsampling=0
                )

            staged_key = f"{identity_index}/{staged_name}"
            output_relative = (
                source_path.relative_to(source_root)
                .with_suffix(".jpg")
                .as_posix()
            )

            row = {
                "source_relative_path":
                    source_path.relative_to(source_root).as_posix(),
                "output_relative_path": output_relative,
                "identity_relative_path": identity_relative,
                "identity_index": identity_index,
                "target_label": target_label,
                "staged_key": staged_key,
                "status": "staged",
            }

            manifest[staged_key] = row
            rows.append(row)

    print(
        f"[INFO] identities={len(identities)} images={len(rows)}",
        flush=True
    )

    # Generate landmark, mask and cropped-image trees.
    run_command(
        [
            sys.executable,
            "process_data.py",
            "--input", trailing_slash(raw_root),
            "--output", trailing_slash(prepared_root),
            "--dlib", trailing_slash(ciagan_source),
        ],
        ciagan_source
    )

    # Reconstruct the exact ordering used by util_data.ImageDataset.
    accepted_keys = []

    for identity_index in range(len(identities)):
        landmark_directory = (
            prepared_root / "lndm" / str(identity_index)
        )

        for landmark_path in numeric_jpgs(landmark_directory):
            staged_key = f"{identity_index}/{landmark_path.name}"

            if staged_key not in manifest:
                raise RuntimeError(
                    f"Unexpected processed sample: {staged_key}"
                )

            for tree in ("clr", "msk"):
                matching_file = (
                    prepared_root
                    / tree
                    / str(identity_index)
                    / landmark_path.name
                )

                if not matching_file.is_file():
                    raise RuntimeError(
                        f"Missing corresponding {tree} file: "
                        f"{matching_file}"
                    )

            accepted_keys.append(staged_key)

    accepted_set = set(accepted_keys)

    for key, row in manifest.items():
        if key not in accepted_set:
            row["status"] = "landmark_detection_failed"

    if not accepted_keys:
        raise SystemExit(
            "[ERROR] CIAGAN preprocessing detected no faces"
        )

    # Official test.py uses:
    # target = (identity_index + 1) % 1200
    run_command(
        [
            sys.executable,
            "test.py",
            "--model", str(model_base),
            "--data", trailing_slash(prepared_root),
            "--ids", str(len(identities)),
            "--out", str(flat_output),
        ],
        ciagan_source
    )

    generated = numeric_jpgs(flat_output)

    if len(generated) != len(accepted_keys):
        raise RuntimeError(
            "Generated/processed count mismatch: "
            f"{len(generated)} != {len(accepted_keys)}"
        )

    saved = 0
    existing = 0

    for generated_path, staged_key in zip(
        generated, accepted_keys
    ):
        row = manifest[staged_key]
        destination = (
            output_root / str(row["output_relative_path"])
        )
        destination.parent.mkdir(parents=True, exist_ok=True)

        if destination.exists() and not args.overwrite:
            row["status"] = "already_exists"
            existing += 1
            continue

        with Image.open(generated_path) as image:
            image.convert("RGB").save(
                destination,
                "JPEG",
                quality=args.jpeg_quality,
                subsampling=0
            )

        row["status"] = "saved"
        saved += 1

    audit_path = output_root / "ciagan_manifest.csv"

    with audit_path.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    failed = sum(
        row["status"] == "landmark_detection_failed"
        for row in rows
    )

    print(
        f"[DONE] saved={saved} existing={existing} "
        f"landmark_failed={failed}",
        flush=True
    )
    print(f"[DONE] output={output_root}", flush=True)
    print(f"[DONE] audit={audit_path}", flush=True)
    print("[INFO] Outputs are native 128x128 CIAGAN JPGs.", flush=True)


if __name__ == "__main__":
    main()