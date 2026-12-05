#!/usr/bin/env python3
"""Obfuscate a recursive face dataset with the official DeepPrivacy2 model.

The DeepPrivacy2 model is loaded once. Inputs are processed recursively, and
each JPG is written under the same relative path in the output tree. A manifest
makes the run resumable. Files with zero detections, unchanged pixels, or
inference errors are reported and make the run fail.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
OFFICIAL_COMMIT = "f4d8f09d1eb8f758c89cf1795ae41f20533942d3"
INFERENCE_PROFILE = (
    "amp=true;track=false;multi_modal_truncation=false;"
    "truncation_value=0;text_prompt=none;text_prompt_strength=0.5"
)
CHECKPOINTS = {
    "generator": (
        "89660f04-5c11-4dbf-adac-cbe2f11b0aeea25cbf78-"
        "7558-475a-b3c7-03f5c10b7934646b0720-ca0a-4d53-aded-daddbfa45c9e",
        "1598f0dc475200dcbd0fcdfccab39c70b6023c4af47052cfa9cf867fa08fe047",
    ),
    "detector": (
        "61be4ec7-8c11-4a4a-a9f4-827144e4ab4f0c2764c1-"
        "80a0-4083-bbfa-68419f889b80e4692358-979b-458e-97da-c1a1660b3314",
        "76ea889083f2dddaa87cbaf4cff6bb70e3e34c83fb0ab8de7b2df15eaf78caf1",
    ),
}
MANIFEST_FIELDS = (
    "relative_path",
    "status",
    "detections",
    "source_sha256",
    "output_sha256",
    "base_seed",
    "image_seed",
    "detection_threshold",
    "config",
    "inference_profile",
    "dp2_commit",
    "checkpoint_fingerprint",
    "timestamp_utc",
    "error",
)


def parse_args() -> argparse.Namespace:
    base = Path("/home/sadegh/Demographic_Preserving/BFWsubset_balanced_82x2_after_human")
    parser = argparse.ArgumentParser(
        description="Run DeepPrivacy2 face anonymization on a recursive JPG dataset."
    )
    parser.add_argument("--input-root", type=Path, default=base / "BFW")
    parser.add_argument("--output-root", type=Path, default=base / "BFW_DP2")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=base / "BFW_DP2_report",
    )
    parser.add_argument(
        "--dp2-root",
        type=Path,
        default=Path("/home/sadegh/deep_privacy2"),
    )
    parser.add_argument("--config", default="configs/anonymizers/face.py")
    parser.add_argument("--torch-home", type=Path, default=Path("/home/sadegh/.cache/torch"))
    parser.add_argument("--gpu", default="0", help="CUDA device exposed to this process.")
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--detection-threshold", type=float, default=0.3)
    parser.add_argument("--print-every", type=int, default=25)
    parser.add_argument("--expected-demographics", type=int, default=8)
    parser.add_argument("--expected-identities-per-demographic", type=int, default=82)
    parser.add_argument("--expected-images-per-identity", type=int, default=2)
    parser.add_argument("--expected-total-images", type=int, default=1312)
    parser.add_argument(
        "--relative-path-depth",
        type=int,
        default=3,
        help=(
            "Required number of components below the input root. "
            "Use 3 for demographic/identity/file.jpg or 2 for "
            "demographic/file.jpg."
        ),
    )
    parser.add_argument("--skip-expected-count-check", action="store_true")
    parser.add_argument("--skip-dp2-commit-check", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate outputs even when a matching success is in the manifest.",
    )
    return parser.parse_args()


def natural_key(value):
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", str(value))
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_seed(base_seed: int, relative: Path) -> int:
    digest = hashlib.sha256(
        f"{base_seed}|{relative.as_posix()}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big")


def is_within(candidate: Path, parent: Path) -> bool:
    try:
        candidate.relative_to(parent)
        return True
    except ValueError:
        return False


def inventory_jpgs(
    root: Path, label: str, relative_path_depth: int
) -> dict[Path, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"{label} does not exist: {root}")
    inventory = {}
    folded = {}
    errors = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.casefold() not in IMAGE_EXTENSIONS:
            continue
        relative = path.relative_to(root)
        if path.suffix != ".jpg":
            errors.append(f"non-JPG image: {relative.as_posix()}")
            continue
        if len(relative.parts) != relative_path_depth:
            errors.append(
                f"invalid depth: {relative.as_posix()} "
                f"(expected {relative_path_depth} relative path components)"
            )
            continue
        canonical = relative.with_suffix(".jpg")
        key = canonical.as_posix().casefold()
        if canonical in inventory or key in folded:
            errors.append(f"duplicate or case collision: {relative.as_posix()}")
            continue
        inventory[canonical] = path
        folded[key] = canonical
    if errors:
        rendered = "\n".join(f"  {item}" for item in errors[:40])
        raise RuntimeError(f"{label} has {len(errors)} invalid file(s):\n{rendered}")
    if not inventory:
        raise RuntimeError(f"No JPG files found in {label}: {root}")
    return inventory


def validate_input_structure(inventory: dict[Path, Path], args: argparse.Namespace) -> None:
    per_identity = Counter((path.parts[0], path.parts[1]) for path in inventory)
    per_demographic = Counter(path.parts[0] for path in inventory)
    identities_per_demographic = Counter(group for group, _identity in per_identity)
    mismatches = []
    if len(inventory) != args.expected_total_images:
        mismatches.append(
            f"expected {args.expected_total_images} images, found {len(inventory)}"
        )
    if len(per_demographic) != args.expected_demographics:
        mismatches.append(
            f"expected {args.expected_demographics} demographics, "
            f"found {len(per_demographic)}"
        )
    for demographic in sorted(per_demographic, key=natural_key):
        identity_count = identities_per_demographic[demographic]
        if identity_count != args.expected_identities_per_demographic:
            mismatches.append(
                f"{demographic}: expected {args.expected_identities_per_demographic} "
                f"identities, found {identity_count}"
            )
    bad_identities = {
        identity: count
        for identity, count in per_identity.items()
        if count != args.expected_images_per_identity
    }
    if bad_identities:
        mismatches.append(
            f"{len(bad_identities)} identities do not have exactly "
            f"{args.expected_images_per_identity} images"
        )
    if mismatches and not args.skip_expected_count_check:
        raise RuntimeError("Input-count validation failed: " + "; ".join(mismatches))


def verify_jpeg(path: Path) -> None:
    from PIL import Image

    with Image.open(path) as image:
        if image.format != "JPEG":
            raise RuntimeError(f"Output is not a JPEG: {path}")
        image.verify()


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    latest = {}
    if not path.is_file():
        return latest
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
            raise RuntimeError(
                f"Manifest schema does not match this script: {path}. "
                "Move the old report directory aside before rerunning."
            )
        for row in reader:
            latest[row["relative_path"]] = row
    return latest


def append_manifest(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def acquire_run_lock(report_dir: Path):
    """Prevent two jobs from writing the same output/manifest concurrently."""
    import fcntl

    lock_path = report_dir / "deepprivacy2_run.lock"
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        handle.close()
        raise RuntimeError(
            f"Another DeepPrivacy2 batch is using this report directory: {lock_path}"
        ) from error
    handle.seek(0)
    handle.truncate()
    handle.write(f"pid={os.getpid()}\n")
    handle.flush()
    return handle


def inspect_checkpoints(torch_home: Path, report_dir: Path) -> str:
    checkpoint_dir = torch_home.resolve() / "hub" / "checkpoints"
    rows = []
    for role, (filename, expected_hash) in CHECKPOINTS.items():
        path = checkpoint_dir / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {role} checkpoint: {path}. Run setup_deepprivacy2.sh first."
            )
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"{role} checkpoint SHA-256 mismatch for {path}: "
                f"expected {expected_hash}, found {actual_hash}"
            )
        rows.append(
            {
                "role": role,
                "filename": filename,
                "bytes": path.stat().st_size,
                "sha256": actual_hash,
            }
        )

    inventory_path = report_dir / "deepprivacy2_checkpoints.csv"
    with inventory_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("role", "filename", "bytes", "sha256")
        )
        writer.writeheader()
        writer.writerows(rows)
    fingerprint_material = "\n".join(
        f"{row['role']}:{row['filename']}:{row['sha256']}" for row in rows
    )
    return hashlib.sha256(fingerprint_material.encode("utf-8")).hexdigest()


def quarantine_output(
    destination: Path, report_dir: Path, relative: Path
) -> Path | None:
    """Move an obsolete/failed output out of the final dataset without deleting it."""
    if not destination.is_file():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    quarantine = (
        report_dir
        / "quarantined_outputs"
        / relative.parent
        / f"{relative.stem}.{stamp}.pid{os.getpid()}{relative.suffix}"
    )
    quarantine.parent.mkdir(parents=True, exist_ok=True)
    os.replace(destination, quarantine)
    return quarantine


def git_commit(repo: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        text=True,
        capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(f"Cannot read DeepPrivacy2 commit: {result.stderr.strip()}")
    return result.stdout.strip()


def load_deepprivacy2(args: argparse.Namespace):
    repo = args.dp2_root.resolve()
    if not (repo / "dp2").is_dir():
        raise FileNotFoundError(f"DeepPrivacy2 source tree not found: {repo}")
    config_path = repo / args.config
    if not config_path.is_file():
        raise FileNotFoundError(f"DeepPrivacy2 config not found: {config_path}")

    commit = git_commit(repo)
    if commit != OFFICIAL_COMMIT and not args.skip_dp2_commit_check:
        raise RuntimeError(
            f"Expected DeepPrivacy2 commit {OFFICIAL_COMMIT}, found {commit}. "
            "Use the pinned setup or pass --skip-dp2-commit-check intentionally."
        )

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["TORCH_HOME"] = str(args.torch_home.resolve())
    os.chdir(repo)
    sys.path.insert(0, str(repo))

    import torch
    import tops
    from dp2 import utils
    from tops.config import instantiate

    if not torch.cuda.is_available():
        raise RuntimeError("DeepPrivacy2 requires a CUDA GPU, but CUDA is unavailable")
    tops.set_seed(args.seed)
    cfg = utils.load_config(args.config)
    cfg.detector.score_threshold = args.detection_threshold
    anonymizer = instantiate(cfg.anonymizer, load_cache=False)
    return torch, tops, utils, anonymizer, commit


def process_one(
    source: Path,
    destination: Path,
    relative: Path,
    per_image_seed: int,
    torch,
    tops,
    utils,
    anonymizer,
) -> tuple[int, str]:
    import numpy as np
    from PIL import Image, ImageOps

    tops.set_seed(per_image_seed)
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        source_array = np.asarray(image, dtype=np.uint8)

    image_tensor = utils.im2torch(source_array, to_float=False, normalize=False)[0]
    with torch.no_grad():
        detections = anonymizer.detector(tops.to_cuda(image_tensor))
        detection_count = sum(len(detection) for detection in detections)
        if detection_count == 0:
            raise RuntimeError("DeepPrivacy2 detected no face")
        output_tensor = anonymizer(
            image_tensor,
            detections=detections,
            track=False,
            amp=True,
            multi_modal_truncation=False,
            truncation_value=0,
            text_prompt=None,
            text_prompt_strength=0.5,
        )
    output_array = utils.im2numpy(output_tensor)
    if output_array.shape != source_array.shape:
        raise RuntimeError(
            f"shape changed from {source_array.shape} to {output_array.shape}"
        )
    if np.array_equal(output_array, source_array):
        raise RuntimeError("DeepPrivacy2 output pixels are unchanged")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".{destination.name}.tmp.{os.getpid()}.jpg"
    try:
        Image.fromarray(output_array).convert("RGB").save(
            temporary,
            format="JPEG",
            quality=100,
            optimize=False,
            subsampling=0,
        )
        verify_jpeg(temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    verify_jpeg(destination)
    return detection_count, sha256_file(destination)


def write_final_reports(
    report_dir: Path,
    input_inventory: dict[Path, Path],
    output_root: Path,
    latest: dict[str, dict[str, str]],
    commit: str,
    args: argparse.Namespace,
    counters: Counter,
    checkpoint_fingerprint: str,
) -> None:
    failures = []
    for relative, source in input_inventory.items():
        key = relative.as_posix()
        row = latest.get(key)
        destination = output_root / relative
        current_source_hash = sha256_file(source)
        valid_success = (
            row is not None
            and row.get("status") == "success"
            and row.get("source_sha256") == current_source_hash
            and destination.is_file()
        )
        if valid_success:
            try:
                verify_jpeg(destination)
                if row.get("output_sha256") != sha256_file(destination):
                    valid_success = False
            except Exception:
                valid_success = False
        if not valid_success:
            failures.append(
                {
                    "relative_path": key,
                    "last_status": "missing_manifest" if row is None else row.get("status", ""),
                    "error": "" if row is None else row.get("error", ""),
                }
            )

    failures_path = report_dir / "deepprivacy2_failures.csv"
    with failures_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ("relative_path", "last_status", "error")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(failures)

    try:
        output_inventory = inventory_jpgs(
            output_root, "DeepPrivacy2 output", args.relative_path_depth
        )
        missing_outputs = set(input_inventory) - set(output_inventory)
        extra_outputs = set(output_inventory) - set(input_inventory)
    except (FileNotFoundError, RuntimeError):
        output_inventory = {}
        missing_outputs = set(input_inventory)
        extra_outputs = set()

    summary_lines = [
        "DEEPPRIVACY2 FACE OBFUSCATION",
        "=" * 72,
        f"Input root:                 {args.input_root.resolve()}",
        f"Output root:                {output_root}",
        f"DeepPrivacy2 commit:        {commit}",
        f"Face config:                {args.config}",
        f"Checkpoint fingerprint:     {checkpoint_fingerprint}",
        f"Detection threshold:        {args.detection_threshold}",
        f"Base seed:                  {args.seed}",
        f"Input JPG files:            {len(input_inventory):,}",
        f"Output JPG files:           {len(output_inventory):,}",
        f"Succeeded this run:         {counters['success']:,}",
        f"Skipped valid prior output: {counters['skipped']:,}",
        f"Failed this run:            {counters['failed']:,}",
        f"Missing output paths:       {len(missing_outputs):,}",
        f"Unexpected output paths:    {len(extra_outputs):,}",
        f"Unresolved manifest items:  {len(failures):,}",
        "",
        "VALIDATION: " + (
            "PASS"
            if not failures and not missing_outputs and not extra_outputs
            else "FAIL"
        ),
    ]
    (report_dir / "deepprivacy2_summary.txt").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )
    print("\n".join(summary_lines), flush=True)
    if failures or missing_outputs or extra_outputs:
        raise RuntimeError(
            "DeepPrivacy2 output validation failed. See "
            f"{failures_path} and {report_dir / 'deepprivacy2_summary.txt'}"
        )


def main() -> None:
    args = parse_args()
    if not 0 <= args.detection_threshold <= 1:
        raise ValueError("--detection-threshold must be between 0 and 1")
    if args.print_every <= 0:
        raise ValueError("--print-every must be positive")
    if args.relative_path_depth <= 0:
        raise ValueError("--relative-path-depth must be positive")

    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    report_dir = args.report_dir.resolve()
    if is_within(output_root, input_root) or is_within(input_root, output_root):
        raise RuntimeError("Input and output roots must be separate sibling trees")
    if (
        is_within(report_dir, input_root)
        or is_within(report_dir, output_root)
        or is_within(output_root, report_dir)
    ):
        raise RuntimeError(
            "Report directory must be separate from the input and output trees"
        )

    input_inventory = inventory_jpgs(
        input_root, "DeepPrivacy2 input", args.relative_path_depth
    )
    validate_input_structure(input_inventory, args)
    output_root.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    run_lock = acquire_run_lock(report_dir)
    checkpoint_fingerprint = inspect_checkpoints(args.torch_home, report_dir)
    manifest_path = report_dir / "deepprivacy2_manifest.csv"
    latest = read_manifest(manifest_path)

    torch, tops, utils, anonymizer, commit = load_deepprivacy2(args)
    counters = Counter()
    total = len(input_inventory)
    ordered = sorted(input_inventory, key=lambda path: natural_key(path.as_posix()))

    for index, relative in enumerate(ordered, start=1):
        source = input_inventory[relative]
        destination = output_root / relative
        source_hash = sha256_file(source)
        key = relative.as_posix()
        previous = latest.get(key)
        can_skip = (
            not args.overwrite
            and previous is not None
            and previous.get("status") == "success"
            and previous.get("source_sha256") == source_hash
            and previous.get("dp2_commit") == commit
            and previous.get("base_seed") == str(args.seed)
            and previous.get("detection_threshold") == str(args.detection_threshold)
            and previous.get("config") == args.config
            and previous.get("inference_profile") == INFERENCE_PROFILE
            and previous.get("checkpoint_fingerprint") == checkpoint_fingerprint
            and destination.is_file()
        )
        if can_skip:
            try:
                verify_jpeg(destination)
                can_skip = previous.get("output_sha256") == sha256_file(destination)
            except Exception:
                can_skip = False
        if can_skip:
            counters["skipped"] += 1
            if index % args.print_every == 0 or index == total:
                print(
                    f"progress: {index}/{total} "
                    f"success={counters['success']} skipped={counters['skipped']} "
                    f"failed={counters['failed']}",
                    flush=True,
                )
            continue

        current_image_seed = image_seed(args.seed, relative)
        row = {
            "relative_path": key,
            "status": "failed",
            "detections": 0,
            "source_sha256": source_hash,
            "output_sha256": "",
            "base_seed": args.seed,
            "image_seed": current_image_seed,
            "detection_threshold": args.detection_threshold,
            "config": args.config,
            "inference_profile": INFERENCE_PROFILE,
            "dp2_commit": commit,
            "checkpoint_fingerprint": checkpoint_fingerprint,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "error": "",
        }
        try:
            detection_count, output_hash = process_one(
                source,
                destination,
                relative,
                current_image_seed,
                torch,
                tops,
                utils,
                anonymizer,
            )
            row["status"] = "success"
            row["detections"] = detection_count
            row["output_sha256"] = output_hash
            counters["success"] += 1
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
            quarantined = quarantine_output(destination, report_dir, relative)
            if quarantined is not None:
                row["error"] += f"; prior output moved to {quarantined}"
            counters["failed"] += 1
            print(f"[FAIL] {key}: {row['error']}", file=sys.stderr, flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        append_manifest(manifest_path, row)
        latest[key] = {name: str(row[name]) for name in MANIFEST_FIELDS}

        if index % args.print_every == 0 or index == total:
            print(
                f"progress: {index}/{total} "
                f"success={counters['success']} skipped={counters['skipped']} "
                f"failed={counters['failed']}",
                flush=True,
            )

    write_final_reports(
        report_dir,
        input_inventory,
        output_root,
        latest,
        commit,
        args,
        counters,
        checkpoint_fingerprint,
    )
    del run_lock
    print(f"[DONE] DeepPrivacy2 output: {output_root}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"[ERROR] {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
