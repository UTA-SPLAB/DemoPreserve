#!/usr/bin/env python3
"""Read-only validation of three generated c3 paper-edit datasets.

The validator checks:
  * the recorded configuration and generation manifest exist;
  * the manifest has exactly one row for every expected source image;
  * every output dataset has exactly the same relative paths as the source;
  * the balanced demographic/identity/image inventory matches the declared
    dataset-specific counts;
  * every image can be decoded and has the expected size;
  * every output SHA-256 matches the hash recorded by the generator; and
  * there are no extra image files or cross-dataset path mismatches.

No files are created, changed, or deleted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

from PIL import Image


DATASET_ROOT = Path(
    "/home/sadegh/Demographic_Preserving/"
    "BFWsubset_balanced_82x2_after_human"
)

def expected_settings(dataset_prefix: str) -> Tuple[str, ...]:
    return (
        f"{dataset_prefix}_C_race_black_svm_c3_delta28",
        f"{dataset_prefix}_C_race_black_svm_c3_delta32",
        f"{dataset_prefix}_C_race_black_svm_c3_delta32_vpush4",
    )

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate three completed c3 edit datasets."
    )
    parser.add_argument("--root", type=Path, default=DATASET_ROOT)
    parser.add_argument(
        "--dataset-prefix",
        default="BFW",
        help="Prefix in the generated output folder names.",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=None,
        help=(
            "Original image root. Defaults to ROOT/DATASET_PREFIX, which is "
            "correct for the default BFW layout."
        ),
    )
    parser.add_argument(
        "--metadata-prefix",
        default=None,
        help=(
            "Generator metadata prefix. Defaults to a normalized "
            "DATASET_PREFIX plus '_ours_c3_generation'."
        ),
    )
    parser.add_argument("--expected-images", type=int, default=1312)
    parser.add_argument("--expected-demographics", type=int, default=8)
    parser.add_argument("--expected-identities-per-demographic", type=int, default=82)
    parser.add_argument("--expected-images-per-identity", type=int, default=2)
    parser.add_argument(
        "--expected-size",
        type=int,
        default=1024,
        help="Expected square output size in pixels; use 0 to only report sizes.",
    )
    parser.add_argument(
        "--skip-hashes",
        action="store_true",
        help="Skip output SHA-256 comparison for a faster, weaker check.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=10,
        help="Maximum example paths printed for each kind of error.",
    )
    args = parser.parse_args()
    if args.expected_images <= 0:
        parser.error("--expected-images must be positive")
    if args.expected_demographics <= 0:
        parser.error("--expected-demographics must be positive")
    if args.expected_identities_per_demographic <= 0:
        parser.error("--expected-identities-per-demographic must be positive")
    if args.expected_images_per_identity <= 0:
        parser.error("--expected-images-per-identity must be positive")
    if args.expected_size < 0:
        parser.error("--expected-size cannot be negative")
    if args.max_examples <= 0:
        parser.error("--max-examples must be positive")
    args.dataset_prefix = args.dataset_prefix.strip()
    if not args.dataset_prefix or any(
        character in args.dataset_prefix for character in "/\\"
    ):
        parser.error("--dataset-prefix must be a non-empty folder-safe name")
    if args.metadata_prefix is None:
        normalized = "".join(
            character.lower() if character.isalnum() else "_"
            for character in args.dataset_prefix
        ).strip("_")
        args.metadata_prefix = f"{normalized}_ours_c3_generation"
    return args


def posix_relative(path: Path, root: Path) -> str:
    return PurePosixPath(*path.relative_to(root).parts).as_posix()


def image_inventory(root: Path) -> Dict[str, Path]:
    if not root.is_dir():
        return {}
    inventory: Dict[str, Path] = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            relative = posix_relative(path, root)
            if relative in inventory:
                raise RuntimeError(f"Duplicate relative path: {relative}")
            inventory[relative] = path
    return inventory


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    errors: List[str] = []
    if not path.is_file():
        return [], [f"missing manifest: {path}"]
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return [], [f"manifest has no header: {path}"]
        rows = list(reader)
    relatives = [row.get("relative_path", "").strip() for row in rows]
    blanks = sum(not value for value in relatives)
    if blanks:
        errors.append(f"manifest has {blanks} row(s) without relative_path")
    duplicates = sorted(
        value for value, count in Counter(relatives).items() if value and count > 1
    )
    if duplicates:
        errors.append(
            f"manifest has {len(duplicates)} duplicate relative path(s): "
            f"{duplicates[:5]}"
        )
    return rows, errors


def structure_errors(
    relative_paths: Iterable[str],
    expected_demographics: int,
    expected_identities_per_demographic: int,
    expected_images_per_identity: int,
    max_examples: int,
) -> Tuple[List[str], Dict[str, Tuple[int, int]]]:
    errors: List[str] = []
    counts: Dict[Tuple[str, str], int] = Counter()
    demographics: Set[str] = set()
    malformed: List[str] = []

    for relative in relative_paths:
        parts = PurePosixPath(relative).parts
        if len(parts) != 3:
            malformed.append(relative)
            continue
        demographic, identity, _ = parts
        demographics.add(demographic)
        counts[(demographic, identity)] += 1

    if malformed:
        errors.append(
            "paths must be demographic/identity/image; malformed examples: "
            f"{malformed[:max_examples]}"
        )
    if len(demographics) != expected_demographics:
        errors.append(
            f"found {len(demographics)} demographics, expected "
            f"{expected_demographics}: {sorted(demographics)}"
        )

    summary: Dict[str, Tuple[int, int]] = {}
    for demographic in sorted(demographics):
        identity_counts = {
            identity: count
            for (group, identity), count in counts.items()
            if group == demographic
        }
        good = sum(
            count == expected_images_per_identity
            for count in identity_counts.values()
        )
        summary[demographic] = (len(identity_counts), good)
        if len(identity_counts) != expected_identities_per_demographic:
            errors.append(
                f"{demographic}: {len(identity_counts)} identities, expected "
                f"{expected_identities_per_demographic}"
            )
        bad = sorted(
            (identity, count)
            for identity, count in identity_counts.items()
            if count != expected_images_per_identity
        )
        if bad:
            errors.append(
                f"{demographic}: {len(bad)} identities do not have exactly "
                f"{expected_images_per_identity} images; examples: "
                f"{bad[:max_examples]}"
            )
    return errors, summary


def print_examples(label: str, values: Sequence[str], maximum: int) -> None:
    if not values:
        return
    print(f"    {label}: {len(values)}")
    for value in values[:maximum]:
        print(f"      - {value}")


def main() -> int:
    args = parse_args()
    root = args.root.expanduser().resolve()
    source_root = (
        args.source_root.expanduser().resolve()
        if args.source_root is not None
        else root / args.dataset_prefix
    )
    config_path = root / f"{args.metadata_prefix}_config.json"
    manifest_path = root / f"{args.metadata_prefix}_manifest.csv"

    failures: List[str] = []
    warnings: List[str] = []

    print(f"{args.dataset_prefix} PAPER C3 OUTPUT VALIDATION")
    print("=" * 72)
    print(f"Root: {root}")

    config: Mapping[str, object] = {}
    if not config_path.is_file():
        failures.append(f"missing configuration: {config_path}")
    else:
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise TypeError("top-level JSON value is not an object")
            config = loaded
            print(f"Configuration: present (script {config.get('script_version', '?')})")
        except Exception as exc:
            failures.append(f"cannot read configuration: {exc}")

    rows, manifest_errors = read_manifest(manifest_path)
    failures.extend(manifest_errors)
    manifest_by_relative = {
        row.get("relative_path", "").strip(): row
        for row in rows
        if row.get("relative_path", "").strip()
    }
    print(f"Manifest rows: {len(rows):,}/{args.expected_images:,}")
    if len(rows) != args.expected_images:
        failures.append(
            f"manifest has {len(rows)} rows; expected {args.expected_images}"
        )

    settings = expected_settings(args.dataset_prefix)
    configured_settings = config.get("settings") if config else None
    if isinstance(configured_settings, list):
        configured_names = tuple(
            item.get("name", "")
            for item in configured_settings
            if isinstance(item, dict)
        )
        if configured_names != settings:
            failures.append(
                "configuration settings differ from the three expected settings: "
                f"{configured_names}"
            )

    print("\nReading source inventory...")
    source_inventory = image_inventory(source_root)
    source_paths = set(source_inventory)
    print(f"Source images: {len(source_paths):,}/{args.expected_images:,}")
    if len(source_paths) != args.expected_images:
        failures.append(
            f"source tree has {len(source_paths)} images; expected "
            f"{args.expected_images}"
        )

    source_structure_errors, source_structure = structure_errors(
        source_paths,
        args.expected_demographics,
        args.expected_identities_per_demographic,
        args.expected_images_per_identity,
        args.max_examples,
    )
    failures.extend(f"source structure: {item}" for item in source_structure_errors)

    manifest_paths = set(manifest_by_relative)
    missing_manifest = sorted(source_paths - manifest_paths)
    extra_manifest = sorted(manifest_paths - source_paths)
    if missing_manifest:
        failures.append(
            f"manifest is missing {len(missing_manifest)} source relative path(s)"
        )
    if extra_manifest:
        failures.append(
            f"manifest has {len(extra_manifest)} path(s) absent from source"
        )

    all_output_path_sets: Dict[str, Set[str]] = {}
    for setting in settings:
        output_root = root / setting
        print(f"\n[{setting}]")
        inventory = image_inventory(output_root)
        output_paths = set(inventory)
        all_output_path_sets[setting] = output_paths
        print(f"  Images: {len(output_paths):,}/{args.expected_images:,}")

        missing = sorted(source_paths - output_paths)
        extra = sorted(output_paths - source_paths)
        print_examples("Missing relative paths", missing, args.max_examples)
        print_examples("Unexpected relative paths", extra, args.max_examples)
        if missing:
            failures.append(f"{setting}: {len(missing)} image(s) missing")
        if extra:
            failures.append(f"{setting}: {len(extra)} unexpected image(s)")
        if len(output_paths) != args.expected_images:
            failures.append(
                f"{setting}: found {len(output_paths)} images; expected "
                f"{args.expected_images}"
            )

        layout_errors, layout_summary = structure_errors(
            output_paths,
            args.expected_demographics,
            args.expected_identities_per_demographic,
            args.expected_images_per_identity,
            args.max_examples,
        )
        failures.extend(f"{setting}: {item}" for item in layout_errors)
        if layout_summary:
            print("  Demographic layout (identities / identities with 2 images):")
            for demographic, (identity_count, good_count) in layout_summary.items():
                print(f"    {demographic}: {identity_count} / {good_count}")

        corrupt: List[str] = []
        wrong_size: List[str] = []
        wrong_mode: List[str] = []
        hash_mismatches: List[str] = []
        missing_hashes: List[str] = []
        size_counts: Counter = Counter()
        mode_counts: Counter = Counter()

        for index, relative in enumerate(sorted(output_paths), start=1):
            path = inventory[relative]
            try:
                with Image.open(path) as image:
                    image.load()
                    size_counts[image.size] += 1
                    mode_counts[image.mode] += 1
                    if args.expected_size and image.size != (
                        args.expected_size,
                        args.expected_size,
                    ):
                        wrong_size.append(f"{relative} ({image.size[0]}x{image.size[1]})")
                    if image.mode != "RGB":
                        wrong_mode.append(f"{relative} ({image.mode})")
            except Exception as exc:
                corrupt.append(f"{relative}: {type(exc).__name__}: {exc}")
                continue

            if not args.skip_hashes:
                row = manifest_by_relative.get(relative)
                hash_field = f"sha256_{setting}"
                expected_hash = row.get(hash_field, "").strip() if row else ""
                if len(expected_hash) != 64:
                    missing_hashes.append(relative)
                elif sha256_file(path) != expected_hash.lower():
                    hash_mismatches.append(relative)

            if index % 250 == 0:
                print(f"  Checked {index:,}/{len(output_paths):,} files...", flush=True)

        print(
            "  Decoded: "
            f"{len(output_paths) - len(corrupt):,}/{len(output_paths):,}; "
            f"sizes={dict(size_counts)}; modes={dict(mode_counts)}"
        )
        if args.skip_hashes:
            print("  Manifest hashes: skipped")
        else:
            print(
                "  Manifest hashes: "
                f"{len(output_paths) - len(corrupt) - len(missing_hashes) - len(hash_mismatches):,} "
                "matched"
            )

        print_examples("Unreadable images", corrupt, args.max_examples)
        print_examples("Wrong-size images", wrong_size, args.max_examples)
        print_examples("Non-RGB images", wrong_mode, args.max_examples)
        print_examples("Missing manifest hashes", missing_hashes, args.max_examples)
        print_examples("SHA-256 mismatches", hash_mismatches, args.max_examples)

        if corrupt:
            failures.append(f"{setting}: {len(corrupt)} unreadable image(s)")
        if wrong_size:
            failures.append(f"{setting}: {len(wrong_size)} wrong-size image(s)")
        if wrong_mode:
            failures.append(f"{setting}: {len(wrong_mode)} non-RGB image(s)")
        if missing_hashes:
            failures.append(
                f"{setting}: {len(missing_hashes)} image(s) lack a recorded hash"
            )
        if hash_mismatches:
            failures.append(
                f"{setting}: {len(hash_mismatches)} image hash mismatch(es)"
            )

    if all_output_path_sets:
        reference_name = settings[0]
        reference_paths = all_output_path_sets[reference_name]
        for setting in settings[1:]:
            if all_output_path_sets[setting] != reference_paths:
                failures.append(
                    f"cross-dataset relative paths differ between "
                    f"{reference_name} and {setting}"
                )

    print("\n" + "=" * 72)
    if warnings:
        print("WARNINGS")
        for item in warnings:
            print(f"  - {item}")
    if failures:
        print(f"FAIL: {len(failures)} validation problem(s)")
        for item in failures:
            print(f"  - {item}")
        print("The three datasets are NOT yet fully validated.")
        return 1

    print("PASS: all three datasets are complete and internally consistent.")
    print(
        f"Validated {len(settings)} x {args.expected_images:,} = "
        f"{len(settings) * args.expected_images:,} generated images."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
