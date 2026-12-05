#!/usr/bin/env python3
"""Merge the finalized first- and second-pass BFW human-reviewed datasets.

The script first audits both roots and the original BFW identity universe.  It
requires disjoint first/second image paths, complete matching artifacts, the
expected natural-order source blocks (1-10 and 11-20), and a clean 8 x 100
identity universe.  Without ``--materialize`` it only writes reports.  With
``--materialize`` it creates a fresh combined five-folder dataset and copies
the audit/frequency reports into that root.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import sys
import uuid
from collections import Counter
from pathlib import Path


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
IMAGE_ARTIFACT_DIRS = ("BFW", "BFW_aligned", "BFW_reconstruct")
LATENT_DIR = "BFW_W"
OUTPUT_PAIRS_DIR = "BFW_Pairs"
REPORT_FILENAMES = (
    "combined_summary.txt",
    "combined_human_manifest.csv",
    "combined_identity_counts.csv",
    "combined_frequency_overall.csv",
    "combined_frequency_by_demographic.csv",
    "combined_frequency_by_demographic_matrix.csv",
    "cross_pass_overlap.txt",
)


def natural_key(value):
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", str(value))
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit and merge finalized first- and second-pass BFW human "
            "subsets, then report photo frequencies per identity."
        )
    )
    parser.add_argument(
        "--first-root",
        type=Path,
        default=Path("/home/sadegh/Demographic_Preserving/BFWsubset"),
    )
    parser.add_argument(
        "--second-root",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFWsubset_second10_data_after_human"
        ),
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/home/sadegh/Original/BFW"),
    )
    parser.add_argument(
        "--first-pairs-subdir",
        default="auto",
        help="Use 'auto' to try BFW_Pairs and BFW_Pairs_second10_lowcount.",
    )
    parser.add_argument(
        "--second-pairs-subdir",
        default="auto",
        help="Use 'auto' to try BFW_Pairs_second10_lowcount and BFW_Pairs.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFWsubset_combined_after_human"
        ),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/bfw_combined_merge_report"
        ),
    )
    parser.add_argument("--expected-identities", type=int, default=800)
    parser.add_argument("--expected-first-images", type=int, default=1388)
    parser.add_argument("--expected-second-images", type=int, default=276)
    parser.add_argument(
        "--skip-expected-count-check",
        action="store_true",
        help="Do not enforce the expected 800/1388/276 counts.",
    )
    parser.add_argument(
        "--materialize",
        action="store_true",
        help="Create the combined dataset after every audit check passes.",
    )
    return parser.parse_args()


def percentage(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "N/A"
    return f"{100.0 * numerator / denominator:.2f}%"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_verified(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    if source.stat().st_size != destination.stat().st_size:
        raise RuntimeError(f"Size mismatch after copying {source} to {destination}")
    if sha256(source) != sha256(destination):
        raise RuntimeError(f"SHA-256 mismatch after copying {source} to {destination}")


def is_within(candidate: Path, parent: Path) -> bool:
    try:
        candidate.relative_to(parent)
        return True
    except ValueError:
        return False


def resolve_pairs_dir(root: Path, requested: str, prefer_second: bool) -> Path:
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    if requested != "auto":
        candidate = root / requested
        if not candidate.is_dir():
            raise FileNotFoundError(f"Pair directory does not exist: {candidate}")
        return candidate

    choices = (
        ("BFW_Pairs_second10_lowcount", "BFW_Pairs")
        if prefer_second
        else ("BFW_Pairs", "BFW_Pairs_second10_lowcount")
    )
    for name in choices:
        candidate = root / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"No recognized pair folder under {root}; tried {', '.join(choices)}"
    )


def build_source_inventory(source_root: Path):
    if not source_root.is_dir():
        raise FileNotFoundError(f"Original BFW root does not exist: {source_root}")

    identities = []
    demographic_sizes = {}
    source_positions = {}
    demographics = sorted(
        (path for path in source_root.iterdir() if path.is_dir()),
        key=lambda path: natural_key(path.name),
    )
    for demographic_dir in demographics:
        subjects = sorted(
            (path for path in demographic_dir.iterdir() if path.is_dir()),
            key=lambda path: natural_key(path.name),
        )
        demographic_sizes[demographic_dir.name] = len(subjects)
        for subject_dir in subjects:
            identity = (demographic_dir.name, subject_dir.name)
            identities.append(identity)
            images = sorted(
                (
                    path
                    for path in subject_dir.iterdir()
                    if path.is_file()
                    and path.suffix.casefold() in IMAGE_EXTENSIONS
                ),
                key=lambda path: natural_key(path.name),
            )
            for position, source_path in enumerate(images, start=1):
                relative = source_path.relative_to(source_root).with_suffix(".jpg")
                if relative in source_positions:
                    raise RuntimeError(
                        "Source filename collision after JPG normalization: "
                        f"{relative.as_posix()}"
                    )
                source_positions[relative] = position

    if not identities:
        raise RuntimeError(f"No demographic/identity folders found under {source_root}")
    if len(identities) != len(set(identities)):
        raise RuntimeError("Duplicate demographic/identity entries found")
    return identities, demographic_sizes, source_positions


def inventory_images(root: Path, label: str) -> dict[Path, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"{label} directory does not exist: {root}")
    inventory = {}
    errors = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.casefold() not in IMAGE_EXTENSIONS:
            continue
        relative = path.relative_to(root)
        if path.suffix.casefold() != ".jpg":
            errors.append(f"non-JPG image: {relative.as_posix()}")
            continue
        if len(relative.parts) != 3:
            errors.append(
                f"invalid depth: {relative.as_posix()} "
                "(expected demographic/identity/file.jpg)"
            )
            continue
        canonical = relative.with_suffix(".jpg")
        previous = inventory.get(canonical)
        if previous is not None:
            errors.append(
                f"duplicate {canonical.as_posix()}: {previous} and {path}"
            )
            continue
        inventory[canonical] = path
    if errors:
        rendered = "\n".join(f"  {item}" for item in errors[:30])
        raise RuntimeError(f"{label} has {len(errors)} invalid item(s):\n{rendered}")
    if not inventory:
        raise RuntimeError(f"{label} contains no JPG images: {root}")
    return inventory


def inventory_latents(root: Path, label: str) -> dict[Path, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"{label} directory does not exist: {root}")
    inventory = {}
    errors = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.casefold() != ".npy":
            continue
        relative = path.relative_to(root)
        if len(relative.parts) != 3:
            errors.append(
                f"invalid depth: {relative.as_posix()} "
                "(expected demographic/identity/file.npy)"
            )
            continue
        canonical = relative.with_suffix(".jpg")
        previous = inventory.get(canonical)
        if previous is not None:
            errors.append(
                f"duplicate {canonical.as_posix()}: {previous} and {path}"
            )
            continue
        inventory[canonical] = path
    if errors:
        rendered = "\n".join(f"  {item}" for item in errors[:30])
        raise RuntimeError(f"{label} has {len(errors)} invalid item(s):\n{rendered}")
    if not inventory:
        raise RuntimeError(f"{label} contains no NPY files: {root}")
    return inventory


def audit_dataset_root(
    root: Path,
    pairs_dir: Path,
    label: str,
) -> tuple[dict[Path, Path], dict[str, dict[Path, Path]]]:
    pairs = inventory_images(pairs_dir, f"{label} pairs")
    artifacts = {}
    for subdir in IMAGE_ARTIFACT_DIRS:
        artifacts[subdir] = inventory_images(root / subdir, f"{label} {subdir}")
    artifacts[LATENT_DIR] = inventory_latents(root / LATENT_DIR, f"{label} {LATENT_DIR}")

    pair_set = set(pairs)
    differences = []
    for subdir, inventory in artifacts.items():
        artifact_set = set(inventory)
        missing = pair_set - artifact_set
        extra = artifact_set - pair_set
        if missing or extra:
            differences.append(
                f"{subdir}: {len(missing)} missing, {len(extra)} extra"
            )
    if differences:
        raise RuntimeError(
            f"{label} artifact inventories do not match its pair inventory: "
            + "; ".join(differences)
        )
    return pairs, artifacts


def write_path_list(path: Path, values: set[Path]) -> None:
    path.write_text(
        "".join(f"{value.as_posix()}\n" for value in sorted(values)),
        encoding="utf-8",
    )


def make_reports(
    report_dir: Path,
    identities: list[tuple[str, str]],
    demographic_sizes: dict[str, int],
    source_positions: dict[Path, int],
    first_pairs: dict[Path, Path],
    second_pairs: dict[Path, Path],
) -> tuple[str, list[dict], list[dict], list[dict]]:
    report_dir.mkdir(parents=True, exist_ok=True)
    first_set = set(first_pairs)
    second_set = set(second_pairs)
    combined_set = first_set | second_set
    overlap = first_set & second_set
    write_path_list(report_dir / "cross_pass_overlap.txt", overlap)

    first_counts = Counter((path.parts[0], path.parts[1]) for path in first_set)
    second_counts = Counter((path.parts[0], path.parts[1]) for path in second_set)
    combined_counts = {
        identity: first_counts.get(identity, 0) + second_counts.get(identity, 0)
        for identity in identities
    }
    distribution = Counter(combined_counts.values())
    total_identities = len(identities)

    if sum(distribution.values()) != total_identities:
        raise RuntimeError("Frequency distribution does not include every identity")
    if sum(images * count for images, count in distribution.items()) != len(combined_set):
        raise RuntimeError("Frequency distribution does not reproduce image total")

    identity_rows = []
    for demographic, identity_name in identities:
        key = (demographic, identity_name)
        total = combined_counts[key]
        identity_rows.append(
            {
                "demographic": demographic,
                "identity": identity_name,
                "first_pass_images": first_counts.get(key, 0),
                "second_pass_images": second_counts.get(key, 0),
                "combined_images": total,
                "frequency_class": "0" if total == 0 else "1" if total == 1 else "2" if total == 2 else ">2",
                "has_at_least_two": int(total >= 2),
            }
        )

    frequency_rows = []
    maximum = max(distribution, default=0)
    for image_count in range(maximum + 1):
        identity_count = distribution.get(image_count, 0)
        frequency_rows.append(
            {
                "photos_per_identity": image_count,
                "identity_count": identity_count,
                "identity_percentage": percentage(identity_count, total_identities),
                "photos_in_bin": image_count * identity_count,
            }
        )

    demographic_rows = []
    demographic_summary_lines = []
    for demographic in sorted(demographic_sizes, key=natural_key):
        members = [identity for identity in identities if identity[0] == demographic]
        local_distribution = Counter(combined_counts[identity] for identity in members)
        for image_count in range(maximum + 1):
            identity_count = local_distribution.get(image_count, 0)
            demographic_rows.append(
                {
                    "demographic": demographic,
                    "photos_per_identity": image_count,
                    "identity_count": identity_count,
                    "identity_percentage": percentage(identity_count, len(members)),
                    "photos_in_bin": image_count * identity_count,
                }
            )
        rendered = ", ".join(
            f"{local_distribution.get(image_count, 0)} identities with "
            f"{image_count} image(s)"
            for image_count in range(max(local_distribution, default=0) + 1)
        )
        demographic_summary_lines.append(f"{demographic}: {rendered}")

    below_two = sum(count for images, count in distribution.items() if images < 2)
    at_least_two = total_identities - below_two
    exactly_two = distribution.get(2, 0)
    above_two = sum(count for images, count in distribution.items() if images > 2)
    overall_rendered = ", ".join(
        f"{distribution.get(image_count, 0)} identities with {image_count} image(s)"
        for image_count in range(maximum + 1)
    )

    summary_lines = [
        "BFW COMBINED HUMAN-RETAINED DATASET",
        "=" * 72,
        f"Demographic groups:                  {len(demographic_sizes):,}",
        f"Total identities:                    {total_identities:,}",
        f"First-pass retained images:          {len(first_set):,}",
        f"Second-pass retained images:         {len(second_set):,}",
        f"Cross-pass duplicate paths:          {len(overlap):,}",
        f"Combined unique retained images:     {len(combined_set):,}",
        "",
        "OVERALL PHOTO FREQUENCY PER IDENTITY",
        overall_rendered,
        "",
        f"Identities with fewer than 2 images: {below_two:,} "
        f"({percentage(below_two, total_identities)})",
        f"Identities with exactly 2 images:    {exactly_two:,} "
        f"({percentage(exactly_two, total_identities)})",
        f"Identities with more than 2 images:  {above_two:,} "
        f"({percentage(above_two, total_identities)})",
        f"Identities with at least 2 images:   {at_least_two:,} "
        f"({percentage(at_least_two, total_identities)})",
        "",
        "PER-DEMOGRAPHIC FREQUENCY (identities with N images)",
        *demographic_summary_lines,
    ]
    summary = "\n".join(summary_lines) + "\n"
    (report_dir / "combined_summary.txt").write_text(summary, encoding="utf-8")

    with (report_dir / "combined_identity_counts.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = list(identity_rows[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(identity_rows)

    with (report_dir / "combined_frequency_overall.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = list(frequency_rows[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(frequency_rows)

    with (report_dir / "combined_frequency_by_demographic.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = list(demographic_rows[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(demographic_rows)

    matrix_rows = []
    for demographic in sorted(demographic_sizes, key=natural_key):
        members = [identity for identity in identities if identity[0] == demographic]
        local_distribution = Counter(combined_counts[identity] for identity in members)
        row = {
            "demographic": demographic,
            "total_identities": len(members),
            "total_photos": sum(combined_counts[identity] for identity in members),
        }
        for image_count in range(maximum + 1):
            row[f"identities_with_{image_count}_photos"] = local_distribution.get(
                image_count, 0
            )
        matrix_rows.append(row)
    with (report_dir / "combined_frequency_by_demographic_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = list(matrix_rows[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(matrix_rows)

    manifest_rows = []
    for relative in sorted(combined_set):
        manifest_rows.append(
            {
                "relative_path": relative.as_posix(),
                "demographic": relative.parts[0],
                "identity": relative.parts[1],
                "filename": relative.name,
                "source_position": source_positions[relative],
                "pass": "first" if relative in first_set else "second",
            }
        )
    with (report_dir / "combined_human_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = list(manifest_rows[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)

    return summary, identity_rows, frequency_rows, demographic_rows


def copy_dataset(
    output_root: Path,
    report_dir: Path,
    first_pairs: dict[Path, Path],
    first_artifacts: dict[str, dict[Path, Path]],
    second_pairs: dict[Path, Path],
    second_artifacts: dict[str, dict[Path, Path]],
) -> None:
    if output_root.exists():
        raise FileExistsError(
            f"Output root already exists; use a fresh path: {output_root}"
        )
    output_root.mkdir(parents=True)

    for _pass_name, pairs, artifacts in (
        ("first", first_pairs, first_artifacts),
        ("second", second_pairs, second_artifacts),
    ):
        for relative, pair_source in pairs.items():
            pair_destination = output_root / OUTPUT_PAIRS_DIR / relative
            copy_verified(pair_source, pair_destination)

            for subdir in IMAGE_ARTIFACT_DIRS:
                destination = output_root / subdir / relative
                copy_verified(artifacts[subdir][relative], destination)

            latent_destination = output_root / LATENT_DIR / relative.with_suffix(".npy")
            copy_verified(artifacts[LATENT_DIR][relative], latent_destination)

    for filename in REPORT_FILENAMES:
        report = report_dir / filename
        if not report.is_file():
            raise RuntimeError(f"Expected report is missing: {report}")
        copy_verified(report, output_root / report.name)


def verify_output(output_root: Path, expected: set[Path]) -> None:
    output_pairs = inventory_images(output_root / OUTPUT_PAIRS_DIR, "combined pairs")
    if set(output_pairs) != expected:
        raise RuntimeError("Combined output pair inventory is incorrect")
    for subdir in IMAGE_ARTIFACT_DIRS:
        inventory = inventory_images(output_root / subdir, f"combined {subdir}")
        if set(inventory) != expected:
            raise RuntimeError(f"Combined output {subdir} inventory is incorrect")
    latents = inventory_latents(output_root / LATENT_DIR, "combined BFW_W")
    if set(latents) != expected:
        raise RuntimeError("Combined output BFW_W inventory is incorrect")


def main() -> None:
    args = parse_args()
    first_root = args.first_root.resolve()
    second_root = args.second_root.resolve()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    report_dir = args.report_dir.resolve()

    protected = (first_root, second_root, source_root)
    if any(is_within(output_root, path) or is_within(path, output_root) for path in protected):
        raise RuntimeError("Output root must be separate from every input tree")
    if args.materialize and output_root.exists():
        raise FileExistsError(
            f"Output root already exists; use a fresh path: {output_root}"
        )

    first_pairs_dir = resolve_pairs_dir(
        first_root, args.first_pairs_subdir, prefer_second=False
    )
    second_pairs_dir = resolve_pairs_dir(
        second_root, args.second_pairs_subdir, prefer_second=True
    )

    identities, demographic_sizes, source_positions = build_source_inventory(
        source_root
    )
    identity_set = set(identities)
    first_pairs, first_artifacts = audit_dataset_root(
        first_root, first_pairs_dir, "first-pass"
    )
    second_pairs, second_artifacts = audit_dataset_root(
        second_root, second_pairs_dir, "second-pass"
    )

    invalid_source = {
        path
        for path in set(first_pairs) | set(second_pairs)
        if path not in source_positions
        or (path.parts[0], path.parts[1]) not in identity_set
    }
    first_wrong_block = {
        path for path in first_pairs
        if path in source_positions and not 1 <= source_positions[path] <= 10
    }
    second_wrong_block = {
        path for path in second_pairs
        if path in source_positions and not 11 <= source_positions[path] <= 20
    }
    overlap = set(first_pairs) & set(second_pairs)
    if invalid_source or first_wrong_block or second_wrong_block or overlap:
        report_dir.mkdir(parents=True, exist_ok=True)
        write_path_list(report_dir / "invalid_source_paths.txt", invalid_source)
        write_path_list(report_dir / "first_paths_outside_1_10.txt", first_wrong_block)
        write_path_list(report_dir / "second_paths_outside_11_20.txt", second_wrong_block)
        write_path_list(report_dir / "cross_pass_overlap.txt", overlap)
        raise RuntimeError(
            "Merge validation failed: "
            f"{len(invalid_source)} invalid source paths, "
            f"{len(first_wrong_block)} first-block violations, "
            f"{len(second_wrong_block)} second-block violations, "
            f"{len(overlap)} overlapping paths"
        )

    mismatches = []
    if not args.skip_expected_count_check:
        if len(identities) != args.expected_identities:
            mismatches.append(
                f"expected {args.expected_identities} identities, found {len(identities)}"
            )
        if len(demographic_sizes) != 8:
            mismatches.append(
                f"expected 8 demographics, found {len(demographic_sizes)}"
            )
        for demographic, count in demographic_sizes.items():
            if count != 100:
                mismatches.append(
                    f"{demographic}: expected 100 identities, found {count}"
                )
        if len(first_pairs) != args.expected_first_images:
            mismatches.append(
                f"expected {args.expected_first_images} first-pass images, "
                f"found {len(first_pairs)}"
            )
        if len(second_pairs) != args.expected_second_images:
            mismatches.append(
                f"expected {args.expected_second_images} second-pass images, "
                f"found {len(second_pairs)}"
            )
    if mismatches:
        raise RuntimeError("Expected-count validation failed: " + "; ".join(mismatches))

    summary, _, _, _ = make_reports(
        report_dir,
        identities,
        demographic_sizes,
        source_positions,
        first_pairs,
        second_pairs,
    )
    print(summary, end="", flush=True)
    print(f"[INFO] Audit reports: {report_dir}", flush=True)

    if not args.materialize:
        print(
            "[DONE] Audit passed. No files were merged. Rerun with "
            "--materialize to create the combined dataset.",
            flush=True,
        )
        return

    expected = set(first_pairs) | set(second_pairs)
    staging_root = output_root.parent / (
        f".{output_root.name}.staging-{uuid.uuid4().hex}"
    )
    try:
        copy_dataset(
            staging_root,
            report_dir,
            first_pairs,
            first_artifacts,
            second_pairs,
            second_artifacts,
        )
        verify_output(staging_root, expected)
        if output_root.exists():
            raise FileExistsError(
                f"Output root appeared during the run; refusing to replace it: "
                f"{output_root}"
            )
        staging_root.rename(output_root)
    except BaseException:
        if staging_root.exists():
            shutil.rmtree(staging_root)
        raise
    print(f"[DONE] Combined images: {len(expected):,}", flush=True)
    print(f"[DONE] Combined dataset: {output_root}", flush=True)
    print(f"[DONE] Frequency summary: {output_root / 'combined_summary.txt'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as error:
        print(f"[ERROR] {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
