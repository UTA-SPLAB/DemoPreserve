#!/usr/bin/env python3
"""Summarize final BFW image counts per identity after two human-reviewed passes.

The complete identity universe comes from the original BFW directory, so
identities with no retained images remain in the report.  Counts from the
first-pass and targeted second-pass human-retained pair trees are combined by
``(demographic, identity)``.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def natural_key(value):
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", str(value))
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Combine first- and second-pass human-retained BFW pair counts and "
            "report the final number of photos per identity."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/home/sadegh/Original/BFW"),
        help="Complete BFW demographic/identity tree used as the identity universe.",
    )
    parser.add_argument(
        "--first-human-pairs",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/BFWsubset/BFW_Pairs"
        ),
    )
    parser.add_argument(
        "--second-human-pairs",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFW_Pairs_second10_lowcount_after_human"
        ),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "bfw_combined_human_count_report"
        ),
    )
    parser.add_argument("--expected-identities", type=int, default=800)
    parser.add_argument("--expected-first-images", type=int, default=1388)
    parser.add_argument("--expected-second-images", type=int, default=276)
    parser.add_argument(
        "--skip-expected-count-check",
        action="store_true",
        help="Report current counts without enforcing the three expected totals.",
    )
    return parser.parse_args()


def build_identity_universe(source_root: Path):
    if not source_root.is_dir():
        raise FileNotFoundError(f"BFW source root does not exist: {source_root}")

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
            source_images = sorted(
                (
                    path
                    for path in subject_dir.iterdir()
                    if path.is_file()
                    and path.suffix.casefold() in IMAGE_EXTENSIONS
                ),
                key=lambda path: natural_key(path.name),
            )
            for position, source_path in enumerate(source_images, start=1):
                relative = source_path.relative_to(source_root).with_suffix(".jpg")
                if relative in source_positions:
                    raise RuntimeError(
                        "Multiple source images map to the same JPG path: "
                        f"{relative.as_posix()}"
                    )
                source_positions[relative] = position

    if not identities:
        raise RuntimeError(f"No demographic/identity folders found under {source_root}")
    if len(set(identities)) != len(identities):
        raise RuntimeError("Duplicate demographic/identity entries found")
    return identities, demographic_sizes, source_positions


def inventory_pairs(
    pair_root: Path,
    label: str,
    identity_universe: set,
    source_positions: dict,
):
    if not pair_root.is_dir():
        raise FileNotFoundError(f"{label} pair root does not exist: {pair_root}")

    paths = {}
    invalid = []
    non_jpg = []

    for path in pair_root.rglob("*"):
        if not path.is_file() or path.suffix.casefold() not in IMAGE_EXTENSIONS:
            continue
        relative = path.relative_to(pair_root)
        if path.suffix.casefold() != ".jpg":
            non_jpg.append(relative.as_posix())
            continue
        if len(relative.parts) != 3:
            invalid.append(
                f"{relative.as_posix()} (expected demographic/identity/file.jpg)"
            )
            continue
        identity = (relative.parts[0], relative.parts[1])
        if identity not in identity_universe:
            invalid.append(
                f"{relative.as_posix()} (identity absent from original BFW)"
            )
            continue
        canonical = relative.with_suffix(".jpg")
        if canonical not in source_positions:
            invalid.append(
                f"{relative.as_posix()} (source photo absent from original BFW)"
            )
            continue
        previous = paths.get(canonical)
        if previous is not None:
            invalid.append(
                f"duplicate {canonical.as_posix()}: {previous} and {path}"
            )
            continue
        paths[canonical] = path

    if non_jpg:
        examples = "\n".join(f"  {item}" for item in non_jpg[:25])
        raise RuntimeError(
            f"{label} contains {len(non_jpg)} non-JPG image(s):\n{examples}"
        )
    if invalid:
        examples = "\n".join(f"  {item}" for item in invalid[:25])
        raise RuntimeError(
            f"{label} contains {len(invalid)} invalid path(s):\n{examples}"
        )
    if not paths:
        raise RuntimeError(f"No JPG pair files found under {pair_root}")
    return paths


def percentage(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "N/A"
    return f"{100.0 * numerator / denominator:.2f}%"


def rendered_distribution(distribution: Counter, total_identities: int) -> str:
    parts = []
    maximum = max(distribution, default=0)
    for image_count in range(maximum + 1):
        identity_count = distribution.get(image_count, 0)
        parts.append(
            f"{identity_count} identit{'y' if identity_count == 1 else 'ies'} "
            f"with {image_count} image{'s' if image_count != 1 else ''} "
            f"({percentage(identity_count, total_identities)})"
        )
    return ", ".join(parts)


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    first_root = args.first_human_pairs.resolve()
    second_root = args.second_human_pairs.resolve()
    report_dir = args.report_dir.resolve()

    identities, demographic_sizes, source_positions = build_identity_universe(
        source_root
    )
    identity_set = set(identities)
    first_paths = inventory_pairs(
        first_root, "first-pass human", identity_set, source_positions
    )
    second_paths = inventory_pairs(
        second_root, "second-pass human", identity_set, source_positions
    )

    duplicate_paths = set(first_paths) & set(second_paths)
    if duplicate_paths:
        examples = "\n".join(
            f"  {path.as_posix()}" for path in sorted(duplicate_paths)[:25]
        )

    first_out_of_block = {
        path for path in first_paths if not 1 <= source_positions[path] <= 10
    }
    second_out_of_block = {
        path for path in second_paths if not 11 <= source_positions[path] <= 20
    }
    if first_out_of_block or second_out_of_block:
        examples = [
            f"first pass position {source_positions[path]}: {path.as_posix()}"
            for path in sorted(first_out_of_block)[:15]
        ]
        examples.extend(
            f"second pass position {source_positions[path]}: {path.as_posix()}"
            for path in sorted(second_out_of_block)[:15]
        )
        raise RuntimeError(
            "Retained files fall outside their expected natural-order source "
            "blocks (first=1-10, second=11-20):\n  "
            + "\n  ".join(examples)
        )
        raise RuntimeError(
            f"First and second passes contain {len(duplicate_paths)} duplicate "
            f"relative path(s):\n{examples}"
        )

    if not args.skip_expected_count_check:
        mismatches = []
        if len(identities) != args.expected_identities:
            mismatches.append(
                f"identities: expected {args.expected_identities}, found {len(identities)}"
            )
        if len(demographic_sizes) != 8:
            mismatches.append(
                f"demographic groups: expected 8, found {len(demographic_sizes)}"
            )
        for demographic, size in demographic_sizes.items():
            if size != 100:
                mismatches.append(
                    f"{demographic}: expected 100 identities, found {size}"
                )
        if len(first_paths) != args.expected_first_images:
            mismatches.append(
                "first-pass images: expected "
                f"{args.expected_first_images}, found {len(first_paths)}"
            )
        if len(second_paths) != args.expected_second_images:
            mismatches.append(
                "second-pass images: expected "
                f"{args.expected_second_images}, found {len(second_paths)}"
            )
        if mismatches:
            raise RuntimeError(
                "Expected-count validation failed:\n  " + "\n  ".join(mismatches)
            )

    first_counts = Counter((path.parts[0], path.parts[1]) for path in first_paths)
    second_counts = Counter((path.parts[0], path.parts[1]) for path in second_paths)
    combined_counts = {
        identity: first_counts.get(identity, 0) + second_counts.get(identity, 0)
        for identity in identities
    }

    excessive_first = {
        identity: first_counts.get(identity, 0)
        for identity in identities
        if first_counts.get(identity, 0) > 10
    }
    excessive_second = {
        identity: second_counts.get(identity, 0)
        for identity in identities
        if second_counts.get(identity, 0) > 10
    }
    excessive_combined = {
        identity: combined_counts[identity]
        for identity in identities
        if combined_counts[identity] > 20
    }
    if excessive_first or excessive_second or excessive_combined:
        raise RuntimeError(
            "An identity exceeds the allowed first-pass (10), second-pass (10), "
            "or combined (20) image limit"
        )

    first_distribution = Counter(first_counts.get(identity, 0) for identity in identities)
    second_distribution = Counter(
        second_counts.get(identity, 0) for identity in identities
    )
    combined_distribution = Counter(combined_counts.values())

    if sum(combined_distribution.values()) != len(identities):
        raise RuntimeError("Combined frequency distribution does not sum to all identities")
    weighted_combined = sum(
        image_count * identity_count
        for image_count, identity_count in combined_distribution.items()
    )
    if weighted_combined != len(first_paths) + len(second_paths):
        raise RuntimeError(
            "Combined frequency distribution does not reproduce the retained "
            "image total"
        )

    total_identities = len(identities)
    below_two = sum(count for images, count in combined_distribution.items() if images < 2)
    exactly_two = combined_distribution.get(2, 0)
    above_two = sum(count for images, count in combined_distribution.items() if images > 2)
    at_least_two = total_identities - below_two

    report_dir.mkdir(parents=True, exist_ok=True)

    identity_csv = report_dir / "combined_identity_counts.csv"
    with identity_csv.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "demographic",
            "identity",
            "first_pass_human_images",
            "second_pass_human_images",
            "combined_images",
            "has_at_least_two",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for demographic, identity in identities:
            key = (demographic, identity)
            writer.writerow(
                {
                    "demographic": demographic,
                    "identity": identity,
                    "first_pass_human_images": first_counts.get(key, 0),
                    "second_pass_human_images": second_counts.get(key, 0),
                    "combined_images": combined_counts[key],
                    "has_at_least_two": int(combined_counts[key] >= 2),
                }
            )

    inventory_csv = report_dir / "combined_photo_inventory.csv"
    with inventory_csv.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "relative_path",
            "demographic",
            "identity",
            "source_position",
            "in_first_pass",
            "in_second_pass",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for relative in sorted(set(first_paths) | set(second_paths)):
            writer.writerow(
                {
                    "relative_path": relative.as_posix(),
                    "demographic": relative.parts[0],
                    "identity": relative.parts[1],
                    "source_position": source_positions[relative],
                    "in_first_pass": int(relative in first_paths),
                    "in_second_pass": int(relative in second_paths),
                }
            )

    frequency_csv = report_dir / "combined_frequency.csv"
    with frequency_csv.open("w", newline="", encoding="utf-8") as handle:
        fields = ["images_per_identity", "number_of_identities", "percentage"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for image_count in range(max(combined_distribution, default=0) + 1):
            identity_count = combined_distribution.get(image_count, 0)
            writer.writerow(
                {
                    "images_per_identity": image_count,
                    "number_of_identities": identity_count,
                    "percentage": percentage(identity_count, total_identities),
                }
            )

    maximum_combined = max(combined_distribution, default=0)
    demographic_csv = report_dir / "combined_by_demographic.csv"
    distribution_fields = [
        f"identities_with_{image_count}_images"
        for image_count in range(maximum_combined + 1)
    ]
    with demographic_csv.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "demographic",
            "identities",
            "first_pass_images",
            "second_pass_images",
            "combined_images",
            "identities_below_two",
            "identities_at_least_two",
        ] + distribution_fields
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for demographic in sorted(demographic_sizes, key=natural_key):
            members = [identity for identity in identities if identity[0] == demographic]
            distribution = Counter(combined_counts[identity] for identity in members)
            row = {
                "demographic": demographic,
                "identities": len(members),
                "first_pass_images": sum(first_counts.get(identity, 0) for identity in members),
                "second_pass_images": sum(second_counts.get(identity, 0) for identity in members),
                "combined_images": sum(combined_counts[identity] for identity in members),
                "identities_below_two": sum(
                    count for images, count in distribution.items() if images < 2
                ),
                "identities_at_least_two": sum(
                    count for images, count in distribution.items() if images >= 2
                ),
            }
            for image_count in range(maximum_combined + 1):
                row[f"identities_with_{image_count}_images"] = distribution.get(
                    image_count, 0
                )
            writer.writerow(row)

    max_first = max(first_distribution, default=0)
    max_second = max(second_distribution, default=0)
    crosstab_csv = report_dir / "first_vs_second_crosstab.csv"
    with crosstab_csv.open("w", newline="", encoding="utf-8") as handle:
        fields = ["first_pass_images"] + [
            f"second_pass_{count}" for count in range(max_second + 1)
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for first_count in range(max_first + 1):
            row = {"first_pass_images": first_count}
            for second_count in range(max_second + 1):
                row[f"second_pass_{second_count}"] = sum(
                    1
                    for identity in identities
                    if first_counts.get(identity, 0) == first_count
                    and second_counts.get(identity, 0) == second_count
                )
            writer.writerow(row)

    summary_lines = [
        "BFW COMBINED HUMAN-RETAINED IMAGE COUNTS",
        "=" * 72,
        f"Demographic groups:                 {len(demographic_sizes):,}",
        f"Total identities:                   {total_identities:,}",
        f"First-pass human-retained images:   {len(first_paths):,}",
        f"Second-pass human-retained images:  {len(second_paths):,}",
        f"Combined retained images:           {len(first_paths) + len(second_paths):,}",
        "",
        "FIRST-PASS-ONLY FREQUENCY",
        rendered_distribution(first_distribution, total_identities),
        "",
        "SECOND-PASS-ONLY FREQUENCY ACROSS ALL 800 IDENTITIES",
        rendered_distribution(second_distribution, total_identities),
        "",
        "FINAL COMBINED FREQUENCY",
        rendered_distribution(combined_distribution, total_identities),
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
        f"Identity-level CSV:     {identity_csv}",
        f"Photo inventory CSV:    {inventory_csv}",
        f"Frequency CSV:          {frequency_csv}",
        f"Per-demographic CSV:    {demographic_csv}",
        f"First/second crosstab:  {crosstab_csv}",
    ]
    summary = "\n".join(summary_lines) + "\n"
    summary_path = report_dir / "combined_summary.txt"
    summary_path.write_text(summary, encoding="utf-8")

    print(summary, end="", flush=True)
    print(f"[DONE] Summary: {summary_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"[ERROR] {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
