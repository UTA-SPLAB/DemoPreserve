#!/usr/bin/env python3
"""Compare BFW pair files after classifier and human filtering."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
JPG_EXTS = {".jpg", ".jpeg"}
EXPECTED_GROUPS = 8
EXPECTED_IDENTITIES_PER_GROUP = 100
EXPECTED_IMAGES_PER_IDENTITY = 20
EXPECTED_TOTAL = (
    EXPECTED_GROUPS * EXPECTED_IDENTITIES_PER_GROUP * EXPECTED_IMAGES_PER_IDENTITY
)


def percent(numerator: int, denominator: int) -> float:
    return 100.0 * numerator / denominator if denominator else 0.0


def scan_images(root: Path):
    if not root.is_dir():
        raise SystemExit(f"Directory not found: {root}")

    records: dict[str, str] = {}
    non_jpg: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = path.relative_to(root)
        # Compare by relative folder/name and ignore extension/case differences.
        key = rel.with_suffix("").as_posix().casefold()
        if key in records:
            raise SystemExit(
                f"Duplicate relative image stem under {root}:\n"
                f"  {records[key]}\n  {rel.as_posix()}"
            )
        records[key] = rel.as_posix()
        if path.suffix.lower() not in JPG_EXTS:
            non_jpg.append(rel.as_posix())
    return records, non_jpg


def first_folder(key: str) -> str:
    return key.split("/", 1)[0]


def group_counts(keys) -> Counter:
    return Counter(first_folder(key) for key in keys)


def write_list(path: Path, keys, records) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for key in sorted(keys):
            stream.write(records.get(key, key) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/home/sadegh/Original/BFW"),
    )
    parser.add_argument(
        "--after-classifier",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/BFWsubset_data/BFW_Pairs"
        ),
    )
    parser.add_argument(
        "--after-human",
        type=Path,
        default=Path("/home/sadegh/Demographic_Preserving/BFWsubset/BFW_Pairs"),
    )
    parser.add_argument(
        "--before-classifier",
        type=Path,
        default=None,
        help="Optional pre-classifier BFW_Pairs directory for an exact classifier rejection rate.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("/home/sadegh/Demographic_Preserving"),
    )
    args = parser.parse_args()

    source, source_non_jpg = scan_images(args.source_root)
    classifier, classifier_non_jpg = scan_images(args.after_classifier)
    human, human_non_jpg = scan_images(args.after_human)
    before = None
    before_non_jpg = []
    if args.before_classifier is not None:
        before, before_non_jpg = scan_images(args.before_classifier)

    args.report_dir.mkdir(parents=True, exist_ok=True)

    source_keys = set(source)
    classifier_keys = set(classifier)
    human_keys = set(human)
    before_keys = set(before) if before is not None else None

    human_extras = human_keys - classifier_keys
    classifier_extras = classifier_keys - source_keys
    removed_by_human = classifier_keys - human_keys
    source_missing_after_classifier = source_keys - classifier_keys
    source_missing_final = source_keys - human_keys

    if before_keys is not None:
        classifier_extras_from_before = classifier_keys - before_keys
        removed_by_classifier = before_keys - classifier_keys
    else:
        classifier_extras_from_before = set()
        removed_by_classifier = set()

    # Save the exact filenames removed between the two supplied pair folders.
    removed_path = args.report_dir / "bfw_removed_by_human.txt"
    write_list(removed_path, removed_by_human, classifier)

    if human_extras:
        write_list(
            args.report_dir / "bfw_unexpected_human_files.txt", human_extras, human
        )
    if classifier_extras:
        write_list(
            args.report_dir / "bfw_classifier_files_not_in_source.txt",
            classifier_extras,
            classifier,
        )
    if classifier_extras_from_before:
        write_list(
            args.report_dir / "bfw_classifier_files_not_in_preclassifier.txt",
            classifier_extras_from_before,
            classifier,
        )

    source_groups = group_counts(source_keys)
    classifier_groups = group_counts(classifier_keys)
    human_groups = group_counts(human_keys)
    removed_human_groups = group_counts(removed_by_human)
    source_missing_classifier_groups = group_counts(source_missing_after_classifier)
    source_missing_final_groups = group_counts(source_missing_final)
    before_groups = group_counts(before_keys) if before_keys is not None else Counter()
    removed_classifier_groups = group_counts(removed_by_classifier)

    groups = sorted(
        set(source_groups) | set(classifier_groups) | set(human_groups) | set(before_groups)
    )

    print("\nBFW FILTERING SUMMARY")
    print("=" * 100)
    print(f"Expected from design:              {EXPECTED_TOTAL:,} source images")
    print(f"Actual source images found:        {len(source_keys):,}")
    print(f"Files after classifier:            {len(classifier_keys):,}")
    print(
        f"Absent at classifier-stage folder: {len(source_missing_after_classifier):,} "
        f"({percent(len(source_missing_after_classifier), len(source_keys)):.2f}% of source)"
    )
    print(f"Files after human review:          {len(human_keys):,}")
    print(
        f"Removed by human evaluator:        {len(removed_by_human):,} "
        f"({percent(len(removed_by_human), len(classifier_keys)):.2f}% of classifier-passed)"
    )
    print(
        f"Final retained from source:        {len(source_keys & human_keys):,} "
        f"({percent(len(source_keys & human_keys), len(source_keys)):.2f}%)"
    )
    print(
        f"Total absent from final set:       {len(source_missing_final):,} "
        f"({percent(len(source_missing_final), len(source_keys)):.2f}% of source)"
    )

    if before_keys is not None:
        print(f"Pre-classifier pair files:         {len(before_keys):,}")
        print(
            f"Removed by classifier exactly:     {len(removed_by_classifier):,} "
            f"({percent(len(removed_by_classifier), len(before_keys)):.2f}% of pre-classifier pairs)"
        )
    else:
        print(
            "\nNOTE: 'Absent at classifier-stage folder' is not necessarily the exact "
            "classifier rejection count. It can also include images that were not processed "
            "or that failed detection, alignment, or inversion. Supply --before-classifier "
            "to compute the classifier-only rejection rate."
        )

    print("\nPER-DEMOGRAPHIC SUMMARY")
    print("-" * 134)
    print(
        f"{'group':<22} {'source':>7} {'after-cls':>10} {'absent-cls':>11} "
        f"{'absent%':>8} {'after-human':>12} {'human-rm':>9} {'human-rm%':>10} "
        f"{'final-keep%':>11}"
    )
    print("-" * 134)
    for group in groups:
        source_n = source_groups[group]
        classifier_n = classifier_groups[group]
        human_n = human_groups[group]
        absent_classifier_n = source_missing_classifier_groups[group]
        removed_human_n = removed_human_groups[group]
        print(
            f"{group:<22} {source_n:>7,} {classifier_n:>10,} "
            f"{absent_classifier_n:>11,} "
            f"{percent(absent_classifier_n, source_n):>7.2f}% "
            f"{human_n:>12,} {removed_human_n:>9,} "
            f"{percent(removed_human_n, classifier_n):>9.2f}% "
            f"{percent(source_n - source_missing_final_groups[group], source_n):>10.2f}%"
        )

    summary_path = args.report_dir / "bfw_filtering_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "demographic",
                "source_images",
                "pre_classifier_pairs",
                "after_classifier",
                "absent_at_classifier_stage",
                "absent_at_classifier_stage_pct_of_source",
                "exact_classifier_removed",
                "exact_classifier_removed_pct_of_preclassifier",
                "after_human",
                "removed_by_human",
                "removed_by_human_pct_of_classifier_passed",
                "final_retained_pct_of_source",
            ]
        )

        def write_row(group: str, source_n: int, classifier_n: int, human_n: int):
            is_all = group == "ALL"
            before_n = (
                (len(before_keys) if is_all else before_groups[group])
                if before_keys is not None
                else ""
            )
            exact_removed_n = (
                (len(removed_by_classifier) if is_all else removed_classifier_groups[group])
                if before_keys is not None
                else ""
            )
            exact_removed_pct = (
                f"{percent(exact_removed_n, before_n):.4f}"
                if before_keys is not None
                else ""
            )
            absent_classifier_n = (
                len(source_missing_after_classifier)
                if is_all
                else source_missing_classifier_groups[group]
            )
            removed_human_n = (
                len(removed_by_human) if is_all else removed_human_groups[group]
            )
            missing_final_n = (
                len(source_missing_final)
                if is_all
                else source_missing_final_groups[group]
            )
            writer.writerow(
                [
                    group,
                    source_n,
                    before_n,
                    classifier_n,
                    absent_classifier_n,
                    f"{percent(absent_classifier_n, source_n):.4f}",
                    exact_removed_n,
                    exact_removed_pct,
                    human_n,
                    removed_human_n,
                    f"{percent(removed_human_n, classifier_n):.4f}",
                    f"{percent(source_n - missing_final_n, source_n):.4f}",
                ]
            )

        write_row("ALL", len(source_keys), len(classifier_keys), len(human_keys))
        for group in groups:
            write_row(
                group,
                source_groups[group],
                classifier_groups[group],
                human_groups[group],
            )

    non_jpg_total = len(source_non_jpg) + len(classifier_non_jpg) + len(human_non_jpg)
    if before is not None:
        non_jpg_total += len(before_non_jpg)

    print("\nVALIDATION")
    print(f"Demographic folders found in source: {len(source_groups)} (expected 8)")
    print(f"After-human files absent from classifier folder: {len(human_extras):,}")
    print(f"Classifier files absent from source tree:        {len(classifier_extras):,}")
    print(f"Non-JPG image files across scanned folders:      {non_jpg_total:,}")
    if len(source_groups) != EXPECTED_GROUPS:
        print("WARNING: source demographic-folder count is not 8.")
    if len(source_keys) != EXPECTED_TOTAL:
        print("WARNING: source image count is not 16,000.")
    if human_extras:
        print("WARNING: human folder is not a strict subset of classifier folder.")
    if classifier_extras:
        print("WARNING: some classifier relative names were not found in source.")

    print(f"\nCSV summary:          {summary_path}")
    print(f"Human-removed files:  {removed_path}")


if __name__ == "__main__":
    main()
