#!/usr/bin/env python3
"""Summarize BFW image attrition and identity-level coverage.

The original BFW directory defines the full identity universe.  Three
downstream BFW_Pairs directories are compared by relative file name:

  processed_root   aligned/inverted source--reconstruction pairs
  classifier_root  pairs retained by the automatic demographic screen
  human_root       pairs retained by the human evaluator

The script prints overall and per-demographic summaries and writes two CSV
files containing the same aggregate results plus one row per identity.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path


JPG_SUFFIXES = {".jpg", ".jpeg"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def natural_key(text: str):
    """Sort strings so that image2 comes before image10."""
    return [
        (0, int(piece)) if piece.isdigit() else (1, piece.casefold())
        for piece in re.split(r"(\d+)", text)
    ]


def jpg_files(root: Path):
    return sorted(
        (p for p in root.rglob("*")
         if p.is_file() and p.suffix.casefold() in JPG_SUFFIXES),
        key=lambda p: natural_key(p.relative_to(root).as_posix()),
    )


def image_files_not_dot_jpg(root: Path):
    return sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.casefold() in IMAGE_SUFFIXES
        and p.suffix.casefold() != ".jpg"
    )


def identity_key_from_relative(rel: Path):
    if len(rel.parts) < 3:
        return None
    return rel.parts[0], rel.parts[1]


def image_key_from_relative(rel: Path):
    """Match files by demographic/identity/name, ignoring JPG suffix."""
    identity = identity_key_from_relative(rel)
    if identity is None:
        return None
    within_identity = Path(*rel.parts[2:]).with_suffix("").as_posix()
    return identity[0], identity[1], within_identity


def load_source(source_root: Path):
    identities = set()
    source_keys = set()
    source_files_by_identity = defaultdict(list)
    malformed = []

    for path in jpg_files(source_root):
        rel = path.relative_to(source_root)
        identity = identity_key_from_relative(rel)
        image_key = image_key_from_relative(rel)
        if identity is None or image_key is None:
            malformed.append(rel.as_posix())
            continue
        identities.add(identity)
        if image_key in source_keys:
            raise RuntimeError(f"Duplicate source image key: {image_key}")
        source_keys.add(image_key)
        source_files_by_identity[identity].append((rel, image_key))

    # Include empty identity directories, if any.
    for demographic_dir in sorted(p for p in source_root.iterdir() if p.is_dir()):
        for identity_dir in sorted(p for p in demographic_dir.iterdir() if p.is_dir()):
            identities.add((demographic_dir.name, identity_dir.name))

    source_batch = {}
    for identity, items in source_files_by_identity.items():
        items.sort(key=lambda item: natural_key(item[0].as_posix()))
        for position, (_, image_key) in enumerate(items, start=1):
            if position <= 10:
                batch = "images_1_10"
            elif position <= 20:
                batch = "images_11_20"
            else:
                batch = "images_21_plus"
            source_batch[image_key] = batch

    return (
        identities,
        source_keys,
        source_batch,
        malformed,
        image_files_not_dot_jpg(source_root),
    )


def load_stage(stage_name: str, root: Path, source_identities, source_keys):
    keys = set()
    malformed = []
    duplicates = []

    for path in jpg_files(root):
        rel = path.relative_to(root)
        key = image_key_from_relative(rel)
        if key is None:
            malformed.append(rel.as_posix())
            continue
        if key in keys:
            duplicates.append(rel.as_posix())
        keys.add(key)

    counts = Counter((key[0], key[1]) for key in keys)
    unexpected_identities = sorted(
        set(counts) - source_identities,
        key=lambda x: (natural_key(x[0]), natural_key(x[1])),
    )
    unknown_images = keys - source_keys

    return {
        "name": stage_name,
        "root": root,
        "keys": keys,
        "counts": counts,
        "malformed": malformed,
        "duplicates": duplicates,
        "unexpected_identities": unexpected_identities,
        "unknown_images": unknown_images,
        "non_dot_jpg_images": image_files_not_dot_jpg(root),
    }


def identity_distribution(identities, counts):
    values = [counts.get(identity, 0) for identity in identities]
    return {
        "zero": sum(value == 0 for value in values),
        "one": sum(value == 1 for value in values),
        "two": sum(value == 2 for value in values),
        "more_than_two": sum(value > 2 for value in values),
        "at_least_two": sum(value >= 2 for value in values),
    }


def counts_for_source_batch(stage_keys, source_batch, batch_name):
    return Counter(
        key[:2] for key in stage_keys if source_batch.get(key) == batch_name
    )


def pct(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else 0.0


def demographic_rows(identities, stages, source_batch):
    demographics = sorted({identity[0] for identity in identities}, key=natural_key)
    rows = []
    for demographic in demographics:
        demo_ids = sorted(
            (identity for identity in identities if identity[0] == demographic),
            key=lambda x: natural_key(x[1]),
        )
        human_counts = stages["human"]["counts"]
        dist = identity_distribution(demo_ids, human_counts)
        first10_human_counts = counts_for_source_batch(
            stages["human"]["keys"], source_batch, "images_1_10"
        )
        first10_dist = identity_distribution(demo_ids, first10_human_counts)

        processed_n = sum(stages["processed"]["counts"].get(i, 0) for i in demo_ids)
        classifier_n = sum(stages["classifier"]["counts"].get(i, 0) for i in demo_ids)
        human_n = sum(human_counts.get(i, 0) for i in demo_ids)

        rows.append({
            "demographic": demographic,
            "identities": len(demo_ids),
            "processed_images": processed_n,
            "classifier_pass_images": classifier_n,
            "human_retained_images": human_n,
            "classifier_not_retained": processed_n - classifier_n,
            "human_not_retained": classifier_n - human_n,
            "classifier_pass_pct_of_processed": pct(classifier_n, processed_n),
            "human_keep_pct_of_classifier": pct(human_n, classifier_n),
            "human_keep_pct_of_processed": pct(human_n, processed_n),
            "first10_human_identity_0": first10_dist["zero"],
            "first10_human_identity_1": first10_dist["one"],
            "first10_human_identity_2": first10_dist["two"],
            "first10_human_identity_gt2": first10_dist["more_than_two"],
            "first10_targeted_lt2": first10_dist["zero"] + first10_dist["one"],
            "human_identity_0": dist["zero"],
            "human_identity_1": dist["one"],
            "human_identity_2": dist["two"],
            "human_identity_gt2": dist["more_than_two"],
            "human_identity_ge2": dist["at_least_two"],
            "human_identity_ge2_pct": pct(dist["at_least_two"], len(demo_ids)),
        })
    return rows


def print_table(headers, rows):
    widths = [len(header) for header in headers]
    rendered = []
    for row in rows:
        values = [str(row.get(header, "")) for header in headers]
        rendered.append(values)
        widths = [max(width, len(value)) for width, value in zip(widths, values)]

    print("  ".join(header.ljust(width) for header, width in zip(headers, widths)))
    print("  ".join("-" * width for width in widths))
    for values in rendered:
        print("  ".join(value.ljust(width) for value, width in zip(values, widths)))


def write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Report BFW attrition and identities with 0/1/2 usable images."
    )
    parser.add_argument(
        "--source-root", type=Path,
        default=Path("/home/sadegh/Original/BFW"),
    )
    parser.add_argument(
        "--processed-root", type=Path,
        default=Path("/home/sadegh/Demographic_Preserving/BFWsubset_data/BFW_Pairs"),
    )
    parser.add_argument(
        "--classifier-root", type=Path,
        default=Path("/home/sadegh/Demographic_Preserving/BFWsubset_data_preserved/BFW_Pairs"),
    )
    parser.add_argument(
        "--human-root", type=Path,
        default=Path("/home/sadegh/Demographic_Preserving/BFWsubset/BFW_Pairs"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("bfw_attrition_report"),
    )
    args = parser.parse_args()

    roots = {
        "source": args.source_root.expanduser().resolve(),
        "processed": args.processed_root.expanduser().resolve(),
        "classifier": args.classifier_root.expanduser().resolve(),
        "human": args.human_root.expanduser().resolve(),
    }
    for label, root in roots.items():
        if not root.is_dir():
            raise SystemExit(f"[ERROR] {label} directory does not exist: {root}")

    (
        identities,
        source_keys,
        source_batch,
        source_malformed,
        source_non_dot_jpg,
    ) = load_source(roots["source"])
    if not identities:
        raise SystemExit(f"[ERROR] No identities found under {roots['source']}")

    stages = {
        "processed": load_stage(
            "processed/inverted", roots["processed"], identities, source_keys
        ),
        "classifier": load_stage(
            "classifier-passed", roots["classifier"], identities, source_keys
        ),
        "human": load_stage(
            "human-retained", roots["human"], identities, source_keys
        ),
    }

    demographics = sorted({identity[0] for identity in identities}, key=natural_key)
    print("BFW ATTRITION AND IDENTITY-COVERAGE REPORT")
    print("=" * 80)
    print(f"Source root:      {roots['source']}")
    print(f"Processed root:   {roots['processed']}")
    print(f"Classifier root:  {roots['classifier']}")
    print(f"Human root:       {roots['human']}")
    print(f"Demographics:     {len(demographics)}")
    print(f"Identities:       {len(identities)}")
    print(f"Source JPG files: {len(source_keys)}")

    source_counts = Counter(key[:2] for key in source_keys)
    source_count_dist = Counter(source_counts.get(identity, 0) for identity in identities)
    print("Source images per identity: " + ", ".join(
        f"{count} image(s): {number} identities"
        for count, number in sorted(source_count_dist.items())
    ))

    print("\nOVERALL STAGE SUMMARY")
    overall_rows = []
    for stage_key in ("processed", "classifier", "human"):
        stage = stages[stage_key]
        dist = identity_distribution(identities, stage["counts"])
        overall_rows.append({
            "stage": stage["name"],
            "images": len(stage["keys"]),
            "id_0": dist["zero"],
            "id_1": dist["one"],
            "id_2": dist["two"],
            "id_gt2": dist["more_than_two"],
            "id_ge2": dist["at_least_two"],
            "id_ge2_pct": f"{pct(dist['at_least_two'], len(identities)):.2f}%",
        })
    print_table(
        ["stage", "images", "id_0", "id_1", "id_2", "id_gt2", "id_ge2", "id_ge2_pct"],
        overall_rows,
    )

    print("\nIMAGE ATTRITION BETWEEN FOLDERS")
    transitions = [
        ("processed -> classifier", stages["processed"], stages["classifier"]),
        ("classifier -> human", stages["classifier"], stages["human"]),
    ]
    attrition_rows = []
    for label, before, after in transitions:
        not_in_next = before["keys"] - after["keys"]
        added_in_next = after["keys"] - before["keys"]
        attrition_rows.append({
            "transition": label,
            "before": len(before["keys"]),
            "after": len(after["keys"]),
            "not_in_next": len(not_in_next),
            "not_in_next_pct": f"{pct(len(not_in_next), len(before['keys'])):.2f}%",
            "unexpected_added": len(added_in_next),
        })
    print_table(
        ["transition", "before", "after", "not_in_next", "not_in_next_pct", "unexpected_added"],
        attrition_rows,
    )

    print("\nFILES BY SOURCE POSITION")
    batch_rows = []
    for stage_key in ("processed", "classifier", "human"):
        stage = stages[stage_key]
        batch_counts = Counter(source_batch.get(key, "unknown") for key in stage["keys"])
        batch_rows.append({
            "stage": stage["name"],
            "images_1_10": batch_counts["images_1_10"],
            "images_11_20": batch_counts["images_11_20"],
            "images_21_plus": batch_counts["images_21_plus"],
            "unknown": batch_counts["unknown"],
        })
    print_table(
        ["stage", "images_1_10", "images_11_20", "images_21_plus", "unknown"],
        batch_rows,
    )

    demo_rows = demographic_rows(identities, stages, source_batch)
    printable_demo_rows = []
    for row in demo_rows:
        printable_demo_rows.append({
            "demographic": row["demographic"],
            "ids": row["identities"],
            "processed": row["processed_images"],
            "classifier": row["classifier_pass_images"],
            "human": row["human_retained_images"],
            "cls_keep_pct": f"{row['classifier_pass_pct_of_processed']:.2f}%",
            "human_keep_pct": f"{row['human_keep_pct_of_classifier']:.2f}%",
            "id_0": row["human_identity_0"],
            "id_1": row["human_identity_1"],
            "id_2": row["human_identity_2"],
            "id_gt2": row["human_identity_gt2"],
            "id_ge2_pct": f"{row['human_identity_ge2_pct']:.2f}%",
        })

    print("\nPER-DEMOGRAPHIC FINAL COVERAGE")
    print_table(
        ["demographic", "ids", "processed", "classifier", "human",
         "cls_keep_pct", "human_keep_pct", "id_0", "id_1", "id_2",
         "id_gt2", "id_ge2_pct"],
        printable_demo_rows,
    )

    print("\nFIRST-PASS HUMAN COVERAGE AND SECOND-PASS TARGETS")
    first_pass_rows = []
    for row in demo_rows:
        first_pass_rows.append({
            "demographic": row["demographic"],
            "ids": row["identities"],
            "id_0": row["first10_human_identity_0"],
            "id_1": row["first10_human_identity_1"],
            "id_2": row["first10_human_identity_2"],
            "id_gt2": row["first10_human_identity_gt2"],
            "target_lt2": row["first10_targeted_lt2"],
        })
    first10_counts = counts_for_source_batch(
        stages["human"]["keys"], source_batch, "images_1_10"
    )
    first10_dist = identity_distribution(identities, first10_counts)
    first_pass_rows.append({
        "demographic": "TOTAL",
        "ids": len(identities),
        "id_0": first10_dist["zero"],
        "id_1": first10_dist["one"],
        "id_2": first10_dist["two"],
        "id_gt2": first10_dist["more_than_two"],
        "target_lt2": first10_dist["zero"] + first10_dist["one"],
    })
    print_table(
        ["demographic", "ids", "id_0", "id_1", "id_2", "id_gt2", "target_lt2"],
        first_pass_rows,
    )

    eligible_second_pass_ids = {
        identity for identity in identities if first10_counts.get(identity, 0) < 2
    }
    observed_second_pass_keys = {
        key for key in stages["processed"]["keys"]
        if source_batch.get(key) == "images_11_20"
    }
    observed_second_pass_ids = {key[:2] for key in observed_second_pass_keys}
    ineligible_second_pass_keys = {
        key for key in observed_second_pass_keys
        if key[:2] not in eligible_second_pass_ids
    }
    print("\nSECOND-PASS SELECTION CHECK")
    print(f"Identities eligible after first-pass human review (<2): "
          f"{len(eligible_second_pass_ids)}")
    print(f"Identities with observed images 11-20 in processed pairs: "
          f"{len(observed_second_pass_ids)}")
    print(f"Observed processed images from positions 11-20: "
          f"{len(observed_second_pass_keys)}")
    print(f"Positions 11-20 processed for identities not eligible: "
          f"{len(ineligible_second_pass_keys)}")

    identity_rows = []
    for demographic, identity in sorted(
        identities, key=lambda x: (natural_key(x[0]), natural_key(x[1]))
    ):
        identity_key = (demographic, identity)
        human_keys = {
            key for key in stages["human"]["keys"] if key[:2] == identity_key
        }
        first10_processed = sum(
            key[:2] == identity_key and source_batch.get(key) == "images_1_10"
            for key in stages["processed"]["keys"]
        )
        second10_processed = sum(
            key[:2] == identity_key and source_batch.get(key) == "images_11_20"
            for key in stages["processed"]["keys"]
        )
        first10_classifier = sum(
            key[:2] == identity_key and source_batch.get(key) == "images_1_10"
            for key in stages["classifier"]["keys"]
        )
        second10_classifier = sum(
            key[:2] == identity_key and source_batch.get(key) == "images_11_20"
            for key in stages["classifier"]["keys"]
        )
        batch_counts = Counter(source_batch.get(key, "unknown") for key in human_keys)
        human_n = len(human_keys)
        status = "0" if human_n == 0 else "1" if human_n == 1 else "2" if human_n == 2 else ">2"
        first10_human_n = batch_counts["images_1_10"]
        identity_rows.append({
            "demographic": demographic,
            "identity": identity,
            "source_jpg": source_counts.get(identity_key, 0),
            "processed_pairs": stages["processed"]["counts"].get(identity_key, 0),
            "classifier_pass_pairs": stages["classifier"]["counts"].get(identity_key, 0),
            "human_retained_pairs": human_n,
            "processed_from_images_1_10": first10_processed,
            "processed_from_images_11_20": second10_processed,
            "classifier_from_images_1_10": first10_classifier,
            "classifier_from_images_11_20": second10_classifier,
            "human_from_images_1_10": batch_counts["images_1_10"],
            "human_from_images_11_20": batch_counts["images_11_20"],
            "human_from_images_21_plus": batch_counts["images_21_plus"],
            "needed_second_pass_after_first10": "yes" if first10_human_n < 2 else "no",
            "usable_image_status": status,
        })

    output_dir = args.output_dir.expanduser().resolve()
    write_csv(
        output_dir / "bfw_identity_counts.csv",
        identity_rows,
        list(identity_rows[0].keys()),
    )
    write_csv(
        output_dir / "bfw_by_demographic.csv",
        demo_rows,
        list(demo_rows[0].keys()),
    )
    write_csv(
        output_dir / "bfw_overall_stages.csv",
        overall_rows,
        list(overall_rows[0].keys()),
    )
    write_csv(
        output_dir / "bfw_files_by_source_position.csv",
        batch_rows,
        list(batch_rows[0].keys()),
    )

    print("\nVALIDATION")
    validation_issues = 0
    if source_malformed:
        validation_issues += len(source_malformed)
        print(f"[WARN] Source JPGs with fewer than 3 path components: {len(source_malformed)}")
    if source_non_dot_jpg:
        validation_issues += len(source_non_dot_jpg)
        print(f"[WARN] Source image files not ending in .jpg: {len(source_non_dot_jpg)}")
    for stage in stages.values():
        if stage["malformed"]:
            validation_issues += len(stage["malformed"])
            print(f"[WARN] {stage['name']}: malformed paths = {len(stage['malformed'])}")
        if stage["duplicates"]:
            validation_issues += len(stage["duplicates"])
            print(f"[WARN] {stage['name']}: duplicate normalized keys = {len(stage['duplicates'])}")
        if stage["unexpected_identities"]:
            validation_issues += len(stage["unexpected_identities"])
            print(f"[WARN] {stage['name']}: identities absent from source = "
                  f"{len(stage['unexpected_identities'])}")
        if stage["unknown_images"]:
            validation_issues += len(stage["unknown_images"])
            print(f"[WARN] {stage['name']}: file names absent from source = "
                  f"{len(stage['unknown_images'])}")
        if stage["non_dot_jpg_images"]:
            validation_issues += len(stage["non_dot_jpg_images"])
            print(f"[WARN] {stage['name']}: image files not ending in .jpg = "
                  f"{len(stage['non_dot_jpg_images'])}")

    if validation_issues == 0:
        print("OK: no malformed, duplicate, or source-unmatched paths found.")

    if ineligible_second_pass_keys:
        print("[WARN] Some positions 11-20 were processed for identities that already")
        print("       had at least two human-retained images from positions 1-10.")

    if len(demographics) != 8:
        print(f"[WARN] Expected 8 demographic folders but found {len(demographics)}.")
    for demographic in demographics:
        demo_id_count = sum(identity[0] == demographic for identity in identities)
        if demo_id_count != 100:
            print(f"[WARN] {demographic}: expected 100 identities, found {demo_id_count}.")

    print("\nIMPORTANT INTERPRETATION NOTE")
    print("'Not in next folder' is a neutral folder difference. If newly inverted")
    print("second-pass images have not yet completed classifier or human review,")
    print("do not describe those missing files as rejected; describe them as pending.")
    print(f"\nCSV reports written to: {output_dir}")


if __name__ == "__main__":
    main()
