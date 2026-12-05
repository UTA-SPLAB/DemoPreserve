#!/usr/bin/env python3
"""Audit and materialize the human-retained BFW second-pass subset.

The script compares four pair inventories by relative path:

1. The complete second-pass inversion output (the original second-ten pairs).
2. The standalone pair tree retained by the demographic classifiers.
3. The standalone pair tree retained by the human evaluator.
4. The pair tree inside the classifier-preserved artifact root.

It requires the expected subset relationship

    human <= classifier == preserved-artifact pairs <= original

before copying anything.  It then creates a fresh output root containing only
the human-retained pair paths and their matching BFW source image, aligned
image, reconstruction, and W latent vector.

All paths are compared relative to their pair roots using the required layout
``demographic/identity/file.jpg``.  Image outputs use ``.jpg`` and latent
vectors use ``.npy``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
IMAGE_ARTIFACT_DIRS = ("BFW", "BFW_aligned", "BFW_reconstruct")
LATENT_ARTIFACT_DIR = "BFW_W"
DEFAULT_OUTPUT_PAIRS_DIR = "BFW_Pairs_second10_lowcount"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare original, classifier-retained, and human-retained BFW "
            "second-ten pairs, then copy the complete artifacts selected by "
            "the human evaluator into a fresh dataset root."
        )
    )
    parser.add_argument(
        "--original-pairs",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFWsubset_second10_data/BFW_Pairs"
        ),
    )
    parser.add_argument(
        "--classifier-pairs",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFW_Pairs_second10_lowcount_after_classifier"
        ),
    )
    parser.add_argument(
        "--human-pairs",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFW_Pairs_second10_lowcount_after_human"
        ),
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFWsubset_second10_data_preserved"
        ),
        help=(
            "Classifier-preserved root containing BFW, BFW_aligned, "
            "BFW_reconstruct, BFW_W, and its retained pair folder."
        ),
    )
    parser.add_argument(
        "--artifact-pairs-subdir",
        default="auto",
        help=(
            "Pair folder inside --artifact-root. 'auto' tries "
            "BFW_Pairs_second10_lowcount and then BFW_Pairs."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFWsubset_second10_data_after_human"
        ),
    )
    parser.add_argument(
        "--output-pairs-subdir",
        default=DEFAULT_OUTPUT_PAIRS_DIR,
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "bfw_second10_comparison_report"
        ),
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="Used only if a non-JPG artifact must be converted to JPG.",
    )
    parser.add_argument(
        "--skip-content-verification",
        action="store_true",
        help=(
            "Skip SHA-256 checks between classifier/human copies and between "
            "the standalone classifier tree and preserved-root pair tree."
        ),
    )
    parser.add_argument(
        "--materialize",
        action="store_true",
        help=(
            "After every audit check passes, create the final dataset. Without "
            "this flag the script only compares the trees and writes reports."
        ),
    )
    return parser.parse_args()


def canonical_relative(relative: Path) -> Path:
    """Validate and normalize demographic/identity/file.jpg."""
    if len(relative.parts) != 3:
        raise ValueError(
            "expected demographic/identity/file.jpg, received "
            f"{relative.as_posix()}"
        )
    if relative.suffix.casefold() != ".jpg":
        raise ValueError(f"expected a .jpg pair, received {relative.as_posix()}")
    return relative.with_suffix(".jpg")


def inventory_pairs(root: Path, label: str) -> dict[Path, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"{label} pair directory does not exist: {root}")

    inventory: dict[Path, Path] = {}
    invalid: list[str] = []

    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.casefold() not in IMAGE_EXTENSIONS:
            continue
        relative = path.relative_to(root)
        try:
            key = canonical_relative(relative)
        except ValueError as error:
            invalid.append(str(error))
            continue
        previous = inventory.get(key)
        if previous is not None:
            invalid.append(
                f"duplicate canonical path {key.as_posix()}: {previous} and {path}"
            )
            continue
        inventory[key] = path

    if invalid:
        examples = "\n".join(f"  {item}" for item in invalid[:25])
        raise RuntimeError(
            f"{label} contains {len(invalid)} invalid pair path(s):\n{examples}"
        )
    if not inventory:
        raise RuntimeError(f"{label} contains no JPG pair files: {root}")
    return inventory


def resolve_artifact_pairs(root: Path, requested: str) -> Path:
    if requested != "auto":
        candidate = root / requested
        if not candidate.is_dir():
            raise FileNotFoundError(f"artifact pair directory not found: {candidate}")
        return candidate

    for name in (DEFAULT_OUTPUT_PAIRS_DIR, "BFW_Pairs"):
        candidate = root / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"No pair folder found under {root}; tried "
        f"{DEFAULT_OUTPUT_PAIRS_DIR} and BFW_Pairs"
    )


def group_counts(paths: set[Path]) -> Counter:
    return Counter(path.parts[0] for path in paths)


def identity_distribution(paths: set[Path], identity_universe: set[tuple[str, str]]):
    counts = Counter((path.parts[0], path.parts[1]) for path in paths)
    return Counter(counts.get(identity, 0) for identity in identity_universe)


def percent(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "N/A"
    return f"{100.0 * numerator / denominator:.2f}%"


def write_path_list(path: Path, values: set[Path]) -> None:
    path.write_text(
        "".join(f"{value.as_posix()}\n" for value in sorted(values)),
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_content(
    left: dict[Path, Path],
    right: dict[Path, Path],
    common: set[Path],
) -> set[Path]:
    mismatches = set()
    for relative in sorted(common):
        if sha256(left[relative]) != sha256(right[relative]):
            mismatches.add(relative)
    return mismatches


def write_reports(
    report_dir: Path,
    original: dict[Path, Path],
    classifier: dict[Path, Path],
    human: dict[Path, Path],
    preserved: dict[Path, Path],
    classifier_human_content_mismatches: set[Path],
    classifier_preserved_content_mismatches: set[Path],
) -> tuple[bool, str]:
    report_dir.mkdir(parents=True, exist_ok=True)

    original_set = set(original)
    classifier_set = set(classifier)
    human_set = set(human)
    preserved_set = set(preserved)

    removed_by_classifier = original_set - classifier_set
    removed_by_human = classifier_set - human_set
    classifier_not_original = classifier_set - original_set
    human_not_classifier = human_set - classifier_set
    preserved_not_classifier = preserved_set - classifier_set
    classifier_not_preserved = classifier_set - preserved_set

    write_path_list(report_dir / "removed_by_classifier.txt", removed_by_classifier)
    write_path_list(report_dir / "removed_by_human.txt", removed_by_human)
    write_path_list(report_dir / "classifier_not_in_original.txt", classifier_not_original)
    write_path_list(report_dir / "human_not_in_classifier.txt", human_not_classifier)
    write_path_list(
        report_dir / "preserved_pairs_not_in_classifier.txt",
        preserved_not_classifier,
    )
    write_path_list(
        report_dir / "classifier_not_in_preserved_pairs.txt",
        classifier_not_preserved,
    )
    write_path_list(
        report_dir / "content_mismatch_classifier_vs_human.txt",
        classifier_human_content_mismatches,
    )
    write_path_list(
        report_dir / "content_mismatch_classifier_vs_preserved.txt",
        classifier_preserved_content_mismatches,
    )

    union = original_set | classifier_set | human_set | preserved_set
    with (report_dir / "path_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = [
            "relative_path",
            "in_original",
            "after_classifier",
            "after_human",
            "in_preserved_root_pairs",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for relative in sorted(union):
            writer.writerow(
                {
                    "relative_path": relative.as_posix(),
                    "in_original": int(relative in original_set),
                    "after_classifier": int(relative in classifier_set),
                    "after_human": int(relative in human_set),
                    "in_preserved_root_pairs": int(relative in preserved_set),
                }
            )

    all_demographics = sorted(
        {path.parts[0] for path in original_set | classifier_set | human_set}
    )
    original_counts = group_counts(original_set)
    classifier_counts = group_counts(classifier_set)
    human_counts = group_counts(human_set)

    demographic_csv = report_dir / "comparison_by_demographic.csv"
    with demographic_csv.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "demographic",
            "original_pairs",
            "after_classifier",
            "removed_by_classifier",
            "classifier_retention_pct",
            "after_human",
            "removed_by_human",
            "human_retention_of_classifier_pct",
            "final_retention_of_original_pct",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for demographic in all_demographics:
            original_count = original_counts[demographic]
            classifier_count = classifier_counts[demographic]
            human_count = human_counts[demographic]
            writer.writerow(
                {
                    "demographic": demographic,
                    "original_pairs": original_count,
                    "after_classifier": classifier_count,
                    "removed_by_classifier": original_count - classifier_count,
                    "classifier_retention_pct": percent(
                        classifier_count, original_count
                    ),
                    "after_human": human_count,
                    "removed_by_human": classifier_count - human_count,
                    "human_retention_of_classifier_pct": percent(
                        human_count, classifier_count
                    ),
                    "final_retention_of_original_pct": percent(
                        human_count, original_count
                    ),
                }
            )

    identity_universe = {
        (path.parts[0], path.parts[1]) for path in original_set
    }
    distributions = {
        "original": identity_distribution(original_set, identity_universe),
        "after_classifier": identity_distribution(classifier_set, identity_universe),
        "after_human": identity_distribution(human_set, identity_universe),
    }

    subset_ok = not (
        classifier_not_original
        or human_not_classifier
        or preserved_not_classifier
        or classifier_not_preserved
        or classifier_human_content_mismatches
        or classifier_preserved_content_mismatches
    )

    lines = [
        "BFW SECOND-TEN PAIR COMPARISON",
        "=" * 72,
        f"Original second-ten pairs:             {len(original_set):,}",
        f"After classifier:                      {len(classifier_set):,}",
        f"Removed by classifier:                 {len(removed_by_classifier):,} "
        f"({percent(len(removed_by_classifier), len(original_set))})",
        f"After human evaluation:                {len(human_set):,}",
        f"Removed by human evaluator:            {len(removed_by_human):,} "
        f"({percent(len(removed_by_human), len(classifier_set))} of classifier-passed)",
        f"Final retention from original:          {len(human_set):,} "
        f"({percent(len(human_set), len(original_set))})",
        "",
        "SUBSET VALIDATION",
        f"Classifier paths absent from original:  {len(classifier_not_original):,}",
        f"Human paths absent from classifier:     {len(human_not_classifier):,}",
        f"Preserved-root pairs not classifier:    {len(preserved_not_classifier):,}",
        f"Classifier paths absent from preserved: {len(classifier_not_preserved):,}",
        f"Subset validation:                      {'PASS' if subset_ok else 'FAIL'}",
        "",
        "IDENTITY IMAGE-COUNT DISTRIBUTIONS",
    ]
    for stage, distribution in distributions.items():
        rendered = ", ".join(
            f"{identity_count} identities with {image_count} image(s)"
            for image_count, identity_count in sorted(distribution.items())
        )
        lines.append(f"{stage}: {rendered}")

    lines.extend(
        [
            "",
            "OPTIONAL BYTE-CONTENT CHECK",
            "Classifier/human mismatches among common paths: "
            f"{len(classifier_human_content_mismatches):,}",
            "Classifier/preserved-root mismatches among common paths: "
            f"{len(classifier_preserved_content_mismatches):,}",
            "",
            f"Per-demographic CSV: {demographic_csv}",
        ]
    )
    summary = "\n".join(lines) + "\n"
    (report_dir / "comparison_summary.txt").write_text(summary, encoding="utf-8")
    return subset_ok, summary


def find_image_artifact(root: Path, subdir: str, relative_jpg: Path) -> Path:
    base = root / subdir / relative_jpg
    if base.is_file():
        return base
    stem = base.with_suffix("")
    hits = [Path(f"{stem}{extension}") for extension in IMAGE_EXTENSIONS]
    hits = [path for path in hits if path.is_file()]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise FileNotFoundError(f"Missing {subdir} artifact: {relative_jpg}")
    raise RuntimeError(
        f"Multiple {subdir} image artifacts share the stem {relative_jpg}: "
        + ", ".join(str(path) for path in hits)
    )


def save_image_as_jpg(source: Path, destination: Path, quality: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix.casefold() == ".jpg":
        shutil.copy2(source, destination)
        return
    with Image.open(source) as opened:
        opened.convert("RGB").save(
            destination,
            format="JPEG",
            quality=quality,
            subsampling=0,
        )


def build_copy_plan(
    human: dict[Path, Path], artifact_root: Path
) -> list[dict[str, object]]:
    plan = []
    missing = []
    for relative in sorted(human):
        row: dict[str, object] = {
            "relative": relative,
            "pair": human[relative],
        }
        for subdir in IMAGE_ARTIFACT_DIRS:
            try:
                row[subdir] = find_image_artifact(
                    artifact_root, subdir, relative
                )
            except (FileNotFoundError, RuntimeError) as error:
                missing.append(str(error))
        latent = artifact_root / LATENT_ARTIFACT_DIR / relative.with_suffix(".npy")
        if latent.is_file():
            row[LATENT_ARTIFACT_DIR] = latent
        else:
            missing.append(f"Missing {LATENT_ARTIFACT_DIR} artifact: {relative}")
        plan.append(row)

    if missing:
        examples = "\n".join(f"  {item}" for item in missing[:50])
        raise RuntimeError(
            f"Preflight found {len(missing)} missing or ambiguous artifact(s); "
            f"nothing was copied:\n{examples}"
        )
    return plan


def materialize(
    plan: list[dict[str, object]],
    output_root: Path,
    output_pairs_subdir: str,
    jpeg_quality: int,
    filtered_classifier_manifest,
) -> Path:
    if output_root.exists():
        raise FileExistsError(
            f"Output root already exists; use a new path to avoid stale files: "
            f"{output_root}"
        )

    output_root.mkdir(parents=True)
    manifest_path = output_root / "human_selection_manifest.csv"
    manifest_rows = []

    for row in plan:
        relative = row["relative"]
        assert isinstance(relative, Path)

        pair_source = row["pair"]
        assert isinstance(pair_source, Path)
        save_image_as_jpg(
            pair_source,
            output_root / output_pairs_subdir / relative,
            jpeg_quality,
        )

        for subdir in IMAGE_ARTIFACT_DIRS:
            source = row[subdir]
            assert isinstance(source, Path)
            save_image_as_jpg(
                source,
                output_root / subdir / relative,
                jpeg_quality,
            )

        latent_source = row[LATENT_ARTIFACT_DIR]
        assert isinstance(latent_source, Path)
        latent_destination = (
            output_root / LATENT_ARTIFACT_DIR / relative.with_suffix(".npy")
        )
        latent_destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(latent_source, latent_destination)

        manifest_rows.append(
            {
                "relative_path": relative.as_posix(),
                "demographic": relative.parts[0],
                "identity": relative.parts[1],
                "filename": relative.name,
                "pair_source": str(pair_source),
                "source_image": str(row["BFW"]),
                "aligned_image": str(row["BFW_aligned"]),
                "reconstruction": str(row["BFW_reconstruct"]),
                "latent_vector": str(latent_source),
            }
        )

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "relative_path",
            "demographic",
            "identity",
            "filename",
            "pair_source",
            "source_image",
            "aligned_image",
            "reconstruction",
            "latent_vector",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    if filtered_classifier_manifest is not None:
        fieldnames, retained_rows = filtered_classifier_manifest
        with (output_root / "demographic_filter_manifest.csv").open(
            "w", newline="", encoding="utf-8"
        ) as dst:
            writer = csv.DictWriter(dst, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(retained_rows)

    return manifest_path


def load_filtered_classifier_manifest(
    artifact_root: Path,
    selected: set[Path],
):
    """Preflight and filter the classifier CSV before creating output files."""
    classifier_manifest = artifact_root / "demographic_filter_manifest.csv"
    if not classifier_manifest.is_file():
        print(
            f"[WARN] Classifier manifest not found: {classifier_manifest}",
            file=sys.stderr,
            flush=True,
        )
        return None

    selected_strings = {path.as_posix() for path in selected}
    with classifier_manifest.open("r", newline="", encoding="utf-8-sig") as src:
        reader = csv.DictReader(src)
        if not reader.fieldnames or "relative_path" not in reader.fieldnames:
            raise RuntimeError(
                f"Classifier manifest has no relative_path column: "
                f"{classifier_manifest}"
            )
        retained_rows = [
            row
            for row in reader
            if Path(row["relative_path"]).with_suffix(".jpg").as_posix()
            in selected_strings
        ]
        found = {
            Path(row["relative_path"]).with_suffix(".jpg").as_posix()
            for row in retained_rows
        }
        if found != selected_strings:
            raise RuntimeError(
                "Classifier manifest is missing "
                f"{len(selected_strings - found)} human-selected path(s)"
            )
        return list(reader.fieldnames), retained_rows


def is_within(candidate: Path, parent: Path) -> bool:
    try:
        candidate.relative_to(parent)
        return True
    except ValueError:
        return False


def verify_output(
    output_root: Path,
    output_pairs_subdir: str,
    expected: set[Path],
) -> None:
    pair_output = inventory_pairs(
        output_root / output_pairs_subdir,
        "new human-retained output",
    )
    if set(pair_output) != expected:
        raise RuntimeError("Output pair inventory does not match human selection")

    for subdir in IMAGE_ARTIFACT_DIRS:
        files = {
            path.relative_to(output_root / subdir)
            for path in (output_root / subdir).rglob("*.jpg")
            if path.is_file()
        }
        if files != expected:
            raise RuntimeError(
                f"Output {subdir} inventory differs from human selection: "
                f"expected {len(expected)}, found {len(files)}"
            )

    latent_files = {
        path.relative_to(output_root / LATENT_ARTIFACT_DIR).with_suffix(".jpg")
        for path in (output_root / LATENT_ARTIFACT_DIR).rglob("*.npy")
        if path.is_file()
    }
    if latent_files != expected:
        raise RuntimeError(
            f"Output {LATENT_ARTIFACT_DIR} inventory differs from human selection: "
            f"expected {len(expected)}, found {len(latent_files)}"
        )


def main() -> None:
    args = parse_args()
    if not 1 <= args.jpeg_quality <= 100:
        raise SystemExit("[ERROR] --jpeg-quality must be between 1 and 100")
    if not args.output_pairs_subdir or "/" in args.output_pairs_subdir:
        raise SystemExit("[ERROR] --output-pairs-subdir must be one folder name")

    original_pairs = args.original_pairs.resolve()
    classifier_pairs = args.classifier_pairs.resolve()
    human_pairs = args.human_pairs.resolve()
    artifact_root = args.artifact_root.resolve()
    output_root = args.output_root.resolve()
    report_dir = args.report_dir.resolve()

    artifact_pairs = resolve_artifact_pairs(
        artifact_root, args.artifact_pairs_subdir
    )

    protected_inputs = (
        original_pairs,
        classifier_pairs,
        human_pairs,
        artifact_root,
    )
    if any(is_within(output_root, source) for source in protected_inputs):
        raise SystemExit(
            "[ERROR] --output-root must not be equal to or nested inside an "
            "input tree"
        )

    print("[INFO] Reading pair inventories...", flush=True)
    original = inventory_pairs(original_pairs, "original second-ten")
    classifier = inventory_pairs(classifier_pairs, "after classifier")
    human = inventory_pairs(human_pairs, "after human evaluation")
    preserved = inventory_pairs(artifact_pairs, "preserved artifact-root")

    classifier_human_content_mismatches: set[Path] = set()
    classifier_preserved_content_mismatches: set[Path] = set()
    if not args.skip_content_verification:
        print("[INFO] SHA-256 checking common pair files...", flush=True)
        classifier_human_content_mismatches = compare_content(
            classifier,
            human,
            set(classifier) & set(human),
        )
        classifier_preserved_content_mismatches = compare_content(
            classifier,
            preserved,
            set(classifier) & set(preserved),
        )

    subset_ok, summary = write_reports(
        report_dir,
        original,
        classifier,
        human,
        preserved,
        classifier_human_content_mismatches,
        classifier_preserved_content_mismatches,
    )
    print(summary, end="", flush=True)
    print(f"[INFO] Comparison reports: {report_dir}", flush=True)

    if not subset_ok:
        raise SystemExit(
            "[ERROR] Pair trees do not satisfy the expected subset relationships. "
            "No dataset was created; inspect the comparison reports."
        )
    if not args.materialize:
        print(
            "[DONE] Audit passed. No dataset was created. Rerun with "
            "--materialize to copy the human-retained artifacts.",
            flush=True,
        )
        return

    print("[INFO] Preflighting corresponding artifacts...", flush=True)
    plan = build_copy_plan(human, artifact_root)
    filtered_classifier_manifest = load_filtered_classifier_manifest(
        artifact_root, set(human)
    )
    manifest_path = materialize(
        plan,
        output_root,
        args.output_pairs_subdir,
        args.jpeg_quality,
        filtered_classifier_manifest,
    )
    verify_output(output_root, args.output_pairs_subdir, set(human))

    print(f"[DONE] Human-retained pairs copied: {len(human):,}", flush=True)
    print(f"[DONE] Output root: {output_root}", flush=True)
    print(f"[DONE] Selection manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as error:
        print(f"[ERROR] {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
