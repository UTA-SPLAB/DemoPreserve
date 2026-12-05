#!/usr/bin/env python3
"""Create the largest balanced, two-photo-per-identity BFW subset.

The input is the combined human-approved BFW dataset. The pair tree is the
authoritative photo inventory. An identity is eligible when it has at least
two retained photos. The automatic target is the smallest eligible identity
count among demographics. Selection uses stable SHA-256 rankings so it is
reproducible for a given seed. The default mode only audits and reports;
--materialize creates the verified five-folder output.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import sys
import uuid
from collections import Counter, defaultdict
from pathlib import Path


IMAGE_DIRS = ("BFW", "BFW_aligned", "BFW_Pairs", "BFW_reconstruct")
LATENT_DIR = "BFW_W"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
REPORT_FILENAMES = (
    "balanced_summary.txt",
    "balanced_eligibility_by_demographic.csv",
    "balanced_identity_manifest.csv",
    "balanced_selection_manifest.csv",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create the maximum balanced BFW subset with exactly two "
            "human-approved JPG photos per identity."
        )
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFWsubset_combined_after_human"
        ),
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/home/sadegh/Original/BFW"),
        help="Original BFW root used to include all 800 identities in the audit.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFWsubset_balanced_82x2_after_human"
        ),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "bfw_balanced_82x2_report"
        ),
    )
    parser.add_argument(
        "--identities-per-demographic",
        type=int,
        default=0,
        help="0 chooses the maximum feasible balanced count automatically.",
    )
    parser.add_argument("--photos-per-identity", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260927)
    parser.add_argument("--expected-demographics", type=int, default=8)
    parser.add_argument("--expected-identities-per-demographic", type=int, default=100)
    parser.add_argument(
        "--expected-auto-target",
        type=int,
        default=82,
        help="Expected automatic target; use 0 to disable this check.",
    )
    parser.add_argument("--skip-expected-count-check", action="store_true")
    parser.add_argument(
        "--materialize",
        action="store_true",
        help="Create the new dataset after the audit and selection checks pass.",
    )
    return parser.parse_args()


def natural_key(value: str):
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", str(value))
    ]


def stable_rank(seed: int, namespace: str, value: str) -> str:
    return hashlib.sha256(f"{seed}|{namespace}|{value}".encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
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
    if file_sha256(source) != file_sha256(destination):
        raise RuntimeError(f"SHA-256 mismatch after copying {source} to {destination}")


def is_within(candidate: Path, parent: Path) -> bool:
    try:
        candidate.relative_to(parent)
        return True
    except ValueError:
        return False


def source_universe(source_root: Path):
    if not source_root.is_dir():
        raise FileNotFoundError(f"Original BFW root does not exist: {source_root}")
    identities = []
    demographic_sizes = {}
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
        identities.extend((demographic_dir.name, subject.name) for subject in subjects)
    if not identities:
        raise RuntimeError(f"No demographic/identity folders found under {source_root}")
    if len(identities) != len(set(identities)):
        raise RuntimeError("Duplicate demographic/identity entries in source universe")
    return identities, demographic_sizes


def image_inventory(root: Path, label: str) -> dict[Path, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"{label} directory does not exist: {root}")
    inventory = {}
    casefolded = {}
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
        folded = canonical.as_posix().casefold()
        if canonical in inventory or folded in casefolded:
            errors.append(f"duplicate or case-colliding path: {relative.as_posix()}")
            continue
        inventory[canonical] = path
        casefolded[folded] = canonical
    if errors:
        rendered = "\n".join(f"  {item}" for item in errors[:40])
        raise RuntimeError(f"{label} has {len(errors)} invalid item(s):\n{rendered}")
    if not inventory:
        raise RuntimeError(f"{label} contains no JPG images: {root}")
    return inventory


def latent_inventory(root: Path, label: str) -> dict[Path, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"{label} directory does not exist: {root}")
    inventory = {}
    casefolded = {}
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
        folded = canonical.as_posix().casefold()
        if canonical in inventory or folded in casefolded:
            errors.append(f"duplicate or case-colliding path: {relative.as_posix()}")
            continue
        inventory[canonical] = path
        casefolded[folded] = canonical
    if errors:
        rendered = "\n".join(f"  {item}" for item in errors[:40])
        raise RuntimeError(f"{label} has {len(errors)} invalid item(s):\n{rendered}")
    if not inventory:
        raise RuntimeError(f"{label} contains no NPY files: {root}")
    return inventory


def audit_input(input_root: Path):
    inventories = {
        subdir: image_inventory(input_root / subdir, subdir)
        for subdir in IMAGE_DIRS
    }
    inventories[LATENT_DIR] = latent_inventory(input_root / LATENT_DIR, LATENT_DIR)
    pair_paths = set(inventories["BFW_Pairs"])
    errors = []
    for subdir, inventory in inventories.items():
        current = set(inventory)
        missing = pair_paths - current
        extra = current - pair_paths
        if missing or extra:
            errors.append(f"{subdir}: {len(missing)} missing, {len(extra)} extra")
    if errors:
        raise RuntimeError(
            "Input artifact inventories do not match BFW_Pairs: " + "; ".join(errors)
        )
    return inventories


def choose_subset(
    pair_paths: set[Path],
    identities: list[tuple[str, str]],
    demographic_sizes: dict[str, int],
    requested_target: int,
    photos_per_identity: int,
    seed: int,
):
    universe = set(identities)
    invalid = {
        path
        for path in pair_paths
        if (path.parts[0], path.parts[1]) not in universe
    }
    if invalid:
        examples = ", ".join(path.as_posix() for path in sorted(invalid)[:10])
        raise RuntimeError(
            f"{len(invalid)} retained paths are outside the original BFW universe: "
            f"{examples}"
        )

    by_identity = defaultdict(list)
    for path in pair_paths:
        by_identity[(path.parts[0], path.parts[1])].append(path)

    demographics = sorted(demographic_sizes, key=natural_key)
    eligible_by_demographic = {}
    for demographic in demographics:
        eligible_by_demographic[demographic] = [
            identity
            for identity in identities
            if identity[0] == demographic
            and len(by_identity.get(identity, ())) >= photos_per_identity
        ]

    maximum_target = min(map(len, eligible_by_demographic.values()))
    target = requested_target or maximum_target
    if target <= 0:
        raise RuntimeError("No positive balanced identity target is feasible")
    if target > maximum_target:
        raise RuntimeError(
            f"Requested {target} identities per demographic, but the maximum "
            f"feasible balanced count is {maximum_target}"
        )

    selected_identities = set()
    selected_paths = set()
    identity_rows = []
    for demographic in demographics:
        eligible = sorted(
            eligible_by_demographic[demographic],
            key=lambda item: (
                stable_rank(seed, "identity", f"{item[0]}/{item[1]}"),
                natural_key(item[1]),
            ),
        )
        chosen_identities = eligible[:target]
        selected_identities.update(chosen_identities)
        for identity in chosen_identities:
            candidates = sorted(
                by_identity[identity],
                key=lambda path: (
                    stable_rank(seed, "photo", path.as_posix()),
                    natural_key(path.name),
                ),
            )
            chosen_photos = candidates[:photos_per_identity]
            if len(chosen_photos) != photos_per_identity:
                raise RuntimeError(f"Internal selection error for {identity}")
            selected_paths.update(chosen_photos)
            identity_rows.append(
                {
                    "demographic": identity[0],
                    "identity": identity[1],
                    "available_human_approved_photos": len(candidates),
                    "selected_photos": photos_per_identity,
                    "identity_selection_hash": stable_rank(
                        seed, "identity", f"{identity[0]}/{identity[1]}"
                    ),
                }
            )

    expected_photos = len(demographics) * target * photos_per_identity
    if len(selected_paths) != expected_photos:
        raise RuntimeError(
            f"Selection produced {len(selected_paths)} paths; expected {expected_photos}"
        )
    return (
        demographics,
        by_identity,
        eligible_by_demographic,
        maximum_target,
        target,
        selected_identities,
        selected_paths,
        identity_rows,
    )


def write_reports(
    report_dir: Path,
    demographics: list[str],
    identities: list[tuple[str, str]],
    by_identity: dict,
    eligible_by_demographic: dict,
    maximum_target: int,
    target: int,
    photos_per_identity: int,
    seed: int,
    selected_paths: set[Path],
    identity_rows: list[dict],
) -> str:
    report_dir.mkdir(parents=True, exist_ok=True)
    eligibility_rows = []
    distribution_lines = []
    for demographic in demographics:
        members = [identity for identity in identities if identity[0] == demographic]
        distribution = Counter(len(by_identity.get(identity, ())) for identity in members)
        eligible = len(eligible_by_demographic[demographic])
        input_photos = sum(len(by_identity.get(identity, ())) for identity in members)
        eligibility_rows.append(
            {
                "demographic": demographic,
                "source_identities": len(members),
                "human_approved_photos": input_photos,
                "eligible_identities_at_least_2_photos": eligible,
                "selected_identities": target,
                "eligible_identities_not_selected": eligible - target,
                "final_photos": target * photos_per_identity,
            }
        )
        rendered = ", ".join(
            f"{distribution.get(count, 0)} identities with {count} image(s)"
            for count in range(max(distribution, default=0) + 1)
        )
        distribution_lines.append(f"{demographic}: {rendered}")

    total_identities = len(demographics) * target
    total_photos = total_identities * photos_per_identity
    summary_lines = [
        "MAXIMUM BALANCED BFW HUMAN-APPROVED SUBSET",
        "=" * 72,
        f"Demographic groups:                  {len(demographics):,}",
        f"Input human-approved photos:         {sum(map(len, by_identity.values())):,}",
        f"Maximum feasible identities/group:  {maximum_target:,}",
        f"Selected identities/group:          {target:,}",
        f"Photos per selected identity:        {photos_per_identity:,}",
        f"Final identities:                    {total_identities:,}",
        f"Final photos:                        {total_photos:,}",
        f"Reproducibility seed:                {seed}",
        "",
        "INPUT FREQUENCY BY DEMOGRAPHIC",
        *distribution_lines,
        "",
        "FINAL BALANCE",
    ]
    for row in eligibility_rows:
        summary_lines.append(
            f"{row['demographic']}: {row['selected_identities']} identities, "
            f"{row['final_photos']} photos"
        )
    summary = "\n".join(summary_lines) + "\n"
    (report_dir / "balanced_summary.txt").write_text(summary, encoding="utf-8")

    with (report_dir / "balanced_eligibility_by_demographic.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(eligibility_rows[0]))
        writer.writeheader()
        writer.writerows(eligibility_rows)

    identity_rows.sort(
        key=lambda row: (
            natural_key(row["demographic"]),
            natural_key(row["identity"]),
        )
    )
    with (report_dir / "balanced_identity_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(identity_rows[0]))
        writer.writeheader()
        writer.writerows(identity_rows)

    selection_rows = [
        {
            "relative_path": path.as_posix(),
            "demographic": path.parts[0],
            "identity": path.parts[1],
            "filename": path.name,
            "seed": seed,
            "photo_selection_hash": stable_rank(seed, "photo", path.as_posix()),
        }
        for path in sorted(selected_paths, key=lambda path: natural_key(path.as_posix()))
    ]
    with (report_dir / "balanced_selection_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selection_rows[0]))
        writer.writeheader()
        writer.writerows(selection_rows)
    return summary


def materialize(
    output_root: Path,
    report_dir: Path,
    inventories: dict[str, dict[Path, Path]],
    selected_paths: set[Path],
    demographics: list[str],
    target: int,
    photos_per_identity: int,
) -> None:
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    staging = output_root.parent / f".{output_root.name}.staging-{uuid.uuid4().hex}"
    try:
        staging.mkdir(parents=True)
        ordered_paths = sorted(
            selected_paths, key=lambda path: natural_key(path.as_posix())
        )
        for relative in ordered_paths:
            for subdir in IMAGE_DIRS:
                copy_verified(
                    inventories[subdir][relative],
                    staging / subdir / relative,
                )
            copy_verified(
                inventories[LATENT_DIR][relative],
                staging / LATENT_DIR / relative.with_suffix(".npy"),
            )
        for filename in REPORT_FILENAMES:
            copy_verified(report_dir / filename, staging / filename)

        output_inventories = audit_input(staging)
        output_paths = set(output_inventories["BFW_Pairs"])
        if output_paths != selected_paths:
            raise RuntimeError("Output selection does not match the manifest")
        counts = Counter((path.parts[0], path.parts[1]) for path in output_paths)
        for demographic in demographics:
            local = {
                identity: count
                for (group, identity), count in counts.items()
                if group == demographic
            }
            if len(local) != target or set(local.values()) != {photos_per_identity}:
                raise RuntimeError(
                    f"Final balance validation failed for {demographic}: "
                    f"{len(local)} identities, counts={sorted(set(local.values()))}"
                )
        if output_root.exists():
            raise FileExistsError(
                f"Output root appeared during the run; refusing to replace it: {output_root}"
            )
        staging.rename(output_root)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def main() -> None:
    args = parse_args()
    if args.photos_per_identity != 2:
        raise ValueError("This workflow requires exactly 2 photos per identity")

    input_root = args.input_root.resolve()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    report_dir = args.report_dir.resolve()
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")
    for protected in (input_root, source_root):
        if is_within(output_root, protected) or is_within(protected, output_root):
            raise RuntimeError("Output root must be separate from every input tree")
    if args.materialize and output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")

    identities, demographic_sizes = source_universe(source_root)
    inventories = audit_input(input_root)
    pair_paths = set(inventories["BFW_Pairs"])
    (
        demographics,
        by_identity,
        eligible_by_demographic,
        maximum_target,
        target,
        selected_identities,
        selected_paths,
        identity_rows,
    ) = choose_subset(
        pair_paths,
        identities,
        demographic_sizes,
        args.identities_per_demographic,
        args.photos_per_identity,
        args.seed,
    )

    mismatches = []
    if not args.skip_expected_count_check:
        if len(demographics) != args.expected_demographics:
            mismatches.append(
                f"expected {args.expected_demographics} demographics, "
                f"found {len(demographics)}"
            )
        for demographic, count in demographic_sizes.items():
            if count != args.expected_identities_per_demographic:
                mismatches.append(
                    f"{demographic}: expected "
                    f"{args.expected_identities_per_demographic} source identities, "
                    f"found {count}"
                )
        if args.identities_per_demographic == 0 and args.expected_auto_target:
            if maximum_target != args.expected_auto_target:
                mismatches.append(
                    f"expected automatic target {args.expected_auto_target}, "
                    f"found {maximum_target}"
                )
    if mismatches:
        raise RuntimeError("Expected-count validation failed: " + "; ".join(mismatches))

    summary = write_reports(
        report_dir,
        demographics,
        identities,
        by_identity,
        eligible_by_demographic,
        maximum_target,
        target,
        args.photos_per_identity,
        args.seed,
        selected_paths,
        identity_rows,
    )
    print(summary, end="", flush=True)
    print(f"[INFO] Reports: {report_dir}", flush=True)

    if not args.materialize:
        print(
            "[DONE] Audit and deterministic selection passed. No dataset was "
            "created. Rerun with --materialize.",
            flush=True,
        )
        return

    materialize(
        output_root,
        report_dir,
        inventories,
        selected_paths,
        demographics,
        target,
        args.photos_per_identity,
    )
    print(f"[DONE] Balanced identities: {len(selected_identities):,}", flush=True)
    print(f"[DONE] Balanced photos: {len(selected_paths):,}", flush=True)
    print(f"[DONE] Balanced dataset: {output_root}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as error:
        print(f"[ERROR] {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
