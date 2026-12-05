#!/usr/bin/env python3
"""Invert BFW images 11-20 only for identities with 0 or 1 retained pair.

This driver reuses the alignment and StyleGAN projection implementation in
invert_bfw_first_two.py. The original BFW dataset supplies the complete identity
list, while the manually filtered BFWsubset/BFW_Pairs tree determines how many
images each identity retained from the previous set.

Selection defaults:
  - Retained-pair threshold: at most 1 image per identity.
  - Source-image block: skip images 1-10, then select images 11-20.
  - Image ordering: natural filename order (2 before 10).
"""

import argparse
import multiprocessing as mp
import sys
from collections import Counter
from pathlib import Path

try:
    import invert_bfw_first_two as base
except ImportError as error:
    raise SystemExit(
        "[ERROR] invert_bfw_first_two.py must be in the same directory as this "
        "script (or otherwise importable)."
    ) from error


def build_retained_inventory(retained_pairs_root: Path, source_root: Path):
    """Build {(demographic, identity): JPG count} with strict path validation."""
    if not retained_pairs_root.is_dir():
        raise FileNotFoundError(
            f"Retained BFW_Pairs directory does not exist: {retained_pairs_root}"
        )

    counts = Counter()
    invalid_paths = []
    non_jpg_images = []

    for path in retained_pairs_root.rglob("*"):
        if not path.is_file() or path.suffix.casefold() not in base.IMG_EXTS:
            continue

        relative = path.relative_to(retained_pairs_root)
        if path.suffix.casefold() != ".jpg":
            non_jpg_images.append(relative.as_posix())
            continue
        if len(relative.parts) != 3:
            invalid_paths.append(relative.as_posix())
            continue

        demographic, subject, _ = relative.parts
        if not (source_root / demographic / subject).is_dir():
            invalid_paths.append(relative.as_posix())
            continue
        counts[(demographic, subject)] += 1

    if non_jpg_images:
        examples = "\n".join(f"  {item}" for item in non_jpg_images[:20])
        raise RuntimeError(
            f"The retained-pairs tree contains {len(non_jpg_images)} non-JPG "
            f"image(s). Convert or remove them before selection:\n{examples}"
        )
    if invalid_paths:
        examples = "\n".join(f"  {item}" for item in invalid_paths[:20])
        raise RuntimeError(
            f"Found {len(invalid_paths)} retained pair path(s) that are not valid "
            f"source identities. Expected demographic/identity/file.jpg:\n{examples}"
        )
    if not counts:
        raise RuntimeError(
            f"No retained JPGs were found below {retained_pairs_root}. Refusing to "
            "treat every BFW identity as zero; verify the path."
        )
    return counts


def select_second_block(
    source_root: Path,
    retained_counts,
    skip_first: int,
    images_per_subject: int,
    max_retained: int,
):
    """Select a source-image block for identities below the retained threshold."""
    if not source_root.is_dir():
        raise FileNotFoundError(f"BFW source directory does not exist: {source_root}")
    if skip_first < 0:
        raise ValueError("--skip-first cannot be negative")
    if images_per_subject < 1:
        raise ValueError("--images-per-subject must be at least 1")
    if max_retained < 0:
        raise ValueError("--max-retained cannot be negative")

    block_end = skip_first + images_per_subject
    selected = []
    demographic_summaries = {}
    subjects_per_demographic = {}
    output_names = {}

    demographic_dirs = sorted(
        (path for path in source_root.iterdir() if path.is_dir()),
        key=lambda path: base.natural_key(path.name),
    )

    for demographic_dir in demographic_dirs:
        subject_dirs = sorted(
            (path for path in demographic_dir.iterdir() if path.is_dir()),
            key=lambda path: base.natural_key(path.name),
        )
        subjects_per_demographic[demographic_dir.name] = len(subject_dirs)
        retained_distribution = Counter()
        eligible_count = 0

        for subject_dir in subject_dirs:
            retained_count = retained_counts.get(
                (demographic_dir.name, subject_dir.name), 0
            )
            retained_distribution[retained_count] += 1

            if retained_count > max_retained:
                continue

            source_images = sorted(
                (
                    path
                    for path in subject_dir.iterdir()
                    if path.is_file() and path.suffix.casefold() in base.IMG_EXTS
                ),
                key=lambda path: base.natural_key(path.name),
            )
            if len(source_images) < block_end:
                raise RuntimeError(
                    f"{subject_dir} has {len(source_images)} image(s), but selecting "
                    f"positions {skip_first + 1}-{block_end} requires at least "
                    f"{block_end} images"
                )

            eligible_count += 1
            for source_path in source_images[skip_first:block_end]:
                source_relative = source_path.relative_to(source_root)
                output_relative = source_relative.with_suffix(".jpg")

                previous_source = output_names.get(output_relative)
                if previous_source is not None:
                    raise RuntimeError(
                        f"JPG filename collision: {previous_source} and {source_path} "
                        f"both map to {output_relative}"
                    )
                output_names[output_relative] = source_path
                selected.append((source_path, output_relative))

        demographic_summaries[demographic_dir.name] = {
            "subjects": len(subject_dirs),
            "eligible": eligible_count,
            "retained_distribution": retained_distribution,
            "selected_images": eligible_count * images_per_subject,
        }

    if not selected:
        raise RuntimeError(
            f"No identities with at most {max_retained} retained image(s) were found"
        )

    if len(demographic_dirs) != 8:
        print(
            f"[WARN] expected 8 demographic folders, found {len(demographic_dirs)}",
            file=sys.stderr,
            flush=True,
        )
    for demographic, count in subjects_per_demographic.items():
        if count != 100:
            print(
                f"[WARN] expected 100 subjects in {demographic}, found {count}",
                file=sys.stderr,
                flush=True,
            )

    return selected, demographic_summaries


def print_selection_summary(summaries, skip_first, images_per_subject, max_retained):
    print("\n===== SECOND-BLOCK SELECTION SUMMARY =====", flush=True)
    print(
        f"Source positions: {skip_first + 1}-{skip_first + images_per_subject}; "
        f"eligible when retained pairs <= {max_retained}",
        flush=True,
    )

    total_subjects = 0
    total_eligible = 0
    total_selected = 0
    overall_distribution = Counter()

    for demographic in sorted(summaries, key=base.natural_key):
        summary = summaries[demographic]
        distribution = summary["retained_distribution"]
        distribution_text = ", ".join(
            f"{identity_count} identit{'y' if identity_count == 1 else 'ies'} "
            f"with {picture_count} picture{'s' if picture_count != 1 else ''}"
            for picture_count, identity_count in sorted(distribution.items())
        )
        print(f"{demographic}:", flush=True)
        print(f"  Previous retained distribution: {distribution_text}", flush=True)
        print(
            f"  Eligible identities: {summary['eligible']}/{summary['subjects']}",
            flush=True,
        )
        print(f"  Second-block images selected: {summary['selected_images']}", flush=True)

        total_subjects += summary["subjects"]
        total_eligible += summary["eligible"]
        total_selected += summary["selected_images"]
        overall_distribution.update(distribution)

    overall_text = ", ".join(
        f"{identity_count} identit{'y' if identity_count == 1 else 'ies'} "
        f"with {picture_count} picture{'s' if picture_count != 1 else ''}"
        for picture_count, identity_count in sorted(overall_distribution.items())
    )
    print("TOTAL:", flush=True)
    print(f"  Previous retained distribution: {overall_text}", flush=True)
    print(f"  Eligible identities: {total_eligible}/{total_subjects}", flush=True)
    print(f"  Second-block images selected: {total_selected}\n", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Invert BFW images 11-20 only for identities having zero or one "
            "image in the manually filtered previous set."
        )
    )
    parser.add_argument("--network", required=True, help="StyleGAN network pickle")
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/home/sadegh/Original/BFW"),
    )
    parser.add_argument(
        "--retained-pairs-root",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/BFWsubset/BFW_Pairs"
        ),
        help="Latest manually filtered BFW_Pairs folder.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("BFW_second10_lowcount_data"),
    )
    parser.add_argument(
        "--skip-first",
        type=int,
        default=10,
        help="Number of naturally sorted source images to skip per identity.",
    )
    parser.add_argument("--images-per-subject", type=int, default=10)
    parser.add_argument("--max-retained", type=int, default=1)
    parser.add_argument("--align-script", type=Path, default=Path("align_images.py"))
    parser.add_argument("--align-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--print-every", type=int, default=50)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--selection-only",
        action="store_true",
        help="Print selection counts and exit before copying, aligning, or inverting.",
    )
    parser.add_argument(
        "--vgg16-url",
        default=(
            "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/"
            "pretrained/metrics/vgg16.pt"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.steps < 1:
        raise ValueError("--steps must be at least 1")
    if args.gpus < 1:
        raise ValueError("--gpus must be at least 1")
    if args.print_every < 1:
        raise ValueError("--print-every must be at least 1")

    args.source_root = args.source_root.resolve()
    args.retained_pairs_root = args.retained_pairs_root.resolve()
    args.output_root = args.output_root.resolve()
    args.align_script = args.align_script.resolve()
    args.subset_root = args.output_root / "BFW"
    args.aligned_root = args.output_root / "BFW_aligned"
    args.out_w_root = args.output_root / "BFW_W"
    args.out_recon_root = args.output_root / "BFW_reconstruct"
    args.out_pairs_root = args.output_root / "BFW_Pairs"

    if not args.align_script.is_file() and not args.selection_only:
        raise FileNotFoundError(f"Alignment script does not exist: {args.align_script}")
    if args.retained_pairs_root == args.out_pairs_root:
        raise ValueError(
            "The retained-pairs input and new output BFW_Pairs folder must differ"
        )

    retained_counts = build_retained_inventory(
        args.retained_pairs_root, args.source_root
    )
    selected, demographic_summaries = select_second_block(
        args.source_root,
        retained_counts,
        args.skip_first,
        args.images_per_subject,
        args.max_retained,
    )
    print_selection_summary(
        demographic_summaries,
        args.skip_first,
        args.images_per_subject,
        args.max_retained,
    )

    print(f"source_root={args.source_root}", flush=True)
    print(f"retained_pairs_root={args.retained_pairs_root}", flush=True)
    print(f"output_root={args.output_root}", flush=True)
    print(f"eligible_second_block_images={len(selected)}", flush=True)

    if args.selection_only:
        print("Selection-only check complete; no files were changed.", flush=True)
        return

    copied = base.materialize_subset(selected, args.subset_root, args.overwrite)
    print(f"selected_originals_copied={copied}", flush=True)
    base.align_selected_images(selected, args)

    jobs = [(args.aligned_root / relative, relative) for _, relative in selected]
    missing_after_alignment = [str(path) for path, _ in jobs if not path.is_file()]
    if missing_after_alignment:
        raise RuntimeError(
            "Cannot start inversion; aligned images are missing:\n"
            + "\n".join(missing_after_alignment[:20])
        )

    args.total_inv = len(jobs)
    print(f"images_to_invert={args.total_inv}", flush=True)
    shards = [jobs[index::args.gpus] for index in range(args.gpus)]

    mp.set_start_method("spawn", force=True)
    counter = mp.Value("i", 0)
    lock = mp.Lock()
    processes = []
    for gpu_id, shard in enumerate(shards):
        if not shard:
            continue
        process = mp.Process(
            target=base.invert_worker,
            args=(gpu_id, shard, args, counter, lock),
            name=f"gpu-{gpu_id}",
        )
        process.start()
        processes.append(process)

    failed = []
    for process in processes:
        process.join()
        if process.exitcode != 0:
            failed.append((process.name, process.exitcode))

    if failed:
        details = ", ".join(f"{name} (exit {code})" for name, code in failed)
        raise RuntimeError(f"One or more inversion workers failed: {details}")

    print(f"invert: {counter.value}/{args.total_inv}", flush=True)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
