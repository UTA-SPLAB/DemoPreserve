#!/usr/bin/env python3
"""Find a Subset100 latent tree that exactly matches the 1,600 source JPGs.

This is a read-only diagnostic.  It searches likely project roots for ``.npy``
files, identifies candidate roots by relative-path agreement with the source
tree, and inspects the array shapes of matching files.  A valid input for the
generation scripts must contain one finite 512-D W vector per source image.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np


DEFAULT_SOURCE = Path(
    "/home/sadegh/stylegan2-ada-pytorch/Subset100_data/Subset100"
)
DEFAULT_SEARCH_ROOTS = (
    Path("/home/sadegh/generators-with-stylegan2"),
    Path("/home/sadegh/stylegan2-ada-pytorch"),
    Path("/home/sadegh/Demographic_Preserving"),
)
IMAGE_SUFFIXES = {".jpg", ".jpeg"}
PRUNED_NAMES = {
    ".git",
    ".cache",
    "__pycache__",
    "anaconda3",
    "envs",
    "pkgs",
    "node_modules",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--search-root",
        type=Path,
        action="append",
        dest="search_roots",
        help=(
            "Root to search; repeat for multiple roots. Defaults to the three "
            "project roots used by the experiments."
        ),
    )
    parser.add_argument("--expected-images", type=int, default=1600)
    parser.add_argument("--shape-samples", type=int, default=8)
    return parser.parse_args()


def relative_stem(path: Path, root: Path) -> str:
    relative = path.relative_to(root).with_suffix("")
    return PurePosixPath(*relative.parts).as_posix().casefold()


def source_index(root: Path) -> Dict[str, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Source root not found: {root}")
    result: Dict[str, Path] = {}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        key = relative_stem(path, root)
        if key in result:
            raise ValueError(
                f"Ambiguous source stem: {result[key]} and {path}"
            )
        result[key] = path
    return result


def walk_npy_files(roots: Sequence[Path]) -> Iterable[Path]:
    seen: Set[Path] = set()
    for requested_root in roots:
        root = requested_root.resolve()
        if not root.is_dir() or root in seen:
            continue
        seen.add(root)
        for directory, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                name for name in dirnames if name not in PRUNED_NAMES
            ]
            base = Path(directory)
            for filename in filenames:
                if filename.lower().endswith(".npy"):
                    yield base / filename


def candidate_roots_for(path: Path, search_roots: Sequence[Path]) -> Iterable[Path]:
    resolved = path.resolve()
    for search_root in search_roots:
        root = search_root.resolve()
        try:
            relative = resolved.relative_to(root)
        except ValueError:
            continue
        # The latent root must be an ancestor of the file.  Test every ancestor
        # below the requested search root; path agreement selects the right one.
        parts = relative.parts[:-1]
        for depth in range(1, len(parts) + 1):
            yield root.joinpath(*parts[:depth])


def inspect_shapes(paths: Sequence[Path], sample_count: int) -> Counter:
    shapes: Counter = Counter()
    for path in paths[:sample_count]:
        try:
            value = np.load(path, allow_pickle=False)
            finite = bool(np.isfinite(value).all())
            shapes[(tuple(value.shape), str(value.dtype), finite)] += 1
        except Exception as error:  # diagnostic: retain malformed-file details
            shapes[("LOAD_ERROR", type(error).__name__, False)] += 1
    return shapes


def main() -> int:
    args = parse_args()
    search_roots = tuple(args.search_roots or DEFAULT_SEARCH_ROOTS)
    sources = source_index(args.source_root.resolve())
    source_keys = set(sources)

    print("SUBSET100 LATENT AUDIT")
    print("=" * 72)
    print(f"Source root: {args.source_root.resolve()}")
    print(f"Source JPG/JPEG stems: {len(source_keys):,}")
    print("Search roots:")
    for root in search_roots:
        print(f"  - {root.resolve()}")

    if len(source_keys) != args.expected_images:
        print(
            f"[ERROR] Expected {args.expected_images:,} source images, found "
            f"{len(source_keys):,}."
        )
        return 2

    all_npy = list(walk_npy_files(search_roots))
    print(f"NPY files inspected: {len(all_npy):,}")

    matches: Dict[Path, Dict[str, Path]] = defaultdict(dict)
    total_by_candidate: Counter = Counter()
    for latent in all_npy:
        for candidate in candidate_roots_for(latent, search_roots):
            try:
                key = relative_stem(latent, candidate)
            except ValueError:
                continue
            total_by_candidate[candidate] += 1
            if key in source_keys:
                matches[candidate][key] = latent

    ranked: List[Tuple[int, int, Path]] = []
    for candidate, by_key in matches.items():
        ranked.append((len(by_key), total_by_candidate[candidate], candidate))
    ranked.sort(key=lambda item: (-item[0], item[2].as_posix().casefold()))

    if not ranked:
        print("[ERROR] No latent files had paths matching any source-image stem.")
        return 3

    print("\nBest path-compatible candidates:")
    for matched, total, candidate in ranked[:12]:
        sample_paths = sorted(
            matches[candidate].values(), key=lambda path: path.as_posix().casefold()
        )
        shapes = inspect_shapes(sample_paths, args.shape_samples)
        missing = len(source_keys) - matched
        extra = total - matched
        print(f"  {candidate}")
        print(
            f"    matching={matched:,}, missing={missing:,}, "
            f"all_npy_below_root={total:,}, nonmatching={extra:,}"
        )
        print(f"    sampled_shapes={dict(shapes)}")

    valid: List[Path] = []
    for matched, total, candidate in ranked:
        if matched != args.expected_images or total != args.expected_images:
            continue
        paths = sorted(matches[candidate].values())
        try:
            for path in paths:
                value = np.load(path, allow_pickle=False)
                if value.size != 512 or not np.isfinite(value).all():
                    raise ValueError(f"invalid shape/content: {path}: {value.shape}")
        except Exception as error:
            print(f"[REJECT] {candidate}: {error}")
            continue
        valid.append(candidate)

    if len(valid) == 1:
        print("\n[PASS] Exact one-to-one 1,600-vector latent tree found.")
        print(f"export SUBSET100_LATENTS_ROOT='{valid[0]}'")
        return 0
    if len(valid) > 1:
        print("\n[ERROR] Multiple exact latent trees were found; select one explicitly:")
        for candidate in valid:
            print(f"  export SUBSET100_LATENTS_ROOT='{candidate}'")
        return 4

    best_matched, _best_total, best_candidate = ranked[0]
    print("\n[ERROR] No complete one-vector-per-image latent tree was found.")
    print(
        f"Best candidate is {best_candidate} with "
        f"{best_matched:,}/{args.expected_images:,} matching paths."
    )
    print(
        "Do not duplicate or reuse those vectors for other photographs. "
        "The missing images must be inverted, or the correct complete latent "
        "tree must be located, before generating the C1/StyleGAN variants."
    )
    return 5


if __name__ == "__main__":
    raise SystemExit(main())
