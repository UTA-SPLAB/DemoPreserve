#!/usr/bin/env python3
"""Prepare a private ZIP of the exact curated inputs for C3 evaluation."""

import argparse
import hashlib
import os
from collections import Counter
from pathlib import Path
import stat
import sys
import zipfile


EDIT_SUFFIXES = ("delta28", "delta32", "delta32_vpush4")
DATA_PREFIX = "private/data/"


def safe_tree(archive, path, label):
    if not path.is_dir() or path.resolve(strict=True) != path:
        raise ValueError("Missing or linked input directory: {}".format(label))
    if archive not in path.parents:
        raise ValueError("Input is not under the source archive: {}".format(label))
    return path


def file_index(root, extension, identities_per_group, label):
    files = {}
    normalized = set()
    counts = Counter()
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_symlink():
            raise ValueError("A linked entry is not permitted in {}".format(label))
        if path.suffix.lower() != extension or not path.is_file():
            continue
        if len(relative.parts) != 3:
            raise ValueError("Expected group/identity/file layout in {}".format(label))
        if path.resolve(strict=True) != path or not path.stat().st_size:
            raise ValueError("An input is linked, inaccessible, or empty in {}".format(label))
        key = relative.as_posix()
        folded = key.casefold()
        if folded in normalized:
            raise ValueError("A duplicate path was found in {}".format(label))
        normalized.add(folded)
        files[relative] = path
        counts[relative.parts[:2]] += 1

    groups = Counter(group for group, _ in counts)
    expected = identities_per_group * 8 * 2
    if (
        len(files) != expected
        or len(groups) != 8
        or any(value != identities_per_group for value in groups.values())
        or any(value != 2 for value in counts.values())
    ):
        raise ValueError(
            "{}: expected {} files across eight balanced groups; found {} files".format(
                label, expected, len(files)
            )
        )
    return files


def package_members(archive, include_latents):
    project = archive / "Demographic_Preserving"
    bfw = project / "BFWsubset_balanced_82x2_after_human"
    subset100 = archive / "stylegan2-ada-pytorch" / "Subset100_data"
    members = {}

    def add_tree(parent, name, path, extension, identities):
        label = "{}/{}".format(parent, name)
        tree = safe_tree(archive, path, label)
        files = file_index(tree, extension, identities, label)
        for relative, source in files.items():
            member = DATA_PREFIX + label + "/" + relative.as_posix()
            if member in members:
                raise ValueError("A ZIP member name would be duplicated in {}".format(label))
            members[member] = source
        return set(files)

    for dataset, originals_root, edits_root, identities in (
        ("BFW", bfw, bfw, 82),
        ("Subset100", subset100, project, 100),
    ):
        parent_name = originals_root.name
        originals = add_tree(parent_name, dataset, originals_root / dataset, ".jpg", identities)
        for suffix in EDIT_SUFFIXES:
            name = dataset + "_C_race_black_svm_c3_" + suffix
            edited = add_tree(parent_name, name, edits_root / name, ".jpg", identities)
            if edited != originals:
                raise ValueError("Original/edit path mismatch for {}".format(name))
        if include_latents:
            name = dataset + "_W"
            latents = add_tree(parent_name, name, originals_root / name, ".npy", identities)
            if latents != {item.with_suffix(".npy") for item in originals}:
                raise ValueError("Original/latent path mismatch for {}".format(dataset))
    return members


def write_zip(output, members):
    # An exclusive create prevents replacing an existing file, including a link.
    with os.fdopen(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as bundle:
            for name, source in sorted(members.items()):
                # Do not carry private host metadata or original filesystem permissions into the ZIP.
                info = zipfile.ZipInfo(name)
                info.external_attr = (stat.S_IFREG | 0o600) << 16
                with source.open("rb") as reader, bundle.open(info, "w", force_zip64=True) as writer:
                    for block in iter(lambda: reader.read(1024 * 1024), b""):
                        writer.write(block)

    checksum = hashlib.sha256()
    with output.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-archive", required=True, type=Path, help="Root of the private historical archive")
    parser.add_argument("--output", required=True, type=Path, help="New ZIP path in an existing private directory")
    parser.add_argument("--include-latents", action="store_true", help="Include matching single-W arrays for regeneration")
    args = parser.parse_args()

    try:
        archive = args.source_archive.expanduser().resolve(strict=True)
        output = args.output.expanduser()
        output = output.parent.resolve(strict=True) / output.name
        if not archive.is_dir() or output.suffix.lower() != ".zip":
            raise ValueError("Provide a historical archive directory and a .zip output path")
        if output.exists() or output.is_symlink():
            raise ValueError("The output path already exists; choose a new path")
        if archive in output.parents:
            raise ValueError("Keep the output ZIP outside the source archive")
        members = package_members(archive, args.include_latents)
        digest = write_zip(output, members)
    except ValueError as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        return 1
    except (OSError, RuntimeError, zipfile.BadZipFile):
        print("ERROR: Could not read the inputs or complete the ZIP. Do not use an output without a checksum.", file=sys.stderr)
        return 1

    print("Prepared {} members locally; nothing was uploaded.".format(len(members)))
    print("SHA-256: " + digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
