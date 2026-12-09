#!/usr/bin/env python3
"""Verify and unpack the versioned DemoPreserve full-cohort image bundle."""

import argparse
import hashlib
import hmac
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener
import zipfile


COHORTS = {
    "BFWsubset_balanced_82x2_after_human": ("BFW", 1312),
    "Subset100_data": ("Subset100", 1600),
}
SETTINGS = ("delta28", "delta32", "delta32_vpush4")
CHUNK = 1 << 20
GIB = 1 << 30
MAX_ENTRIES = 200_000
WINDOWS_DEVICE = re.compile(r"^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)", re.I)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", help="Direct HTTPS URL for the cohort ZIP")
    source.add_argument("--file", type=Path, help="Already acquired cohort ZIP")
    parser.add_argument("--sha256", required=True, help="Expected digest from the artifact release")
    parser.add_argument("--archive-root", type=Path, required=True, help="New output directory for run_full_data.sh")
    parser.add_argument("--max-zip-gib", type=int, default=64)
    parser.add_argument("--max-extracted-gib", type=int, default=96)
    return parser.parse_args()


def check_https(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username is not None or parts.password is not None:
        raise ValueError("The ZIP URL and any redirects must use HTTPS without embedded credentials")


class HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def copy_and_hash(source, limit, target=None):
    digest = hashlib.sha256()
    size = 0
    while True:
        block = source.read(CHUNK)
        if not block:
            return digest.hexdigest()
        size += len(block)
        if size > limit:
            raise ValueError("ZIP exceeds the configured input size limit")
        digest.update(block)
        if target is not None:
            target.write(block)


def check_member(info):
    raw = info.orig_filename
    directory = info.is_dir()
    name = raw[:-1] if directory else raw
    parts = tuple(name.split("/"))
    if (raw != info.filename or "\\" in name or not name or
            any(not p or p in (".", "..") or p.endswith((".", " ")) or WINDOWS_DEVICE.match(p)
                or any(ord(c) < 32 or c in ':*?"<>|' for c in p) for p in parts)):
        raise ValueError("ZIP contains an unsafe member path")
    mode = stat.S_IFMT(info.external_attr >> 16)
    if mode not in (0, stat.S_IFDIR if directory else stat.S_IFREG):
        raise ValueError("ZIP contains a link or unsupported member type")
    if info.flag_bits & 1:
        raise ValueError("Encrypted ZIP members are not supported")
    return parts


def expected_trees():
    trees = {}
    for folder, (dataset, count) in COHORTS.items():
        base = ("private", "data", folder)
        trees[base + (dataset,)] = (".jpg", count)
        trees[base + (dataset + "_W",)] = (".npy", None)
        for setting in SETTINGS:
            trees[base + (dataset + "_C_race_black_svm_c3_" + setting,)] = (".jpg", count)
    return trees


def inventory(archive, expanded_limit):
    infos = archive.infolist()
    if len(infos) > MAX_ENTRIES:
        raise ValueError("ZIP contains too many members")
    trees = expected_trees()
    counts = {key: set() for key in trees}
    stems = {key: set() for key in trees}
    directory_prefixes = {tree[:i] for tree in trees for i in range(1, len(tree) + 1)}
    paths = {}
    files = []
    declared_size = 0
    for info in infos:
        parts = check_member(info)
        # Reject case-spelling conflicts in parent directories as well as files.
        for i in range(1, len(parts) + 1):
            key = tuple(p.casefold() for p in parts[:i])
            if paths.setdefault(key, parts[:i]) != parts[:i]:
                raise ValueError("ZIP contains conflicting member paths")
        tree = parts[:4]
        if info.is_dir():
            if parts not in directory_prefixes and not (tree in trees and len(parts) < 7):
                raise ValueError("ZIP contains an unexpected directory")
            continue
        if tree not in trees or len(parts) != 7 or not parts[-1].lower().endswith(trees[tree][0]):
            raise ValueError("ZIP contains a file outside the cohort image/latent layout")
        declared_size += info.file_size
        if not info.file_size or declared_size > expanded_limit:
            raise ValueError("ZIP contains an empty file or exceeds the expanded-size limit")
        rel = parts[4:]
        stem = rel[:-1] + (rel[-1].rsplit(".", 1)[0],)
        if rel in counts[tree] or stem in stems[tree]:
            raise ValueError("ZIP contains duplicate cohort member paths")
        counts[tree].add(rel)
        stems[tree].add(stem)
        files.append((info, parts))

    for folder, (dataset, count) in COHORTS.items():
        base = ("private", "data", folder)
        originals = base + (dataset,)
        if len(counts[originals]) != count:
            raise ValueError("{} requires {} original images".format(dataset, count))
        for setting in SETTINGS:
            edits = base + (dataset + "_C_race_black_svm_c3_" + setting,)
            if counts[edits] != counts[originals]:
                raise ValueError("{} {} does not match the original image paths".format(dataset, setting))
        latents = base + (dataset + "_W",)
        if stems[latents] and stems[latents] != stems[originals]:
            raise ValueError("{} latent file stems do not match the original image stems".format(dataset))
    return files, declared_size


def extract(source, destination, max_expanded):
    with zipfile.ZipFile(source) as archive:
        files, expanded_size = inventory(archive, max_expanded)
        if shutil.disk_usage(destination.parent).free < expanded_size:
            raise ValueError("Insufficient space to extract the verified cohort ZIP")
        destination.mkdir(mode=0o700)
        try:
            for info, parts in files:
                path = destination.joinpath(*parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as src, path.open("xb") as dest:
                    shutil.copyfileobj(src, dest, CHUNK)
        except (OSError, RuntimeError, ValueError, zipfile.BadZipFile):
            print("An incomplete output folder was left at {}. Do not use it as an archive root.".format(destination), file=sys.stderr)
            raise
    print("[PASS] Full cohort ZIP: 1,312 BFW and 1,600 Subset100 originals, with three matched C3 edit settings each.")
    print("Archive root: {}".format(destination))


def main():
    args = parse_args()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", args.sha256):
        raise ValueError("Provide the release's 64-character SHA-256 digest")
    if args.max_zip_gib <= 0 or args.max_extracted_gib <= 0:
        raise ValueError("Size limits must be positive")
    target = args.archive_root.expanduser().absolute()
    if target.exists() or target.is_symlink():
        raise ValueError("Choose a new archive-root directory; existing data are not overwritten")
    target.parent.mkdir(parents=True, exist_ok=True)
    target = target.parent.resolve() / target.name
    os.umask(0o077)
    with tempfile.TemporaryFile("w+b", dir=target.parent) as verified:
        # Extract the same bytes that were hashed, including with a local input.
        if args.url:
            check_https(args.url)
            print("Downloading the cohort ZIP over HTTPS...", flush=True)
            with build_opener(HTTPSRedirect()).open(args.url, timeout=60) as incoming:
                actual = copy_and_hash(incoming, args.max_zip_gib * GIB, verified)
        else:
            with args.file.expanduser().open("rb") as incoming:
                actual = copy_and_hash(incoming, args.max_zip_gib * GIB, verified)
        if not hmac.compare_digest(actual, args.sha256.lower()):
            raise ValueError("SHA-256 mismatch; no files were extracted")
        print("[PASS] ZIP SHA-256 verified.", flush=True)
        verified.seek(0)
        extract(verified, target, args.max_extracted_gib * GIB)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except HTTPError as err:
        sys.exit("[ERROR] HTTP request failed with status {}".format(err.code))
    except URLError:
        sys.exit("[ERROR] Could not download the cohort ZIP over HTTPS")
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as err:
        sys.exit("[ERROR] {}".format(err))
