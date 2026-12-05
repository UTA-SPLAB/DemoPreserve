#!/usr/bin/env python3
"""Report aggregate sizes for the known PoPETs 166 server folders (Linux)."""

import argparse
import errno
import os
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path


# Project ownership and portability are separate from whether files may be moved.
ARCHIVE_CANDIDATES = ("Demographic_Preserving", "stylegan2_race_final_svm")
DEPENDENCIES = (
    "Original",
    "generators-with-stylegan2",
    "stylegan2-ada-pytorch",
    "Stylegan2-ada-pytorch",
    "stylegan2-ada-pytorch_code",
    "FairFace",
    "FPP",
    "ciagan",
    "deep_privacy2",
    "deepface",
    "ser-fiq-pytorch",
)
SHARED = ("anaconda3", "env_ymls", ".conda", ".cache", ".deepface")
ARCHIVE_NAME = "network_storage"


@dataclass
class Usage:
    apparent: int = 0
    allocated: int = 0
    files: int = 0
    symlinks: int = 0
    mounted: int = 0
    other: int = 0
    errors: int = 0


def mount_table():
    """Use mountinfo to detect nested bind mounts even on the same device."""
    result = {}
    octal = re.compile(r"\\([0-7]{3})")
    with open("/proc/self/mountinfo", encoding=sys.getfilesystemencoding(),
              errors="surrogateescape") as rows:
        for row in rows:
            left, sep, right = row.rstrip("\n").partition(" - ")
            if not sep:
                raise ValueError("invalid mountinfo row")
            fields = left.split()
            path = octal.sub(lambda m: chr(int(m.group(1), 8)), fields[4])
            major, minor = (int(n) for n in fields[2].split(":"))
            result.setdefault(path, []).append(((major, minor), right.split()[0]))
    if "/" not in result:
        raise ValueError("root mount not found")
    return result


def directory_flags():
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def open_absolute_directory(path):
    """Open every path component without following symbolic links."""
    fd = os.open("/", directory_flags())
    try:
        for name in path.parts[1:]:
            child = os.open(name, directory_flags(), dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def state_at(parent_fd, name):
    try:
        info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return "absent", None
    except OSError:
        return "not accessible", None
    if stat.S_ISLNK(info.st_mode):
        return "symlink (not followed)", info
    if not stat.S_ISDIR(info.st_mode):
        return "not a directory", info
    return "directory", info


def mode_string(info):
    return "{:04o}".format(stat.S_IMODE(info.st_mode))


def readable_size(n):
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return "{:.1f} {}".format(value, unit)
        value /= 1024


def measure(fd, path, mounts):
    root_info = os.fstat(fd)
    root_device = root_info.st_dev
    total = Usage()
    hardlinks = set()

    def read_error(_):
        total.errors += 1

    # fwalk uses descriptors and does not follow symlinked directories.
    for row, dirs, files, row_fd in os.fwalk(
        ".", topdown=True, onerror=read_error, follow_symlinks=False, dir_fd=fd
    ):
        row_info = os.fstat(row_fd)
        if row_info.st_dev != root_device:
            dirs[:] = []
            total.mounted += 1
            continue
        total.allocated += row_info.st_blocks * 512
        absolute_row = os.path.normpath(os.path.join(str(path), row))
        kept = []
        for name in dirs:
            child = os.path.join(absolute_row, name)
            if child in mounts:
                total.mounted += 1
                continue
            try:
                info = os.stat(name, dir_fd=row_fd, follow_symlinks=False)
            except OSError:
                total.errors += 1
                continue
            if stat.S_ISLNK(info.st_mode):
                total.symlinks += 1
            elif not stat.S_ISDIR(info.st_mode):
                total.other += 1
            elif info.st_dev != root_device:
                total.mounted += 1
            else:
                kept.append(name)
        dirs[:] = kept
        for name in files:
            if os.path.join(absolute_row, name) in mounts:
                total.mounted += 1
                continue
            try:
                info = os.stat(name, dir_fd=row_fd, follow_symlinks=False)
            except OSError:
                total.errors += 1
                continue
            if stat.S_ISLNK(info.st_mode):
                total.symlinks += 1
            elif not stat.S_ISREG(info.st_mode):
                total.other += 1
            elif info.st_dev != root_device:
                total.mounted += 1
            else:
                total.files += 1
                if info.st_nlink > 1:
                    key = info.st_dev, info.st_ino
                    if key in hardlinks:
                        continue
                    hardlinks.add(key)
                total.apparent += info.st_size
                total.allocated += info.st_blocks * 512
    return total


def archive_summary(account_fd, account, mounts):
    state, info = state_at(account_fd, ARCHIVE_NAME)
    print("Archive root:", ARCHIVE_NAME)
    if state != "directory":
        print("  {}; archive children not inspected".format(state))
        return None
    path = str(account / ARCHIVE_NAME)
    device = os.major(info.st_dev), os.minor(info.st_dev)
    types = sorted({kind for dev, kind in mounts.get(path, ()) if dev == device})
    if not types:
        print("  directory mode {}; not a verified mount point; archive children not inspected"
              .format(mode_string(info)))
        return None
    fd = None
    try:
        fd = os.open(ARCHIVE_NAME, directory_flags(), dir_fd=account_fd)
        opened = os.fstat(fd)
        if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
            print("  archive directory changed while opening; archive children not inspected")
            os.close(fd)
            return None
        fs = os.fstatvfs(fd)
        print("  mount type {}; mode {}; available {}"
              .format(", ".join(types), mode_string(opened), readable_size(fs.f_bavail * fs.f_frsize)))
        print("  Mode is informational; it does not verify archive privacy or sharing settings.")
        return fd
    except OSError:
        if fd is not None:
            os.close(fd)
        print("  mount found but not accessible; archive children not inspected")
        return None


def report(account_fd, account, mounts, archive_fd, names, scan):
    account_device = os.fstat(account_fd).st_dev
    for name in names:
        state, info = state_at(account_fd, name)
        archive_state = state_at(archive_fd, name)[0] if archive_fd is not None else "not checked"
        if state != "directory":
            detail = state
        elif not scan:
            detail = "directory mode {}; size not scanned".format(mode_string(info))
        elif str(account / name) in mounts or info.st_dev != account_device:
            detail = "mounted directory; size not scanned"
        else:
            fd = None
            try:
                fd = os.open(name, directory_flags(), dir_fd=account_fd)
                opened = os.fstat(fd)
                if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                    raise OSError(errno.EAGAIN, "directory changed")
                totals = measure(fd, account / name, mounts)
                detail = ("{} apparent; {} allocated; {:,} regular files; mode {}"
                          .format(readable_size(totals.apparent), readable_size(totals.allocated),
                                  totals.files, mode_string(opened)))
                if totals.symlinks or totals.mounted or totals.other or totals.errors:
                    detail += ("; skipped {} symlinks, {} mounts, {} special entries, {} read errors"
                               .format(totals.symlinks, totals.mounted, totals.other, totals.errors))
            except OSError:
                detail = "directory not accessible or changed during scan"
            finally:
                if fd is not None:
                    os.close(fd)
        print("  {}: {} | exact archive name: {}".format(name, detail, archive_state))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account-root", type=Path, default=Path.home(),
                        help="base directory for the fixed set of scoped paths (default: home)")
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.exit(2, "This inventory requires Linux mount information.\n")
    account = Path(os.path.abspath(str(args.account_root)))
    if account == Path("/"):
        parser.error("--account-root must be an account or test directory, not /")
    try:
        mounts = mount_table()
        account_fd = open_absolute_directory(account)
    except (OSError, ValueError, IndexError):
        parser.exit(2, "Could not verify mount boundaries or open the account root without following symlinks.\n")
    archive_fd = None
    try:
        print("PoPETs 166 scoped storage inventory (read-only)")
        archive_fd = archive_summary(account_fd, account, mounts)
        print("\nProject archive candidates (review before any relocation):")
        report(account_fd, account, mounts, archive_fd, ARCHIVE_CANDIDATES, scan=True)
        print("\nModel/tool dependencies (may be used by other projects):")
        report(account_fd, account, mounts, archive_fd, DEPENDENCIES, scan=True)
        print("\nShared environments and caches (presence only; not archive candidates):")
        report(account_fd, account, mounts, archive_fd, SHARED, scan=False)
        print("\nAn exact archive-name hit does not establish matching contents or a complete copy.")
        print("Sizes deduplicate hardlinks within each scanned folder; other live references can affect reclaimable space.")
        print("No files were copied, moved, written, or deleted. Inventory is not authorization to relocate anything.")
    finally:
        if archive_fd is not None:
            os.close(archive_fd)
        os.close(account_fd)


if __name__ == "__main__":
    main()
