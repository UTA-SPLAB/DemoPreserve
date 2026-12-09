#!/usr/bin/env python3
"""Create private, build-pinned Conda YAML drafts for manual release review."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


CORE = ("sg2tf1gpu38", "deepface", "fairface")
OPTIONAL = ("sg2w", "dp2", "ciagan")
REVIEW = re.compile(r"://|\bfile:|\s@\s|^\s*-e\s|[/\\]|\$\{|\b(local|private|internal)\b", re.I)


def render_environment(name, data):
    """Keep package/version/build specs, but never copy prefix or environment variables."""
    channels = data["channels"]
    deps = data["dependencies"]
    if not isinstance(channels, list) or not isinstance(deps, list) or not deps:
        raise ValueError("Unexpected Conda export schema")
    reviewed = []

    def quoted(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Unexpected channel or package specification")
        reviewed.append(value)
        return json.dumps(value, ensure_ascii=True)

    lines = ["# Package snapshot for manual release review; check host requirements separately.",
             "name: " + json.dumps(name), "channels:" if channels else "channels: []"]
    for channel in channels:
        lines.append("  - " + quoted(channel))
    lines.append("dependencies:")
    for item in deps:
        if isinstance(item, str):
            lines.append("  - " + quoted(item))
        elif (isinstance(item, dict) and set(item) == {"pip"}
              and isinstance(item["pip"], list)):
            lines.append("  - pip:" if item["pip"] else "  - pip: []")
            lines.extend("      - " + quoted(spec) for spec in item["pip"])
        else:
            raise ValueError("Unexpected dependency type in Conda export")
    return "\n".join(lines) + "\n", sum(bool(REVIEW.search(item)) for item in reviewed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", action="append", choices=CORE + OPTIONAL,
                        help="Export a named environment; repeat to select several. The default exports the three core environments.")
    parser.add_argument("--conda", default=os.environ.get("CONDA_EXE") or shutil.which("conda") or str(Path.home() / "anaconda3/bin/conda"))
    args = parser.parse_args()
    os.umask(0o077)
    out = Path(tempfile.mkdtemp(prefix="popets166_env_review_", dir=str(Path.home())))
    print("Private review directory: {}".format(out), flush=True)
    errors = 0
    for name in dict.fromkeys(args.env or CORE):
        try:
            result = subprocess.run([args.conda, "env", "export", "--name", name, "--json"],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", check=False)
            if result.returncode:
                raise ValueError("Conda export returned an error; verify the environment name with conda env list")
            data = json.loads(result.stdout)
            content, flagged = render_environment(name, data)
            target = out / (name + ".yml")
            with target.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(content)
            print("[REVIEW] {}: {} entries reference URLs, paths, or other nonportable patterns.".format(target.name, flagged))
            if data.get("variables"):
                print("  Conda environment variables were omitted; document any required non-secret settings separately.")
        except (OSError, UnicodeError, ValueError, KeyError, TypeError) as err:
            # Raw Conda output can reveal credentials and host-specific paths.
            print("[ERROR] {}: export not written ({}).".format(name, type(err).__name__))
            errors += 1
    print("Review all channels and dependencies before moving any YAML into a public repository.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
