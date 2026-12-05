#!/usr/bin/env python3
"""Run bounded real-data checks against a private PoPETs 166 archive."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def parse_args():
    home = Path.home()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "arcface", "preservation", "generate", "pipeline"), default="arcface")
    parser.add_argument("--dataset", choices=("BFW", "Subset100"), default="BFW")
    parser.add_argument("--lean-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--archive-root", type=Path, default=home / "network_storage" / "PoPETs166_private_archive")
    parser.add_argument("--work-parent", type=Path, default=home)
    parser.add_argument("--conda", type=Path, default=home / "anaconda3" / "bin" / "conda")
    parser.add_argument("--stylegan-root", type=Path, default=home / "generators-with-stylegan2")
    parser.add_argument("--race-model", type=Path)
    parser.add_argument("--gender-model", type=Path)
    parser.add_argument("--device", default="cpu", help="Evaluation device (cpu or GPU index). Generation uses the current CUDA selection.")
    return parser.parse_args()


def require(path, directory=False):
    path = path.expanduser().resolve()
    if directory:
        if not path.is_dir():
            raise FileNotFoundError("Required directory not found: {}".format(path))
    elif not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError("Required file not found or empty: {}".format(path))
    return path


def children(root):
    return sorted((p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")), key=lambda p: p.name)


def choose_sample(original, companion, suffix):
    """Pick a reproducible pair per group, retaining the original relative paths."""
    groups = children(original)
    if len(groups) != 8:
        raise ValueError("Expected eight demographic folders, found {} in {}".format(len(groups), original))
    sample = []
    for group in groups:
        for identity in children(group):
            photos = sorted(p for p in identity.iterdir() if p.is_file() and p.suffix.lower() == ".jpg")
            if len(photos) != 2:
                continue
            relatives = [p.relative_to(original) for p in photos]
            mates = [p if suffix is None else p.with_suffix(suffix) for p in relatives]
            if all((companion / p).is_file() for p in mates):
                sample.extend(zip(relatives, mates))
                break
        else:
            raise ValueError("No two-photo identity with matching inputs in {}".format(group))
    return sample


def private_copy(src, dst, archive):
    src = require(src)
    if archive not in src.parents:
        raise ValueError("Input resolves outside the private archive: {}".format(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def run_job(args, env_name, script, flags, work, overrides=None):
    script = require(script)
    command = [str(require(args.conda)), "run", "--no-capture-output", "-n", env_name, "python", "-B", "-u", str(script)]
    environment = os.environ.copy()
    environment.update(overrides or {})
    print("\n[RUN] {} using {}".format(script.name, env_name), flush=True)
    return subprocess.run(command + [str(p) for p in flags], cwd=str(work), env=environment).returncode


def complete_check(report, returncode):
    if not report.is_file():
        raise RuntimeError("No final report was produced (exit {}): {}".format(returncode, report))
    return json.loads(report.read_text(encoding="utf-8"))


def main():
    args = parse_args()
    os.umask(0o077)
    archive = require(args.archive_root, directory=True)
    lean = require(args.lean_root / "code", directory=True)
    work_parent = require(args.work_parent, directory=True)
    if work_parent == archive or archive in work_parent.parents:
        raise ValueError("Work files must be outside the archive")

    name = args.dataset
    project = archive / "Demographic_Preserving"
    if name == "BFW":
        input_parent = project / "BFWsubset_balanced_82x2_after_human"
        edited_parent = input_parent
    else:
        input_parent = archive / "stylegan2-ada-pytorch" / "Subset100_data"
        edited_parent = project
    source = require(input_parent / name, directory=True)
    delta28 = name + "_C_race_black_svm_c3_delta28"
    generation = args.stage in ("generate", "pipeline")
    companion = require(input_parent / (name + "_W") if generation else edited_parent / delta28, directory=True)
    sample = choose_sample(source, companion, ".npy" if generation else None)

    work = Path(tempfile.mkdtemp(prefix="popets166-live-", dir=str(work_parent)))
    original = work / name
    generated = work / "generated"
    mini_companion = work / (name + "_W" if generation else delta28)
    for relative, mate in sample:
        private_copy(source / relative, original / relative, archive)
        private_copy(companion / mate, mini_companion / mate, archive)
    count = len(sample)
    print("[READY] {}: {} photos, one identity per group; private run: {}".format(name, count, work), flush=True)
    if args.stage == "prepare":
        return 0

    cohort = ["--dataset-prefix", name, "--source-root", original, "--expected-images", count,
              "--expected-demographics", 8, "--expected-identities-per-demographic", 1,
              "--expected-images-per-identity", 2]
    if generation:
        stylegan = require(args.stylegan_root, directory=True)
        require(stylegan / "dnnlib", directory=True)
        directions = stylegan / "latest_latent_directions"
        require(directions / "gender.npy")
        require(directions / "race_black_svm.npy")
        network = require(stylegan / "networks" / "stylegan2-ffhq-config-f.pkl")
        config = ["--output-parent", generated, "--latents-root", mini_companion,
                  "--directions-root", directions, "--network", network, "--stylegan2-root", stylegan,
                  "--race-bias", 0, "--steps", 64, "--base-seed", 0]
        if run_job(args, "sg2tf1gpu38", lean / "generation" / "generate_paper_c3_edits.py", cohort + config, work):
            raise RuntimeError("StyleGAN2 generation failed; inspect the preceding output.")
        if run_job(args, "sg2tf1gpu38", lean / "generation" / "validate_paper_c3_outputs.py", cohort + ["--root", generated], work):
            raise RuntimeError("The generated-image check failed.")
        print("[PASS] C3 generation: {} validated JPEGs in each of 3 settings.".format(count), flush=True)
        if args.stage == "generate":
            return 0
        edits = generated / delta28
    else:
        edits = mini_companion

    common = ["--dataset-prefix", name, "--expected-identities-per-demographic", 1,
              "--datasets", "delta28", "--original-root", original, "--delta28-root", edits]
    passed = True
    if args.stage in ("arcface", "pipeline"):
        deepface_home = Path(os.environ.get("DEEPFACE_HOME") or str(Path.home())).expanduser().resolve()
        require(deepface_home / ".deepface" / "weights" / "arcface_weights.h5")
        out = work / "arcface"
        flags = ["--output-dir", out, "--gpu", args.device, "--detector-backend", "mtcnn",
                 "--normalization", "base", "--threshold", "0.69", "--no-cache", "--progress-every", 8]
        rc = run_job(args, "deepface", lean / "evaluation" / "calc_c3_arcface_osr_crossphoto.py",
                     common + flags, work, {"DEEPFACE_HOME": str(deepface_home)})
        report = complete_check(out / "arcface_crossphoto_metadata.json", rc)
        row, = report["results"]
        valid = row["valid_comparisons"]
        audit = report["embedding_audit"]
        ok = (rc == 0 and report["status"] == "COMPLETE" and valid == count
              and row["intended_comparisons"] == count and audit["successful_embeddings"] == 2 * count
              and audit["cache_enabled"] is False)
        print("[{}] ArcFace: {}/{} valid directed comparisons; {}".format(
            "PASS" if ok else "NOT A CLEAN PASS", valid, count, report["status"]), flush=True)
        passed = passed and ok

    if args.stage in ("preservation", "pipeline"):
        race = require(args.race_model or project / "yolo11l_rfw_4race2.pt")
        gender = args.gender_model or project / "FairFace_gender" / "res34_fair_align_multi_7_20190809.pt"
        if not args.gender_model and not gender.is_file():
            for base in (Path.home(), archive.parent):
                candidate = base / "FairFace" / "fair_face_models" / gender.name
                if candidate.is_file():
                    gender = candidate
                    break
        gender = require(gender)
        out = work / "preservation"
        flags = ["--output-dir", out, "--device", args.device, "--batch", 2, "--race-imgsz", 224,
                 "--race-model", race, "--gender-model", gender]
        rc = run_job(args, "fairface", lean / "evaluation" / "calc_c3_demographic_preservation.py",
                     common + flags, work, {"YOLO_AUTOINSTALL": "false", "YOLO_CONFIG_DIR": str(work / "ultralytics")})
        report = complete_check(out / "c3_demographic_preservation_metadata.json", rc)
        ok = rc == 0 and report["status"] == "PASS" and report["rows"] == count and report["non_ok_rows"] == 0
        print("[{}] Preservation: {} matched pairs, {} non-OK rows; {}".format(
            "PASS" if ok else "NOT A CLEAN PASS", report["rows"], report["non_ok_rows"], report["status"]), flush=True)
        passed = passed and ok
    return 0 if passed else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as err:
        print("[ERROR] {}".format(err), file=sys.stderr)
        sys.exit(1)
