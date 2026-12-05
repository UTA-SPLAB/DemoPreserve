#!/usr/bin/env python3
"""Align and invert the first N BFW images for every subject.

Default output layout (when run from stylegan2-ada-pytorch):

BFWsubset_data/
    BFW/                  # selected original images
    BFW_aligned/          # aligned JPG images
    BFW_W/                # W latent vectors (.npy)
    BFW_reconstruct/      # reconstructed images
    BFW_Pairs/            # aligned/reconstructed side-by-side images

Every image tree preserves the demographic/subject/filename hierarchy from BFW
and uses the .jpg extension. W vectors use .npy because they are numeric arrays.
"""

import argparse
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import torch
import torch.nn.functional as F

import dnnlib
import legacy


IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
RESAMPLE_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


def natural_key(value):
    """Sort 2 before 10 while remaining case-insensitive."""
    return [int(part) if part.isdigit() else part.casefold()
            for part in re.split(r"(\d+)", str(value))]


def list_selected_images(source_root: Path, images_per_subject: int):
    """Return (source_path, relative_path) for the first N images per subject."""
    if not source_root.is_dir():
        raise FileNotFoundError(f"BFW source directory does not exist: {source_root}")
    if images_per_subject < 1:
        raise ValueError("--images-per-subject must be at least 1")

    selected = []
    demographic_dirs = sorted(
        (path for path in source_root.iterdir() if path.is_dir()),
        key=lambda path: natural_key(path.name),
    )
    subjects_per_demographic = {}

    for demographic_dir in demographic_dirs:
        subject_dirs = sorted(
            (path for path in demographic_dir.iterdir() if path.is_dir()),
            key=lambda path: natural_key(path.name),
        )
        subjects_per_demographic[demographic_dir.name] = len(subject_dirs)

        for subject_dir in subject_dirs:
            images = sorted(
                (
                    path for path in subject_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in IMG_EXTS
                ),
                key=lambda path: natural_key(path.name),
            )
            if len(images) < images_per_subject:
                raise RuntimeError(
                    f"{subject_dir} contains {len(images)} image(s), but "
                    f"{images_per_subject} were requested"
                )

            for source_path in images[:images_per_subject]:
                source_rel = source_path.relative_to(source_root)
                selected.append((source_path, source_rel.with_suffix(".jpg")))

    if not selected:
        raise RuntimeError(f"No subject images were found below {source_root}")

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

    # Different source extensions with an identical stem would map to one JPG.
    jpg_names = {}
    for source_path, rel in selected:
        previous = jpg_names.get(rel)
        if previous is not None:
            raise RuntimeError(
                f"JPG filename collision: {previous} and {source_path} both map to {rel}"
            )
        jpg_names[rel] = source_path

    return selected, len(demographic_dirs), subjects_per_demographic


def materialize_subset(selected, subset_root: Path, overwrite: bool):
    """Save selected originals as JPG files with the same relative hierarchy."""
    copied = 0
    for source_path, rel in selected:
        destination = subset_root / rel
        if overwrite or not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(source_path) as source_image:
                source_image.convert("RGB").save(
                    destination, format="JPEG", quality=95, subsampling=0
                )
            copied += 1

        # Remove only a legacy selected-image copy created by the previous version.
        legacy_destination = subset_root / rel.with_suffix(source_path.suffix)
        if legacy_destination != destination and legacy_destination.is_file():
            legacy_destination.unlink()
    return copied


def align_selected_images(selected, args):
    """Run the non-recursive aligner only on selected images that need alignment."""
    by_subject = defaultdict(list)
    for _, rel in selected:
        aligned_path = args.aligned_root / rel
        legacy_png = aligned_path.with_suffix(".png")

        # Reuse PNGs made by the previous script version, but leave only the JPG.
        if not args.overwrite and not aligned_path.exists() and legacy_png.is_file():
            aligned_path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(legacy_png) as legacy_image:
                legacy_image.convert("RGB").save(
                    aligned_path, format="JPEG", quality=95, subsampling=0
                )
            legacy_png.unlink()

        if args.overwrite or not aligned_path.exists():
            by_subject[rel.parent].append(args.subset_root / rel)

    missing_count = sum(len(paths) for paths in by_subject.values())
    print(f"missing_aligned_images={missing_count}", flush=True)
    print(f"identity_dirs_to_align={len(by_subject)}", flush=True)

    for index, rel_parent in enumerate(
        sorted(by_subject, key=lambda path: natural_key(path.as_posix())), start=1
    ):
        destination_dir = args.aligned_root / rel_parent
        destination_dir.mkdir(parents=True, exist_ok=True)

        # The supplied aligner accepts a directory, not individual files. A temporary
        # input directory ensures it sees only the selected/missing images. Its PNG
        # output is converted to JPG before being placed in the final output tree.
        with tempfile.TemporaryDirectory(prefix="bfw_align_") as temporary_dir:
            temporary_input = Path(temporary_dir) / "input"
            temporary_output = Path(temporary_dir) / "output"
            temporary_input.mkdir()
            temporary_output.mkdir()
            for source_path in by_subject[rel_parent]:
                shutil.copy2(source_path, temporary_input / source_path.name)

            command = [
                sys.executable,
                str(args.align_script),
                "--output-size",
                str(args.align_size),
                str(temporary_input),
                str(temporary_output),
            ]
            result = subprocess.run(command, check=False)
            if result.returncode != 0:
                raise RuntimeError(
                    f"Alignment failed for {args.source_root / rel_parent} "
                    f"with exit status {result.returncode}"
                )

            for source_path in by_subject[rel_parent]:
                candidates = [
                    temporary_output / f"{source_path.stem}{extension}"
                    for extension in (".png", ".jpg", ".jpeg")
                ]
                generated_path = next(
                    (candidate for candidate in candidates if candidate.is_file()), None
                )
                final_jpg = destination_dir / f"{source_path.stem}.jpg"
                if generated_path is None:
                    # Keep exactly N images per identity even when the landmark
                    # detector misses a face. BFW images are already face crops, so
                    # a centered square fit is a useful deterministic fallback.
                    with Image.open(source_path) as source_image:
                        fallback = ImageOps.fit(
                            source_image.convert("RGB"),
                            (args.align_size, args.align_size),
                            method=RESAMPLE_LANCZOS,
                            centering=(0.5, 0.5),
                        )
                        fallback.save(
                            final_jpg, format="JPEG", quality=95, subsampling=0
                        )
                    print(
                        f"[WARN] no face detected; used centered JPG fallback: "
                        f"{args.source_root / rel_parent / source_path.name}",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    with Image.open(generated_path) as generated_image:
                        generated_image.convert("RGB").save(
                            final_jpg, format="JPEG", quality=95, subsampling=0
                        )

                legacy_png = destination_dir / f"{source_path.stem}.png"
                if legacy_png.is_file():
                    legacy_png.unlink()

        still_missing = [
            source_path.name
            for source_path in by_subject[rel_parent]
            if not (destination_dir / f"{source_path.stem}.jpg").exists()
        ]
        if still_missing:
            raise RuntimeError(
                f"Aligner did not create {len(still_missing)} expected file(s) in "
                f"{destination_dir}: {', '.join(still_missing)}"
            )

        if index % 25 == 0 or index == len(by_subject):
            print(f"align: {index}/{len(by_subject)}", flush=True)


def compute_w_statistics(G, device: torch.device, sample_count: int = 10000):
    """Compute the same W mean/std as the original projector, in smaller batches."""
    z_samples = np.random.RandomState(123).randn(sample_count, G.z_dim)
    w_batches = []
    with torch.no_grad():
        for start in range(0, sample_count, 1000):
            z = torch.from_numpy(z_samples[start:start + 1000]).to(device)
            w = G.mapping(z, None)[:, :1, :].cpu().numpy().astype(np.float32)
            w_batches.append(w)
    w_samples = np.concatenate(w_batches, axis=0)
    w_avg = np.mean(w_samples, axis=0, keepdims=True)
    w_std = (np.sum((w_samples - w_avg) ** 2) / sample_count) ** 0.5
    return w_avg, w_std


def project_w_only(
    G,
    vgg16,
    w_avg,
    w_std,
    target_chw_uint8: torch.Tensor,
    *,
    num_steps: int,
    device: torch.device,
):
    noise_bufs = {
        name: buffer
        for name, buffer in G.synthesis.named_buffers()
        if "noise_const" in name
    }

    target = target_chw_uint8.to(device=device, dtype=torch.float32)
    target = (target * (2 / 255.0)) - 1.0
    target = target.unsqueeze(0)
    target_ds = (
        target
        if target.shape[-1] <= 256
        else F.interpolate(target, size=(256, 256), mode="area")
    )
    target_feat = vgg16(target_ds, resize_images=False, return_lpips=True)

    w_opt = torch.tensor(w_avg, dtype=torch.float32, device=device, requires_grad=True)
    for buffer in noise_bufs.values():
        # A buffer can still be a gradient-tracked leaf from the preceding image.
        # Reset it without recording the in-place write, then optimize it normally.
        with torch.no_grad():
            buffer.copy_(torch.randn_like(buffer))
        buffer.requires_grad_(True)

    optimizer = torch.optim.Adam(
        [w_opt] + list(noise_bufs.values()), betas=(0.9, 0.999), lr=0.1
    )

    initial_learning_rate = 0.1
    initial_noise_factor = 0.05
    noise_ramp_length = 0.75
    lr_rampdown_length = 0.25
    lr_rampup_length = 0.05
    regularize_noise_weight = 1e5

    for step in range(num_steps):
        t = step / num_steps
        w_noise_scale = (
            w_std
            * initial_noise_factor
            * max(0.0, 1.0 - t / noise_ramp_length) ** 2
        )

        lr_ramp = min(1.0, (1.0 - t) / lr_rampdown_length)
        lr_ramp = 0.5 - 0.5 * np.cos(lr_ramp * np.pi)
        lr_ramp *= min(1.0, t / lr_rampup_length)
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = initial_learning_rate * lr_ramp

        w_noise = torch.randn_like(w_opt) * w_noise_scale
        ws = (w_opt + w_noise).repeat([1, G.mapping.num_ws, 1])
        synth = G.synthesis(ws, noise_mode="const")
        synth_ds = (
            synth
            if synth.shape[-1] <= 256
            else F.interpolate(synth, size=(256, 256), mode="area")
        )

        synth_feat = vgg16(synth_ds, resize_images=False, return_lpips=True)
        dist = (target_feat - synth_feat).square().sum()

        regularization = torch.zeros([], device=device)
        for noise in noise_bufs.values():
            current = noise[None, None, :, :]
            while True:
                regularization += (
                    (current * torch.roll(current, 1, 3)).mean().square()
                )
                regularization += (
                    (current * torch.roll(current, 1, 2)).mean().square()
                )
                if current.shape[2] <= 8:
                    break
                current = F.avg_pool2d(current, kernel_size=2)

        loss = dist + regularization * regularize_noise_weight
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            for noise in noise_bufs.values():
                noise -= noise.mean()
                noise *= noise.square().mean().rsqrt()

    return w_opt.detach()[0, 0].unsqueeze(0)  # [1, 512]


def synth_from_w(G, w_1x512: torch.Tensor, device: torch.device):
    w = w_1x512.to(device)
    ws = w.unsqueeze(1).repeat(1, G.mapping.num_ws, 1)
    return G.synthesis(ws, noise_mode="const")


def to_uint8(img_minus1_1: torch.Tensor, output_size: int):
    if img_minus1_1.shape[-1] != output_size:
        img_minus1_1 = F.interpolate(
            img_minus1_1, size=(output_size, output_size), mode="area"
        )
    image = (img_minus1_1.clamp(-1, 1) + 1) * (255 / 2)
    return image.permute(0, 2, 3, 1).to(torch.uint8)[0].cpu().numpy()


def save_rgb(array_uint8, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(array_uint8, "RGB")
    if output_path.suffix.lower() in (".jpg", ".jpeg"):
        image.save(output_path, format="JPEG", quality=95, subsampling=0)
    else:
        image.save(output_path)


def increment_counter(counter, lock, args):
    with lock:
        counter.value += 1
        if counter.value % args.print_every == 0 or counter.value == args.total_inv:
            print(f"invert: {counter.value}/{args.total_inv}", flush=True)


def invert_worker(gpu_id: int, jobs, args, counter, lock):
    # Each process sees exactly one physical GPU as cuda:0.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA GPU {gpu_id} is not available")
    device = torch.device("cuda:0")

    with dnnlib.util.open_url(str(args.network)) as network_file:
        G = (
            legacy.load_network_pkl(network_file)["G_ema"]
            .eval()
            .requires_grad_(False)
            .to(device)
        )

    w_avg, w_std = compute_w_statistics(G, device)
    with dnnlib.util.open_url(args.vgg16_url) as vgg_file:
        # TorchScript modules do not support Module.requires_grad_() in some
        # PyTorch releases. The pretrained LPIPS VGG is loaded in eval mode,
        # matching the official StyleGAN projector implementation.
        vgg16 = torch.jit.load(vgg_file).eval().to(device)

    for aligned_path, source_rel in jobs:
        w_output = args.out_w_root / source_rel.with_suffix(".npy")
        reconstruction_output = args.out_recon_root / source_rel
        pair_output = args.out_pairs_root / source_rel

        if (
            not args.overwrite
            and w_output.exists()
            and reconstruction_output.exists()
            and pair_output.exists()
        ):
            increment_counter(counter, lock, args)
            continue

        with Image.open(aligned_path) as opened_image:
            pil_image = opened_image.convert("RGB").resize(
                (args.size, args.size), RESAMPLE_LANCZOS
            )
        target_uint8 = np.asarray(pil_image, dtype=np.uint8)
        target_chw = torch.from_numpy(target_uint8.transpose(2, 0, 1).copy()).to(
            torch.uint8
        )

        w = project_w_only(
            G,
            vgg16,
            w_avg,
            w_std,
            target_chw,
            num_steps=args.steps,
            device=device,
        )
        w_output.parent.mkdir(parents=True, exist_ok=True)
        np.save(w_output, w.cpu().numpy())

        synth = synth_from_w(G, w, device=device)
        reconstruction_uint8 = to_uint8(synth, output_size=args.size)
        save_rgb(reconstruction_uint8, reconstruction_output)

        pair = np.concatenate([target_uint8, reconstruction_uint8], axis=1)
        save_rgb(pair, pair_output)
        increment_counter(counter, lock, args)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Invert the first N images of every BFW subject into W vectors."
    )
    parser.add_argument("--network", required=True, help="StyleGAN network pickle")
    parser.add_argument(
        "--source-root", type=Path, default=Path("/home/sadegh/Original/BFW")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("BFWsubset_data")
    )
    parser.add_argument("--images-per-subject", type=int, default=2)
    parser.add_argument("--align-script", type=Path, default=Path("align_images.py"))
    parser.add_argument("--align-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--print-every", type=int, default=50)
    parser.add_argument("--overwrite", action="store_true")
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
    args.output_root = args.output_root.resolve()
    args.align_script = args.align_script.resolve()
    args.subset_root = args.output_root / "BFW"
    args.aligned_root = args.output_root / "BFW_aligned"
    args.out_w_root = args.output_root / "BFW_W"
    args.out_recon_root = args.output_root / "BFW_reconstruct"
    args.out_pairs_root = args.output_root / "BFW_Pairs"

    if not args.align_script.is_file():
        raise FileNotFoundError(f"Alignment script does not exist: {args.align_script}")

    selected, demographic_count, subjects_per_demographic = list_selected_images(
        args.source_root, args.images_per_subject
    )
    subject_count = sum(subjects_per_demographic.values())
    print(f"source_root={args.source_root}", flush=True)
    print(f"output_root={args.output_root}", flush=True)
    print(f"demographics={demographic_count}", flush=True)
    print(f"subjects={subject_count}", flush=True)
    print(f"selected_images={len(selected)}", flush=True)

    copied = materialize_subset(selected, args.subset_root, args.overwrite)
    print(f"selected_originals_copied={copied}", flush=True)
    align_selected_images(selected, args)

    jobs = [
        (args.aligned_root / rel, rel)
        for _, rel in selected
    ]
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
            target=invert_worker,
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
