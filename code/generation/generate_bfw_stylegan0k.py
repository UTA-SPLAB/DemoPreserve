#!/usr/bin/env python3
"""Generate the paper's StyleGAN0-K layer-inheritance baselines.

The paper's notation is inclusive: StyleGAN0-3 keeps source layers 0..3
and takes layers 4..17 from a deterministic auxiliary identity.  Likewise,
StyleGAN0-4 keeps source layers 0..4 and takes layers 5..17 from the auxiliary
identity. This script defaults to K={3,4}, the two baselines needed for the
seven-method BFW/Subset100 comparison.

Inputs are a balanced single-W latent tree and the corresponding JPG image
tree. Every output preserves the source relative path and lowercase .jpg
filename.
"""

from __future__ import print_function

import argparse
import csv
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image


SCRIPT_VERSION = "1.1"
STYLE_LAYERS = 18
STYLE_DIM = 512
DISCOVERABLE_IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}

DEFAULT_DATASET_ROOT = Path(
    "/home/sadegh/Demographic_Preserving/"
    "BFWsubset_balanced_82x2_after_human"
)
DEFAULT_STYLEGAN2_ROOT = Path("/home/sadegh/generators-with-stylegan2")
DEFAULT_NETWORK = (
    DEFAULT_STYLEGAN2_ROOT / "networks" / "stylegan2-ffhq-config-f.pkl"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate deterministic StyleGAN0-K baselines. K is inclusive; "
            "for example, K=4 retains source layers 0..4."
        )
    )
    parser.add_argument(
        "--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=None,
        help="Defaults to DATASET_ROOT/BFW.",
    )
    parser.add_argument(
        "--latents-root",
        type=Path,
        default=None,
        help="Defaults to DATASET_ROOT/BFW_W.",
    )
    parser.add_argument(
        "--output-parent",
        type=Path,
        default=None,
        help="Defaults to DATASET_ROOT.",
    )
    parser.add_argument(
        "--cutoffs",
        type=int,
        nargs="+",
        default=[3, 4],
        help="Inclusive K values. Default: 3 4.",
    )
    parser.add_argument(
        "--stylegan2-root", type=Path, default=DEFAULT_STYLEGAN2_ROOT
    )
    parser.add_argument("--network", type=Path, default=DEFAULT_NETWORK)
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--expected-images", type=int, default=1312)
    parser.add_argument("--expected-demographics", type=int, default=8)
    parser.add_argument(
        "--expected-identities-per-demographic", type=int, default=82
    )
    parser.add_argument("--expected-images-per-identity", type=int, default=2)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument(
        "--output-prefix",
        default="BFW_StyleGAN",
        help="K=4 is written to OUTPUT_PARENT/BFW_StyleGAN04 by default.",
    )
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument(
        "--save-seed-images",
        dest="save_seed_images",
        action="store_true",
        help="Save the deterministic auxiliary identities (paper protocol).",
    )
    seed_group.add_argument(
        "--no-save-seed-images",
        dest="save_seed_images",
        action="store_false",
        help="Do not materialize auxiliary seed images (saves disk space).",
    )
    parser.set_defaults(save_seed_images=True)
    parser.add_argument(
        "--seed-output-name", default="BFW_StyleGAN_seed"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume only when each output root's saved configuration matches.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate inputs without loading TensorFlow or generating images.",
    )
    args = parser.parse_args()

    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.source_root = (
        args.source_root.expanduser().resolve()
        if args.source_root is not None
        else args.dataset_root / "BFW"
    )
    args.latents_root = (
        args.latents_root.expanduser().resolve()
        if args.latents_root is not None
        else args.dataset_root / "BFW_W"
    )
    args.output_parent = (
        args.output_parent.expanduser().resolve()
        if args.output_parent is not None
        else args.dataset_root
    )
    args.stylegan2_root = args.stylegan2_root.expanduser().resolve()
    args.network = args.network.expanduser().resolve()
    args.cutoffs = sorted(set(args.cutoffs))

    if not args.cutoffs:
        parser.error("At least one --cutoffs value is required")
    if any(k < 0 or k >= STYLE_LAYERS for k in args.cutoffs):
        parser.error("Every cutoff K must be between 0 and 17")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.expected_images < 1:
        parser.error("--expected-images must be positive")
    if args.expected_demographics < 1:
        parser.error("--expected-demographics must be positive")
    if args.expected_identities_per_demographic < 1:
        parser.error("--expected-identities-per-demographic must be positive")
    if args.expected_images_per_identity < 1:
        parser.error("--expected-images-per-identity must be positive")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    return args


def posix_relative(path, root):
    return PurePosixPath(*path.relative_to(root).parts).as_posix()


def stem_key(relative):
    return PurePosixPath(relative).with_suffix("").as_posix().casefold()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def deterministic_seed(relative_path, seed_base):
    """Implement SHA256(rel_path || seed_base) mod 2^32.

    The delimiter and decimal seed encoding are recorded in every config so
    the underspecified concatenation in the paper is exactly reproducible.
    """
    payload = (relative_path + "|seed_base=" + str(seed_base)).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest, byteorder="big", signed=False) % (2 ** 32)


def list_sources(root):
    index = {}
    non_jpg = []
    for path in sorted(root.rglob("*"), key=lambda p: p.as_posix().casefold()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in DISCOVERABLE_IMAGE_EXTENSIONS:
            continue
        if path.suffix != ".jpg":
            non_jpg.append(posix_relative(path, root))
            continue
        relative = posix_relative(path, root)
        key = stem_key(relative)
        if key in index:
            raise ValueError(
                "Ambiguous source stems: {} and {}".format(index[key][0], path)
            )
        index[key] = (path, relative)
    if non_jpg:
        raise ValueError(
            "Source tree must contain lowercase .jpg images only; found {} "
            "other image file(s), e.g. {}".format(len(non_jpg), non_jpg[:5])
        )
    return index


def list_latents(root):
    index = {}
    for path in sorted(root.rglob("*.npy"), key=lambda p: p.as_posix().casefold()):
        if not path.is_file():
            continue
        relative = posix_relative(path, root)
        key = stem_key(relative)
        if key in index:
            raise ValueError(
                "Ambiguous latent stems: {} and {}".format(index[key][0], path)
            )
        index[key] = (path, relative)
    return index


def load_single_w(path):
    value = np.load(str(path)).astype(np.float32).reshape(-1)
    if value.shape != (STYLE_DIM,):
        raise ValueError(
            "Expected a 512-D single-W latent, got {}: {}".format(
                value.shape, path
            )
        )
    if not np.all(np.isfinite(value)):
        raise ValueError("Latent contains NaN or Inf: {}".format(path))
    return value


def validate_inventory(
    source_root,
    latents_root,
    expected_images,
    expected_demographics,
    expected_identities_per_demographic,
    expected_images_per_identity,
):
    if not source_root.is_dir():
        raise FileNotFoundError("Source root not found: {}".format(source_root))
    if not latents_root.is_dir():
        raise FileNotFoundError("Latent root not found: {}".format(latents_root))

    sources = list_sources(source_root)
    latents = list_latents(latents_root)
    if len(sources) != expected_images:
        raise ValueError(
            "Expected {} source images, found {} under {}".format(
                expected_images, len(sources), source_root
            )
        )
    if len(latents) != expected_images:
        raise ValueError(
            "Expected {} latent files, found {} under {}".format(
                expected_images, len(latents), latents_root
            )
        )

    missing_sources = sorted(set(latents) - set(sources))
    missing_latents = sorted(set(sources) - set(latents))
    if missing_sources or missing_latents:
        raise ValueError(
            "Source/latent stem mismatch: {} latent(s) lack sources and {} "
            "source(s) lack latents. Examples: {} / {}".format(
                len(missing_sources),
                len(missing_latents),
                missing_sources[:3],
                missing_latents[:3],
            )
        )

    layout = {}
    for _key, (_path, relative) in sources.items():
        parts = PurePosixPath(relative).parts
        if len(parts) != 3:
            raise ValueError(
                "Expected demographic/identity/image, got {}".format(relative)
            )
        demographic, identity = parts[:2]
        layout.setdefault(demographic, {}).setdefault(identity, 0)
        layout[demographic][identity] += 1
    if len(layout) != expected_demographics:
        raise ValueError(
            "Expected {} demographics, found {}: {}".format(
                expected_demographics, len(layout), sorted(layout)
            )
        )
    problems = []
    for demographic, identities in sorted(layout.items()):
        if len(identities) != expected_identities_per_demographic:
            problems.append(
                "{} has {} identities".format(demographic, len(identities))
            )
        bad = [
            name
            for name, count in identities.items()
            if count != expected_images_per_identity
        ]
        if bad:
            problems.append(
                "{} has {} identities without exactly {} images".format(
                    demographic, len(bad), expected_images_per_identity
                )
            )
    if problems:
        raise ValueError("Unbalanced source inventory: " + "; ".join(problems))

    entries = []
    for key in sorted(sources):
        source_path, source_relative = sources[key]
        latent_path, _latent_relative = latents[key]
        entries.append((source_path, source_relative, latent_path))
    return entries


def add_stylegan2_to_path(stylegan2_root):
    if not (stylegan2_root / "dnnlib").is_dir():
        raise FileNotFoundError(
            "StyleGAN2 root does not contain dnnlib/: {}".format(stylegan2_root)
        )
    value = str(stylegan2_root)
    if value not in sys.path:
        sys.path.insert(0, value)


def load_generator(network, stylegan2_root):
    add_stylegan2_to_path(stylegan2_root)
    import dnnlib.tflib as tflib

    tflib.init_tf()
    with network.open("rb") as handle:
        _g, _d, gs = pickle.load(handle, encoding="latin1")

    def map_z(z_batch):
        ws = gs.components.mapping.run(z_batch.astype(np.float32), None)
        ws = np.asarray(ws, dtype=np.float32)
        if ws.shape != (len(z_batch), STYLE_LAYERS, STYLE_DIM):
            raise ValueError("Unexpected mapped WS shape: {}".format(ws.shape))
        if not np.all(np.isfinite(ws)):
            raise ValueError("Mapping network returned NaN or Inf")
        return ws

    def synthesize(ws_batch):
        ws_batch = np.asarray(ws_batch, dtype=np.float32)
        if ws_batch.ndim != 3 or ws_batch.shape[1:] != (
            STYLE_LAYERS,
            STYLE_DIM,
        ):
            raise ValueError("Unexpected WS batch shape: {}".format(ws_batch.shape))
        images = gs.components.synthesis.run(
            ws_batch,
            randomize_noise=False,
            output_transform={
                "func": tflib.convert_images_to_uint8,
                "nchw_to_nhwc": True,
            },
        )
        return np.asarray(images)

    return map_z, synthesize


def save_image_atomic(image, output_path, jpeg_quality):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(
        ".{}.tmp{}".format(output_path.stem, output_path.suffix)
    )
    pil_image = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")
    if output_path.suffix != ".jpg":
        raise ValueError(
            "Output path must end in lowercase .jpg: {}".format(output_path)
        )
    pil_image.save(
        str(temporary),
        format="JPEG",
        quality=jpeg_quality,
        subsampling=0,
        optimize=False,
    )
    os.replace(str(temporary), str(output_path))


def valid_image(path):
    if not path.is_file():
        return False
    try:
        with Image.open(str(path)) as image:
            image.verify()
        return True
    except Exception:
        return False


def write_json_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(path))


def write_csv_atomic(path, rows):
    fields = [
        "relative_path",
        "source_path",
        "latent_path",
        "seed",
        "seed_payload",
        "cutoff_k",
        "source_layers",
        "seed_layers",
        "output_path",
        "output_sha256",
    ]
    temporary = path.with_name("." + path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(temporary), str(path))


def ensure_output_config(root, config, resume):
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "_generation_config.json"
    existing_images = [
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in DISCOVERABLE_IMAGE_EXTENSIONS
    ]
    non_jpg = [path for path in existing_images if path.suffix != ".jpg"]
    if non_jpg:
        raise ValueError(
            "Output tree must contain lowercase .jpg images only: {} has {} "
            "other image file(s), e.g. {}".format(
                root,
                len(non_jpg),
                [str(path.relative_to(root)) for path in non_jpg[:5]],
            )
        )
    if config_path.is_file():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != config:
            raise RuntimeError(
                "Existing configuration differs: {}. Use a clean output root."
                .format(config_path)
            )
        if existing_images and not resume:
            raise FileExistsError(
                "{} already contains images; rerun with --resume".format(root)
            )
    elif existing_images:
        raise FileExistsError(
            "{} contains unrecorded images; refusing to overwrite".format(root)
        )
    write_json_atomic(config_path, config)


def count_images(root):
    return sum(
        1
        for path in root.rglob("*")
        if path.is_file() and path.suffix == ".jpg"
    )


def main():
    args = parse_args()
    if not args.network.is_file():
        raise FileNotFoundError("Network not found: {}".format(args.network))

    entries = validate_inventory(
        args.source_root,
        args.latents_root,
        args.expected_images,
        args.expected_demographics,
        args.expected_identities_per_demographic,
        args.expected_images_per_identity,
    )
    print("STYLEGAN0-K GENERATION")
    print("Sources/latents: {}".format(len(entries)))
    print("Cutoffs: {}".format(args.cutoffs))
    for cutoff in args.cutoffs:
        print(
            "  StyleGAN0-{}: source layers 0..{}, seed layers {}..17".format(
                cutoff, cutoff, cutoff + 1
            )
        )

    print("[PRECHECK] Validating all 512-D W latents...", flush=True)
    for _source_path, _relative, latent_path in entries:
        load_single_w(latent_path)

    if args.validate_only:
        print("[DONE] Input validation passed; no images were generated.")
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    network_hash = sha256_file(args.network)
    common_config = {
        "script_version": SCRIPT_VERSION,
        "method": "StyleGAN0-K inclusive layer inheritance",
        "source_root": str(args.source_root),
        "latents_root": str(args.latents_root),
        "network": str(args.network),
        "network_sha256": network_hash,
        "stylegan2_root": str(args.stylegan2_root),
        "style_layers": STYLE_LAYERS,
        "style_dim": STYLE_DIM,
        "seed_base": args.seed_base,
        "seed_scheme": (
            "int.from_bytes(SHA256(UTF8(posix_relative_path + "
            "'|seed_base=' + decimal_seed_base)), 'big') mod 2^32"
        ),
        "auxiliary_z": "NumPy RandomState(seed).randn(512), no truncation",
        "fixed_synthesis_noise": True,
        "jpeg_quality": args.jpeg_quality,
        "jpeg_subsampling": 0,
        "expected_images": args.expected_images,
        "expected_layout": {
            "demographics": args.expected_demographics,
            "identities_per_demographic": (
                args.expected_identities_per_demographic
            ),
            "images_per_identity": args.expected_images_per_identity,
        },
        "output_format": "lowercase .jpg only",
    }

    output_roots = {}
    configs = {}
    for cutoff in args.cutoffs:
        root = args.output_parent / (args.output_prefix + "{:02d}".format(cutoff))
        config = dict(common_config)
        config.update(
            {
                "cutoff_k": cutoff,
                "source_layers": "0:{} inclusive".format(cutoff),
                "seed_layers": "{}:17 inclusive".format(cutoff + 1),
                "output_root": str(root),
            }
        )
        ensure_output_config(root, config, args.resume)
        output_roots[cutoff] = root
        configs[cutoff] = config

    seed_root = args.output_parent / args.seed_output_name
    if args.save_seed_images:
        seed_config = dict(common_config)
        seed_config.update(
            {
                "method": "deterministic StyleGAN2 auxiliary seed identities",
                "output_root": str(seed_root),
            }
        )
        ensure_output_config(seed_root, seed_config, args.resume)

    print("[INFO] Loading TF1 StyleGAN2 network...", flush=True)
    map_z, synthesize = load_generator(args.network, args.stylegan2_root)
    manifests = {cutoff: [] for cutoff in args.cutoffs}
    seed_manifest = []

    for batch_start in range(0, len(entries), args.batch_size):
        batch = entries[batch_start : batch_start + args.batch_size]
        relative_paths = [relative for _source, relative, _latent in batch]
        output_paths = {
            cutoff: [
                output_roots[cutoff] / Path(*PurePosixPath(relative).parts)
                for relative in relative_paths
            ]
            for cutoff in args.cutoffs
        }
        seed_paths = [
            seed_root / Path(*PurePosixPath(relative).parts)
            for relative in relative_paths
        ]
        missing_by_cutoff = {
            cutoff: [
                index
                for index, path in enumerate(output_paths[cutoff])
                if not (args.resume and valid_image(path))
            ]
            for cutoff in args.cutoffs
        }
        missing_seed = (
            [
                index
                for index, path in enumerate(seed_paths)
                if not (args.resume and valid_image(path))
            ]
            if args.save_seed_images
            else []
        )

        need_generation = bool(missing_seed) or any(missing_by_cutoff.values())
        if need_generation:
            source_w = np.stack(
                [load_single_w(latent_path) for _s, _r, latent_path in batch],
                axis=0,
            )
            source_ws = np.repeat(source_w[:, None, :], STYLE_LAYERS, axis=1)
            seeds = [
                deterministic_seed(relative, args.seed_base)
                for relative in relative_paths
            ]
            z_batch = np.stack(
                [
                    np.random.RandomState(seed).randn(STYLE_DIM).astype(np.float32)
                    for seed in seeds
                ],
                axis=0,
            )
            seed_ws = map_z(z_batch)

            if missing_seed:
                images = synthesize(seed_ws[missing_seed])
                for local_index, image in zip(missing_seed, images):
                    save_image_atomic(
                        image, seed_paths[local_index], args.jpeg_quality
                    )

            for cutoff in args.cutoffs:
                missing = missing_by_cutoff[cutoff]
                if not missing:
                    continue
                mixed_ws = seed_ws[missing].copy()
                mixed_ws[:, : cutoff + 1, :] = source_ws[
                    missing, : cutoff + 1, :
                ]
                if not np.array_equal(
                    mixed_ws[:, : cutoff + 1, :],
                    source_ws[missing, : cutoff + 1, :],
                ):
                    raise RuntimeError("Source-layer inheritance check failed")
                if cutoff + 1 < STYLE_LAYERS and not np.array_equal(
                    mixed_ws[:, cutoff + 1 :, :],
                    seed_ws[missing, cutoff + 1 :, :],
                ):
                    raise RuntimeError("Seed-layer inheritance check failed")
                images = synthesize(mixed_ws)
                for local_index, image in zip(missing, images):
                    save_image_atomic(
                        image,
                        output_paths[cutoff][local_index],
                        args.jpeg_quality,
                    )

        for local_index, (source_path, relative, latent_path) in enumerate(batch):
            seed = deterministic_seed(relative, args.seed_base)
            seed_payload = relative + "|seed_base=" + str(args.seed_base)
            if args.save_seed_images:
                seed_path = seed_paths[local_index]
                if not valid_image(seed_path):
                    raise RuntimeError("Seed image missing or invalid: {}".format(seed_path))
                seed_manifest.append(
                    {
                        "relative_path": relative,
                        "source_path": str(source_path),
                        "latent_path": str(latent_path),
                        "seed": seed,
                        "seed_payload": seed_payload,
                        "cutoff_k": "",
                        "source_layers": "",
                        "seed_layers": "0:17",
                        "output_path": str(seed_path),
                        "output_sha256": sha256_file(seed_path),
                    }
                )
            for cutoff in args.cutoffs:
                output_path = output_paths[cutoff][local_index]
                if not valid_image(output_path):
                    raise RuntimeError(
                        "Output image missing or invalid: {}".format(output_path)
                    )
                manifests[cutoff].append(
                    {
                        "relative_path": relative,
                        "source_path": str(source_path),
                        "latent_path": str(latent_path),
                        "seed": seed,
                        "seed_payload": seed_payload,
                        "cutoff_k": cutoff,
                        "source_layers": "0:{}".format(cutoff),
                        "seed_layers": "{}:17".format(cutoff + 1),
                        "output_path": str(output_path),
                        "output_sha256": sha256_file(output_path),
                    }
                )

        completed = min(batch_start + len(batch), len(entries))
        if completed % 20 == 0 or completed == len(entries):
            for cutoff in args.cutoffs:
                write_csv_atomic(
                    output_roots[cutoff] / "_generation_manifest.csv",
                    manifests[cutoff],
                )
            if args.save_seed_images:
                write_csv_atomic(
                    seed_root / "_generation_manifest.csv", seed_manifest
                )
            print("[{}/{}] generated/validated".format(completed, len(entries)), flush=True)

    for cutoff in args.cutoffs:
        count = count_images(output_roots[cutoff])
        if count != args.expected_images:
            raise RuntimeError(
                "StyleGAN0-{} contains {} images; expected {}".format(
                    cutoff, count, args.expected_images
                )
            )
        print(
            "[OK] StyleGAN0-{}: {} images at {}".format(
                cutoff, count, output_roots[cutoff]
            )
        )
    if args.save_seed_images:
        count = count_images(seed_root)
        if count != args.expected_images:
            raise RuntimeError(
                "Seed root contains {} images; expected {}".format(
                    count, args.expected_images
                )
            )
        print("[OK] Auxiliary seeds: {} images at {}".format(count, seed_root))

    print("[DONE] Deterministic StyleGAN0-K generation complete.")


if __name__ == "__main__":
    main()
