#!/usr/bin/env python3
"""Generate the three pre-declared c3 edits used for dataset comparison.

Default BFW outputs (all use candidate c3 and protect gender +
race_black_svm):

  1. BFW_C_race_black_svm_c3_delta28
  2. BFW_C_race_black_svm_c3_delta32
  3. BFW_C_race_black_svm_c3_delta32_vpush4

The third setting uses the largest vertical-push magnitude in the paper
(beta=4) while keeping delta=32, so its difference from setting 2 isolates
the effect of the vertical push.  The vertical push is deliberately outside
the protected nullspace, as in Eq. (11); it must therefore be reported as a
privacy-strengthening variant rather than as a pure nullspace edit.

This script follows the paper protocol:

  * source latents are single-W, shape (512,)
  * W is tiled to 18 StyleGAN2 synthesis layers
  * layers 0:3 are frozen and layers 4:17 are edited
  * the same deterministic c3 proposal is reused for all three settings
  * the proposal is projected away from gender and race_black_svm
  * T=64 and step size is delta/T
  * synthesis noise is fixed
  * no style shrink is applied

The defaults match the balanced BFW directory.  The inventory and output-name
arguments also allow the exact same protocol to be applied to Subset100.  The
StyleGAN2 network and direction directory are required command-line inputs.
"""

import argparse
import csv
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path, PurePosixPath
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


SCRIPT_VERSION = "1.6-c3"
CANDIDATE_INDEX = 3
CANDIDATE_LABEL = f"c{CANDIDATE_INDEX}"
STYLE_LAYERS = 18
STYLE_DIM = 512
FIRST_EDITED_LAYER = 4
TAIL_LAYERS = STYLE_LAYERS - FIRST_EDITED_LAYER
TAIL_DIM = TAIL_LAYERS * STYLE_DIM
DISCOVERABLE_IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}
EXPECTED_DEMOGRAPHICS = 8
EXPECTED_IDENTITIES_PER_DEMOGRAPHIC = 82
EXPECTED_IMAGES_PER_IDENTITY = 2

DEFAULT_DATASET_ROOT = Path(
    "/home/sadegh/Demographic_Preserving/"
    "BFWsubset_balanced_82x2_after_human"
)


class EditSetting(NamedTuple):
    name: str
    delta: float
    vertical_push: float


def edit_settings(dataset_prefix: str) -> Tuple[EditSetting, ...]:
    """Return the three fixed settings with dataset-specific output names."""
    return (
        EditSetting(
            f"{dataset_prefix}_C_race_black_svm_{CANDIDATE_LABEL}_delta28",
            28.0,
            0.0,
        ),
        EditSetting(
            f"{dataset_prefix}_C_race_black_svm_{CANDIDATE_LABEL}_delta32",
            32.0,
            0.0,
        ),
        EditSetting(
            f"{dataset_prefix}_C_race_black_svm_{CANDIDATE_LABEL}_delta32_vpush4",
            32.0,
            4.0,
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the three paper-compatible c3 edit datasets for BFW "
            "or another balanced demographic dataset such as Subset100."
        )
    )
    parser.add_argument(
        "--dataset-prefix",
        default="BFW",
        help=(
            "Prefix used in output folder names. For Subset100 pass "
            "--dataset-prefix Subset100."
        ),
    )
    parser.add_argument(
        "--latents-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT / "BFW_W",
        help="Single-W latent tree whose paths match --source-root.",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT / "BFW",
        help="Source-image tree organized as demographic/identity/image.",
    )
    parser.add_argument(
        "--output-parent",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Parent directory in which the three output datasets are made.",
    )
    parser.add_argument(
        "--directions-root",
        type=Path,
        required=True,
        help="Directory containing gender.npy and race_black_svm.npy.",
    )
    parser.add_argument(
        "--network",
        type=Path,
        required=True,
        help="TF1 StyleGAN2 FFHQ network pickle.",
    )
    parser.add_argument(
        "--stylegan2-root",
        type=Path,
        default=None,
        help="TF1 StyleGAN2 repository containing dnnlib/ (optional).",
    )
    parser.add_argument(
        "--gender-direction",
        default="gender",
        help="Gender direction filename without .npy.",
    )
    parser.add_argument(
        "--race-direction",
        default="race_black_svm",
        help="Selected race direction filename without .npy.",
    )
    parser.add_argument(
        "--confirm-black-boundary-alias",
        action="store_true",
        help=(
            "Required if --race-direction is not named race_black_svm. Use "
            "only after confirming that the differently named file is the "
            "same Black-vs-rest SVM boundary used by the paper."
        ),
    )
    parser.add_argument(
        "--race-bias",
        type=float,
        required=True,
        help=(
            "Intercept b for the race boundary score u^T w + b used to "
            "choose the vertical-push side. Pass 0 only when the saved "
            "boundary uses the paper's zero-threshold convention."
        ),
    )
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument(
        "--expected-images",
        type=int,
        default=1312,
        help="Expected image/latent count (use 1600 for Subset100).",
    )
    parser.add_argument(
        "--expected-demographics",
        type=int,
        default=EXPECTED_DEMOGRAPHICS,
    )
    parser.add_argument(
        "--expected-identities-per-demographic",
        type=int,
        default=EXPECTED_IDENTITIES_PER_DEMOGRAPHIC,
        help="Use 100 for Subset100.",
    )
    parser.add_argument(
        "--expected-images-per-identity",
        type=int,
        default=EXPECTED_IMAGES_PER_IDENTITY,
    )
    parser.add_argument(
        "--metadata-prefix",
        default=None,
        help=(
            "Prefix for the run config/manifest. Defaults to a normalized "
            "form of --dataset-prefix."
        ),
    )
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip output images that already exist after validating config.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate paths, inventory, and directions without loading the GAN.",
    )
    args = parser.parse_args()

    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.expected_images <= 0:
        parser.error("--expected-images must be positive")
    if args.expected_demographics <= 0:
        parser.error("--expected-demographics must be positive")
    if args.expected_identities_per_demographic <= 0:
        parser.error("--expected-identities-per-demographic must be positive")
    if args.expected_images_per_identity <= 0:
        parser.error("--expected-images-per-identity must be positive")
    args.dataset_prefix = args.dataset_prefix.strip()
    if not args.dataset_prefix or any(
        character in args.dataset_prefix for character in "/\\"
    ):
        parser.error("--dataset-prefix must be a non-empty folder-safe name")
    if args.metadata_prefix is None:
        normalized = "".join(
            character.lower() if character.isalnum() else "_"
            for character in args.dataset_prefix
        ).strip("_")
        args.metadata_prefix = (
            f"{normalized}_ours_{CANDIDATE_LABEL}_generation"
        )
    if not args.metadata_prefix or any(
        character in args.metadata_prefix for character in "/\\"
    ):
        parser.error("--metadata-prefix must be a non-empty filename prefix")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    if not np.isfinite(args.race_bias):
        parser.error("--race-bias must be finite")
    if (
        Path(args.race_direction).stem != "race_black_svm"
        and not args.confirm_black_boundary_alias
    ):
        parser.error(
            "A nonstandard race direction name can mislabel the output. "
            "Verify that it is the paper's Black-vs-rest SVM boundary, then "
            "rerun with --confirm-black-boundary-alias."
        )
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory_sha256(entries: Sequence[Tuple[str, Path]]) -> str:
    """Fingerprint relative paths and file bytes in a deterministic order."""
    digest = hashlib.sha256()
    for relative, path in sorted(entries, key=lambda item: item[0].casefold()):
        encoded = relative.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def direction_path(root: Path, name: str) -> Path:
    path = root / name
    if path.suffix.lower() != ".npy":
        path = path.with_suffix(".npy")
    return path


def load_w_direction(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Required direction not found: {path}")
    stored = np.load(path).astype(np.float64)
    if not np.all(np.isfinite(stored)):
        raise ValueError(f"Direction contains NaN or Inf: {path}")

    if stored.size == STYLE_DIM:
        value = stored.reshape(STYLE_DIM)
    elif stored.size == STYLE_LAYERS * STYLE_DIM:
        ws_direction = stored.reshape(STYLE_LAYERS, STYLE_DIM)
        reference = ws_direction[0]
        differences = np.abs(ws_direction - reference[None, :])
        max_difference = float(np.max(differences))
        if not np.allclose(
            ws_direction,
            reference[None, :],
            rtol=1e-6,
            atol=1e-8,
        ):
            raise ValueError(
                f"{path} stores {STYLE_LAYERS} non-identical WS rows "
                f"(maximum row difference={max_difference:.8g}). This is a "
                "genuine W+ direction and cannot be used for the paper's "
                "single-W boundary method. Supply the corresponding 512-D "
                "W-space direction instead."
            )
        value = np.mean(ws_direction, axis=0)
        print(
            f"[INFO] {path}: collapsed {STYLE_LAYERS} repeated WS rows "
            "to one 512-D W direction.",
            flush=True,
        )
    else:
        raise ValueError(
            f"{path} has stored shape {stored.shape} ({stored.size} values); "
            "the paper requires a 512-D single-W boundary normal, or an "
            "18x512 storage array whose rows are identical copies of it."
        )
    norm = float(np.linalg.norm(value))
    if norm <= 1e-12:
        raise ValueError(f"Direction has zero norm: {path}")
    return value


def direction_storage_metadata(path: Path) -> Dict[str, object]:
    stored = np.load(path, mmap_mode="r")
    return {
        "stored_shape": list(stored.shape),
        "stored_values": int(stored.size),
        "interpretation": (
            "direct 512-D W normal"
            if stored.size == STYLE_DIM
            else "18 repeated WS rows collapsed to one 512-D W normal"
        ),
    }


def lift_w_direction_to_tail(direction: np.ndarray) -> np.ndarray:
    lifted = np.tile(direction[None, :], (TAIL_LAYERS, 1)).reshape(-1)
    norm = float(np.linalg.norm(lifted))
    if norm <= 1e-12:
        raise ValueError("Lifted tail direction has zero norm")
    return (lifted / norm).astype(np.float64)


def orthonormal_span(columns: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    matrix = np.stack(columns, axis=1).astype(np.float64)
    left, singular_values, _ = np.linalg.svd(matrix, full_matrices=False)
    tolerance = max(matrix.shape) * np.finfo(np.float64).eps * singular_values[0]
    rank = int(np.sum(singular_values > tolerance))
    if rank != len(columns):
        raise ValueError(
            "Protected directions are rank deficient: "
            f"rank={rank}, requested={len(columns)}, "
            f"singular_values={singular_values.tolist()}"
        )
    return left[:, :rank], singular_values


def project_and_normalize(proposal: np.ndarray, basis: np.ndarray) -> Tuple[np.ndarray, float]:
    projected = proposal - basis @ (basis.T @ proposal)
    norm = float(np.linalg.norm(projected))
    if not np.isfinite(norm) or norm <= 1e-8:
        raise ValueError(f"Projected proposal is degenerate (norm={norm})")
    direction = projected / norm
    residual = float(np.max(np.abs(basis.T @ direction)))
    if residual > 1e-6:
        raise RuntimeError(f"Nullspace residual is too large: {residual}")
    return direction.astype(np.float32), residual


def deterministic_seed(relative_stem: str, candidate_index: int, base_seed: int) -> int:
    if candidate_index < 1:
        raise ValueError("candidate_index is one-based and must be >= 1")
    # Match the original Subset100 convention: c3 is zero-based k=2.
    k_zero_based = candidate_index - 1
    payload = f"{relative_stem}|k={k_zero_based}|seed={base_seed}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False) % (2**32 - 1)


def normalized_relative_stem(path: Path, root: Path) -> str:
    relative = path.relative_to(root).with_suffix("")
    return PurePosixPath(*relative.parts).as_posix()


def build_source_index(root: Path) -> Dict[str, Tuple[Path, Path]]:
    index: Dict[str, Tuple[Path, Path]] = {}
    for path in sorted(root.rglob("*"), key=lambda p: p.as_posix().lower()):
        if (
            not path.is_file()
            or path.suffix.lower() not in DISCOVERABLE_IMAGE_EXTENSIONS
        ):
            continue
        relative = path.relative_to(root)
        key = PurePosixPath(*relative.with_suffix("").parts).as_posix().casefold()
        if key in index:
            raise ValueError(
                "Ambiguous source-image stems: "
                f"{index[key][0]} and {path}"
            )
        index[key] = (path, relative)
    return index


def validate_inventory(
    latents_root: Path,
    source_root: Path,
    expected_images: int,
    expected_demographics: int,
    expected_identities_per_demographic: int,
    expected_images_per_identity: int,
) -> Tuple[List[Path], Dict[str, Tuple[Path, Path]]]:
    if not latents_root.is_dir():
        raise FileNotFoundError(f"Latent root not found: {latents_root}")
    if not source_root.is_dir():
        raise FileNotFoundError(f"Source root not found: {source_root}")

    latent_paths = sorted(
        (path for path in latents_root.rglob("*.npy") if path.is_file()),
        key=lambda p: p.as_posix().lower(),
    )
    source_index = build_source_index(source_root)

    if len(latent_paths) != expected_images:
        raise ValueError(
            f"Expected {expected_images} latent files, found {len(latent_paths)} "
            f"under {latents_root}"
        )
    if len(source_index) != expected_images:
        raise ValueError(
            f"Expected {expected_images} source images, found {len(source_index)} "
            f"under {source_root}"
        )

    latent_keys: Dict[str, Path] = {}
    for path in latent_paths:
        stem = normalized_relative_stem(path, latents_root)
        key = stem.casefold()
        if key in latent_keys:
            raise ValueError(f"Duplicate latent stem: {latent_keys[key]} and {path}")
        latent_keys[key] = path

    missing_sources = sorted(set(latent_keys) - set(source_index))
    missing_latents = sorted(set(source_index) - set(latent_keys))
    if missing_sources or missing_latents:
        message = ["Latent/source relative-path mismatch."]
        if missing_sources:
            message.append(
                f"No source for {len(missing_sources)} latent(s), e.g. "
                f"{missing_sources[:5]}"
            )
        if missing_latents:
            message.append(
                f"No latent for {len(missing_latents)} source(s), e.g. "
                f"{missing_latents[:5]}"
            )
        raise ValueError(" ".join(message))

    non_jpg = [
        str(relative)
        for _, relative in source_index.values()
        if relative.suffix.lower() not in {".jpg", ".jpeg"}
    ]
    if non_jpg:
        raise ValueError(
            "The source is expected to contain only JPG files; "
            f"found {len(non_jpg)} non-JPG file(s), e.g. {non_jpg[:5]}"
        )

    layout: Dict[str, Dict[str, int]] = {}
    invalid_layout: List[str] = []
    for _, relative in source_index.values():
        if len(relative.parts) != 3:
            invalid_layout.append(PurePosixPath(*relative.parts).as_posix())
            continue
        demographic, identity = relative.parts[0], relative.parts[1]
        identities = layout.setdefault(demographic, {})
        identities[identity] = identities.get(identity, 0) + 1
    if invalid_layout:
        raise ValueError(
            "Expected source paths of the form demographic/identity/image; "
            f"invalid examples: {invalid_layout[:5]}"
        )
    if len(layout) != expected_demographics:
        raise ValueError(
            f"Expected {expected_demographics} demographic folders, "
            f"found {len(layout)}: {sorted(layout)}"
        )
    layout_problems: List[str] = []
    for demographic, identities in sorted(layout.items()):
        if len(identities) != expected_identities_per_demographic:
            layout_problems.append(
                f"{demographic}: {len(identities)} identities"
            )
        bad_counts = {
            identity: count
            for identity, count in identities.items()
            if count != expected_images_per_identity
        }
        if bad_counts:
            layout_problems.append(
                f"{demographic}: {len(bad_counts)} identities do not have "
                f"exactly {expected_images_per_identity} images; "
                f"examples={list(bad_counts.items())[:5]}"
            )
    if layout_problems:
        raise ValueError("Unbalanced source layout: " + "; ".join(layout_problems))

    return latent_paths, source_index


def add_stylegan2_to_path(network: Path, explicit_root: Optional[Path]) -> Path:
    candidates: List[Path] = []
    if explicit_root is not None:
        candidates.append(explicit_root)
    environment_root = os.environ.get("STYLEGAN2_TF1_ROOT")
    if environment_root:
        candidates.append(Path(environment_root))
    candidates.extend(
        [
            Path.cwd(),
            Path(__file__).resolve().parent,
            network.resolve().parent,
            network.resolve().parent.parent,
        ]
    )

    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if (candidate / "dnnlib").is_dir():
            value = str(candidate)
            if value not in sys.path:
                sys.path.insert(0, value)
            return candidate
    raise ModuleNotFoundError(
        "Could not locate the TF1 StyleGAN2 repository containing dnnlib/. "
        "Pass --stylegan2-root or set STYLEGAN2_TF1_ROOT."
    )


def load_synthesizer(network: Path, stylegan2_root: Optional[Path]):
    add_stylegan2_to_path(network, stylegan2_root)
    import dnnlib.tflib as tflib

    tflib.init_tf()
    with network.open("rb") as handle:
        _generator, _discriminator, synthesis_network = pickle.load(
            handle, encoding="latin1"
        )

    def synthesize(batch_ws: np.ndarray) -> np.ndarray:
        if batch_ws.ndim != 3 or batch_ws.shape[1:] != (STYLE_LAYERS, STYLE_DIM):
            raise ValueError(f"Unexpected WS batch shape: {batch_ws.shape}")
        images = synthesis_network.components.synthesis.run(
            batch_ws.astype(np.float32),
            randomize_noise=False,
            output_transform={
                "func": tflib.convert_images_to_uint8,
                "nchw_to_nhwc": True,
            },
        )
        return images

    return synthesize


def load_single_w(path: Path) -> np.ndarray:
    latent = np.load(path).astype(np.float32).reshape(-1)
    if latent.shape != (STYLE_DIM,):
        raise ValueError(f"Expected a 512-D single-W latent, got {latent.shape}: {path}")
    if not np.all(np.isfinite(latent)):
        raise ValueError(f"Latent contains NaN or Inf: {path}")
    return latent


def make_edited_ws(
    w0: np.ndarray,
    projected_direction: np.ndarray,
    race_tail_unit: np.ndarray,
    race_side: float,
    setting: EditSetting,
    steps: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    ws = np.tile(w0[None, :], (STYLE_LAYERS, 1)).astype(np.float32)
    coarse_copy = ws[:FIRST_EDITED_LAYER].copy()
    original_tail = ws[FIRST_EDITED_LAYER:, :].astype(np.float64).copy()
    expected_push = np.zeros(TAIL_DIM, dtype=np.float64)

    if setting.vertical_push > 0:
        push = (
            setting.vertical_push
            * race_side
            * race_tail_unit.reshape(TAIL_LAYERS, STYLE_DIM)
        )
        ws[FIRST_EDITED_LAYER:, :] += push.astype(np.float32)
        expected_push = push.reshape(-1).astype(np.float64)
        push_norm = float(np.linalg.norm(push))
        if not np.isclose(push_norm, setting.vertical_push, rtol=1e-6, atol=1e-6):
            raise RuntimeError(
                f"Vertical-push norm {push_norm} != beta {setting.vertical_push}"
            )

    direction = projected_direction.reshape(TAIL_LAYERS, STYLE_DIM)
    step_size = setting.delta / float(steps)
    for _ in range(steps):
        ws[FIRST_EDITED_LAYER:, :] += step_size * direction

    if not np.array_equal(ws[:FIRST_EDITED_LAYER], coarse_copy):
        raise RuntimeError("Frozen StyleGAN2 layers 0:3 changed")

    expected_walk = setting.delta * projected_direction.astype(np.float64)
    expected_total = expected_push + expected_walk
    actual_total = (
        ws[FIRST_EDITED_LAYER:, :].astype(np.float64) - original_tail
    ).reshape(-1)
    if not np.allclose(actual_total, expected_total, rtol=2e-5, atol=2e-4):
        max_error = float(np.max(np.abs(actual_total - expected_total)))
        raise RuntimeError(
            f"Accumulated edit differs from the requested movement "
            f"(max absolute error={max_error})"
        )

    actual_walk = actual_total - expected_push
    walk_norm = float(np.linalg.norm(actual_walk))
    push_norm = float(np.linalg.norm(expected_push))
    total_norm = float(np.linalg.norm(actual_total))
    if not np.isclose(walk_norm, setting.delta, rtol=2e-5, atol=2e-4):
        raise RuntimeError(f"Walk norm {walk_norm} != delta {setting.delta}")
    if not np.isclose(
        push_norm, setting.vertical_push, rtol=1e-6, atol=1e-6
    ):
        raise RuntimeError(
            f"Push norm {push_norm} != beta {setting.vertical_push}"
        )

    return ws, {
        "actual_walk_norm": walk_norm,
        "actual_push_norm": push_norm,
        "actual_total_norm": total_norm,
        "max_movement_error": float(
            np.max(np.abs(actual_total - expected_total))
        ),
    }


def save_image(image: np.ndarray, output_path: Path, jpeg_quality: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.stem}.tmp{output_path.suffix}")
    pil_image = Image.fromarray(image, mode="RGB")
    if output_path.suffix != ".jpg":
        raise ValueError(f"Output path must end in lowercase .jpg: {output_path}")
    pil_image.save(
        temporary,
        format="JPEG",
        quality=jpeg_quality,
        subsampling=0,
        optimize=False,
    )
    os.replace(temporary, output_path)


def write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_csv_atomic(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def read_manifest_index(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.is_file():
        return {}
    output: Dict[str, Dict[str, str]] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            relative = row.get("relative_path", "")
            if not relative:
                raise ValueError(f"Manifest row lacks relative_path: {path}")
            if relative in output:
                raise ValueError(
                    f"Duplicate relative_path {relative!r} in {path}"
                )
            output[relative] = row
    return output


def resume_file_matches(
    path: Path,
    manifest_row: Optional[Dict[str, str]],
    hash_field: str,
) -> bool:
    if not path.is_file() or manifest_row is None:
        return False
    expected_hash = manifest_row.get(hash_field, "")
    if len(expected_hash) != 64:
        return False
    try:
        with Image.open(path) as image:
            image.verify()
        return sha256_file(path) == expected_hash
    except Exception:
        return False


def count_images(root: Path) -> int:
    return sum(
        1
        for path in root.rglob("*")
        if path.is_file() and path.suffix == ".jpg"
    )


def non_jpg_images(root: Path) -> List[Path]:
    if not root.exists():
        return []
    return [
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in DISCOVERABLE_IMAGE_EXTENSIONS
        and path.suffix != ".jpg"
    ]


def main() -> None:
    args = parse_args()
    args.latents_root = args.latents_root.expanduser().resolve()
    args.source_root = args.source_root.expanduser().resolve()
    args.output_parent = args.output_parent.expanduser().resolve()
    args.directions_root = args.directions_root.expanduser().resolve()
    args.network = args.network.expanduser().resolve()
    if args.stylegan2_root is not None:
        args.stylegan2_root = args.stylegan2_root.expanduser().resolve()

    if not args.network.is_file():
        raise FileNotFoundError(f"Network not found: {args.network}")

    gender_path = direction_path(args.directions_root, args.gender_direction)
    race_path = direction_path(args.directions_root, args.race_direction)
    gender_raw = load_w_direction(gender_path)
    race_raw = load_w_direction(race_path)

    gender_tail = lift_w_direction_to_tail(gender_raw)
    race_tail = lift_w_direction_to_tail(race_raw)
    protected_basis, singular_values = orthonormal_span(
        [gender_tail, race_tail]
    )

    latent_paths, source_index = validate_inventory(
        args.latents_root,
        args.source_root,
        args.expected_images,
        args.expected_demographics,
        args.expected_identities_per_demographic,
        args.expected_images_per_identity,
    )

    settings = edit_settings(args.dataset_prefix)

    print("[PRECHECK] Validating all latent arrays...", flush=True)
    for latent_path in latent_paths:
        load_single_w(latent_path)

    print("[PRECHECK] Fingerprinting inputs and network...", flush=True)
    latent_inventory_hash = inventory_sha256(
        [
            (
                PurePosixPath(
                    *path.relative_to(args.latents_root).parts
                ).as_posix(),
                path,
            )
            for path in latent_paths
        ]
    )
    source_inventory_hash = inventory_sha256(
        [
            (PurePosixPath(*relative.parts).as_posix(), path)
            for path, relative in source_index.values()
        ]
    )

    output_roots = {
        setting.name: args.output_parent / setting.name
        for setting in settings
    }
    metadata_path = args.output_parent / f"{args.metadata_prefix}_config.json"
    manifest_path = args.output_parent / f"{args.metadata_prefix}_manifest.csv"

    network_metadata: Dict[str, object] = {
        "path": str(args.network),
        "size_bytes": args.network.stat().st_size,
        "mtime_ns": args.network.stat().st_mtime_ns,
        "sha256": sha256_file(args.network),
    }

    metadata = {
        "script_version": SCRIPT_VERSION,
        "dataset_prefix": args.dataset_prefix,
        "method": "paper tail-only projected nullspace edit",
        "candidate": CANDIDATE_LABEL,
        "candidate_index_one_based": CANDIDATE_INDEX,
        "base_seed": args.base_seed,
        "steps": args.steps,
        "frozen_layers": "0:3",
        "edited_layers": "4:17",
        "style_shrink": 0.0,
        "fixed_synthesis_noise": True,
        "latents_root": str(args.latents_root),
        "source_root": str(args.source_root),
        "expected_images": args.expected_images,
        "latent_inventory_sha256": latent_inventory_hash,
        "source_inventory_sha256": source_inventory_hash,
        "jpeg_quality": args.jpeg_quality,
        "jpeg_subsampling": 0,
        "projector": "rank-aware SVD over lifted tail-space normals",
        "proposal_distribution": "NumPy RandomState Gaussian float64",
        "vertical_push_tie_rule": "score == 0 maps to sigma +1",
        "expected_layout": {
            "demographics": args.expected_demographics,
            "identities_per_demographic": (
                args.expected_identities_per_demographic
            ),
            "images_per_identity": args.expected_images_per_identity,
        },
        "network": network_metadata,
        "directions": {
            "gender": {
                "name": args.gender_direction,
                "path": str(gender_path),
                "sha256": sha256_file(gender_path),
                **direction_storage_metadata(gender_path),
            },
            "race": {
                "canonical_boundary": "race_black_svm",
                "name": args.race_direction,
                "nonstandard_name_confirmed_as_alias": bool(
                    args.confirm_black_boundary_alias
                ),
                "path": str(race_path),
                "sha256": sha256_file(race_path),
                **direction_storage_metadata(race_path),
                "bias": args.race_bias,
                "score": "u^T w + bias",
            },
            "protected_rank": int(protected_basis.shape[1]),
            "singular_values": singular_values.tolist(),
        },
        "settings": [setting._asdict() for setting in settings],
        "output_roots": {
            key: str(value) for key, value in output_roots.items()
        },
        "output_naming": "exact source relative path and JPG filename",
    }

    print(f"{args.dataset_prefix} PAPER EDIT GENERATION", flush=True)
    print(f"Latents: {len(latent_paths)}", flush=True)
    print(f"Sources: {len(source_index)}", flush=True)
    print(f"Protected rank: {protected_basis.shape[1]}", flush=True)
    for setting in settings:
        print(
            f"  {setting.name}: delta={setting.delta:g}, "
            f"beta={setting.vertical_push:g}",
            flush=True,
        )

    if args.validate_only:
        print("[DONE] Validation passed; no images were generated.", flush=True)
        return

    existing_manifest_index: Dict[str, Dict[str, str]] = {}
    if args.resume and not metadata_path.is_file():
        raise FileNotFoundError(
            f"--resume requires the existing run configuration: "
            f"{metadata_path}. Refusing to adopt unrecorded output files."
        )
    if metadata_path.exists() and args.resume:
        existing_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing_metadata != metadata:
            raise RuntimeError(
                f"Resume configuration differs from {metadata_path}; "
                "use a new output parent or restore the original arguments"
            )
        existing_manifest_index = read_manifest_index(manifest_path)
    elif metadata_path.exists() and not args.resume:
        raise FileExistsError(
            f"Configuration already exists: {metadata_path}. "
            "Use --resume only if it belongs to this exact run."
        )

    for root in output_roots.values():
        bad_outputs = non_jpg_images(root)
        if bad_outputs:
            raise ValueError(
                f"Output tree must contain lowercase .jpg images only: {root} "
                f"has {len(bad_outputs)} other image file(s), e.g. "
                f"{[str(path.relative_to(root)) for path in bad_outputs[:5]]}"
            )
        if root.exists() and not args.resume and count_images(root) > 0:
            raise FileExistsError(
                f"Output already contains images: {root}. Use --resume only "
                "for the same recorded configuration."
            )
        root.mkdir(parents=True, exist_ok=True)
    write_json_atomic(metadata_path, metadata)

    synthesize = load_synthesizer(args.network, args.stylegan2_root)
    manifest_rows: List[Dict[str, object]] = []

    for index, latent_path in enumerate(latent_paths, start=1):
        relative_stem = normalized_relative_stem(latent_path, args.latents_root)
        source_path, source_relative = source_index[relative_stem.casefold()]
        relative_path_string = PurePosixPath(*source_relative.parts).as_posix()
        output_paths = {
            setting.name: output_roots[setting.name] / source_relative
            for setting in settings
        }

        seed = deterministic_seed(
            relative_stem,
            candidate_index=CANDIDATE_INDEX,
            base_seed=args.base_seed,
        )
        w0 = load_single_w(latent_path)
        proposal = np.random.RandomState(seed).randn(TAIL_DIM).astype(np.float64)
        projected, nullspace_residual = project_and_normalize(
            proposal, protected_basis
        )

        raw_race_score = float(np.dot(race_raw, w0.astype(np.float64)) + args.race_bias)
        race_side = 1.0 if raw_race_score >= 0.0 else -1.0
        score_tie = int(abs(raw_race_score) <= 1e-12)

        missing_settings = [
            setting
            for setting in settings
            if not (
                args.resume
                and resume_file_matches(
                    output_paths[setting.name],
                    existing_manifest_index.get(relative_path_string),
                    f"sha256_{setting.name}",
                )
            )
        ]

        movement_diagnostics: Dict[str, Dict[str, float]] = {}
        ws_by_setting: Dict[str, np.ndarray] = {}
        for setting in settings:
            ws_value, diagnostics = make_edited_ws(
                w0=w0,
                projected_direction=projected,
                race_tail_unit=race_tail,
                race_side=race_side,
                setting=setting,
                steps=args.steps,
            )
            ws_by_setting[setting.name] = ws_value
            movement_diagnostics[setting.name] = diagnostics

        if missing_settings:
            # StyleGAN2-FFHQ at 1024x1024 has a high peak-memory cost in its
            # transposed-convolution blocks.  Synthesize each requested edit
            # separately so the three paper settings do not occupy GPU memory
            # at the same time.  This changes only execution batching; the WS
            # values, fixed-noise synthesis, and saved outputs are unchanged.
            for setting in missing_settings:
                images = synthesize(ws_by_setting[setting.name][None, ...])
                if len(images) != 1:
                    raise RuntimeError(
                        f"GAN returned {len(images)} images for one requested output"
                    )
                save_image(
                    images[0],
                    output_paths[setting.name],
                    jpeg_quality=args.jpeg_quality,
                )

        row: Dict[str, object] = {
            "relative_path": relative_path_string,
            "latent_path": str(latent_path),
            "source_path": str(source_path),
            "candidate": CANDIDATE_LABEL,
            "seed": int(seed),
            "delta28": 28.0,
            "delta32": 32.0,
            "vertical_push_beta": 4.0,
            "raw_race_score": raw_race_score,
            "race_side_sigma": race_side,
            "score_tie": score_tie,
            "nullspace_residual": nullspace_residual,
        }
        for setting in settings:
            row[f"output_{setting.name}"] = str(output_paths[setting.name])
            if not output_paths[setting.name].is_file():
                raise RuntimeError(
                    f"Expected output was not created: {output_paths[setting.name]}"
                )
            row[f"sha256_{setting.name}"] = sha256_file(
                output_paths[setting.name]
            )
            diagnostics = movement_diagnostics.get(setting.name)
            if diagnostics is not None:
                for key, value in diagnostics.items():
                    row[f"{key}_{setting.name}"] = value
        manifest_rows.append(row)

        if index % 10 == 0 or index == len(latent_paths):
            write_csv_atomic(manifest_path, manifest_rows)
            print(
                f"[{index}/{len(latent_paths)}] {source_relative.as_posix()}",
                flush=True,
            )

    write_csv_atomic(manifest_path, manifest_rows)

    for setting in settings:
        bad_outputs = non_jpg_images(output_roots[setting.name])
        if bad_outputs:
            raise RuntimeError(
                f"{setting.name} contains {len(bad_outputs)} non-.jpg image(s)"
            )
        count = count_images(output_roots[setting.name])
        if count != args.expected_images:
            raise RuntimeError(
                f"{setting.name} contains {count} images; "
                f"expected {args.expected_images}"
            )
        print(f"[OK] {setting.name}: {count} images", flush=True)

    print(f"[DONE] Configuration: {metadata_path}", flush=True)
    print(f"[DONE] Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
