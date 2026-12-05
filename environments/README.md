# Environment setup

The CPU smoke test uses only Python 3.8+ and the standard library. It runs without a GPU, NumPy, network access, or an installation manager. The module test runner documents optional dependencies for additional checks. A fresh image-generation environment is separate from the CPU checks.

| Stage | Historical environment | Hardware |
| --- | --- | --- |
| Inversion and TensorFlow StyleGAN2 generation | `sg2tf1gpu38` (plus the documented helper environment if required by the archived drivers) | Linux and a compatible NVIDIA GPU, driver, CUDA, and compiler for the legacy custom operations |
| PyTorch StyleGAN2-ADA preparation | `sg2w` where used | Linux; install the PyTorch/CUDA build for the actual checkpoint and GPU |
| ArcFace verification and local result analysis | `deepface` | GPU recommended for inference; archived-score aggregation and synthetic checks do not require a GPU |
| YOLO/FairFace image inference | `fairface` | GPU recommended; CPU runtime depends on the scripts and package builds |
| DeepPrivacy2 and CIAGAN baselines | `dp2`, `ciagan` | Linux/NVIDIA GPU recommended; keep their dependencies separate from the legacy StyleGAN2 environment |

The separate controlled archive can record the operating system, NVIDIA driver and GPU memory when detectable. It can contain build-pinned, single-platform historical environment YAMLs rather than universal installers. `*.packages.json` records package versions and builds; `inventory/status.json` records unavailable exports and whether nonportable entries were removed. `environments/archived/` can contain compatible-format saved definitions found in the source workspace. Environment exports and checkpoints are not embedded in this repository.

On a compatible Linux host, install Miniforge or Conda and create the required environments separately. The examples apply when the respective export exists:

```sh
archive=/path/to/controlled/artifact
conda env create --name popets166-inversion --file "$archive/environments/sg2tf1gpu38.yml"
conda env create --name popets166-arcface --file "$archive/environments/deepface.yml"
conda env create --name popets166-preservation --file "$archive/environments/fairface.yml"
```

Switch environments between stages, or use the per-stage Python executable variables printed by `bash run_c3.sh --help`. Do not install a native CUDA toolkit merely to run the CPU smoke test. For incompatible GPUs or non-Linux systems, a compatible Linux machine or VM with GPU passthrough is the intended route for the legacy generator; CPU smoke and score analysis can be run separately. A working native Windows or macOS build of the legacy model was not demonstrated.

Locate and verify the checkpoint files using `inventory/checkpoints.sha256` from the controlled archive. For offline ArcFace, use the matching archived checkpoint at the cache location required by the pinned DeepFace release:

```sh
export DEEPFACE_HOME=/path/to/private/experiment-cache
install -D -m 600 "$archive/private/models/classifiers/arcface_weights.h5" \
  "$DEEPFACE_HOME/.deepface/weights/arcface_weights.h5"
```

Check `--help` before running original inversion or baseline scripts. Some historical scripts fetch auxiliary detector or perceptual-loss assets if the corresponding cache is absent; an offline run requires local copies of those assets where the script supports local configuration. Use the exact NN checkpoints and release-specific preprocessing to compare with archived results. If a pinned export cannot be recreated, document the failed build and keep its substitution separate from the historical run.
