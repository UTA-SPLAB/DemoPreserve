# Environment setup

The offline smoke tests use Python 3.8+ and do not activate Conda. NumPy
enables the additional numerical checks in `test_modules.py`; use
`--stdlib-only` to run without it. No GPU, data, or model weights are needed
for the offline tests.

| Stage | Historical environment | Hardware |
| --- | --- | --- |
| TensorFlow StyleGAN2 C3 generation and output validation | `sg2tf1gpu38` | Linux and a compatible NVIDIA GPU, driver, CUDA toolkit, and compiler for the legacy custom operations |
| PyTorch StyleGAN2-ADA preparation | `sg2w` where used | Linux; install the PyTorch/CUDA build for the actual checkpoint and GPU |
| ArcFace verification and local result analysis | `deepface` | GPU recommended for inference; archived-score aggregation and synthetic checks do not require a GPU |
| YOLO/FairFace image inference | `fairface` | GPU recommended; CPU runtime depends on the scripts and package builds |
| DeepPrivacy2 and CIAGAN baselines | `dp2`, `ciagan` | Linux/NVIDIA GPU recommended; keep their dependencies separate from the legacy StyleGAN2 environment |

The real-data smoke test uses `conda run -n <environment>` for each stage:
`sg2tf1gpu38` to generate from archived latents and validate the generated
files, `deepface` to score ArcFace pairs, and `fairface` to score demographic
prediction agreement. The launching shell can stay in `base`. The test does
not run inversion or the baseline generators; their setup is separate.

### Recreate an environment

The `linux-64/` YAMLs, when present, are reviewed exports from a Linux x86-64
host. They record package versions, build variants, channels, and pip entries
reported by Conda. They are not cross-platform installers or guarantees that
old package builds remain available. On a compatible Linux host, from the
repository root:

```sh
conda env create --file environments/linux-64/sg2tf1gpu38.yml
conda env create --file environments/linux-64/deepface.yml
conda env create --file environments/linux-64/fairface.yml
```

Install only the stages being run. Keep the names defined in those YAMLs so
the real-data test can find them. When using `run_c3.sh` directly, activate
the matching environment first or set the per-stage Python executable
variables listed by `bash run_c3.sh --help`; the launcher otherwise uses
`python3` from the current shell. `tf1libs` is not selected by the smoke test.
If a historical inversion driver uses it, document that separately.

Conda YAML does not capture the host's NVIDIA driver, system CUDA toolkit,
or compiler. Record the versions and any required non-secret CUDA/compiler
settings for a working StyleGAN2 build. For incompatible GPUs or non-Linux
systems, use a compatible Linux machine for legacy generation. No native
Windows or macOS build of the legacy model is established here.

### Export and review package snapshots

Run `python3 -B environments/export_envs.py` from the project root on the
reference host. The helper exports the three core environments to a new
private directory outside the repository. It removes the local prefix and
omits environment variables. Before committing any YAML under
`environments/linux-64/`, review every channel and pip entry for credentials,
private indexes, local paths, and editable installs. Replace nonportable
dependencies with documented public equivalents only when verified; otherwise
document the blocker. Required non-secret environment variables should be
documented separately. A `--from-history` recipe can be useful for porting,
but is not a substitute for the build-pinned reference environment.

### Checkpoints

Locate and verify the checkpoint files using `inventory/checkpoints.sha256` from the controlled archive. For offline ArcFace, use the matching archived checkpoint at the cache location required by the pinned DeepFace release:

```sh
archive=/path/to/controlled/artifact
export DEEPFACE_HOME=/path/to/private/experiment-cache
install -D -m 600 "$archive/private/models/classifiers/arcface_weights.h5" \
  "$DEEPFACE_HOME/.deepface/weights/arcface_weights.h5"
```

Check `--help` before running original inversion or baseline scripts. Some historical scripts fetch auxiliary detector or perceptual-loss assets if the corresponding cache is absent; an offline run requires local copies of those assets where the script supports local configuration. Use the exact NN checkpoints and release-specific preprocessing to compare with archived results. If a pinned export cannot be recreated, document the failed build and keep its substitution separate from the historical run.
