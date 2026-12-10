# Artifact Appendix

Paper title: **Demographic-Preserving Face Obfuscation via Constrained Latent Editing**

Requested Badge(s):

- [x] **Available**
- [x] **Functional**
- [ ] **Reproduced**

The Available request covers the source code and documentation on GitHub and the prepared C3 cohort inputs on Zenodo. The Functional request covers the synthetic checks, full-cohort pairing validation, and documented local scoring of archived C3 edits. Regenerating edits requires additional inputs and a compatible legacy GPU environment, described below. We do not request the Reproduced badge.

## Description

**Seyyed Mohammad Sadegh Moosavi Khorzooghi and Shirin Nilizadeh**, The University of Texas at Arlington, PoPETs 2027. DemoPreserve implements the paper's constrained latent edit: a candidate identity-changing direction is projected away from selected linear attribute boundaries in StyleGAN2 latent space. The constraint applies to the specified latent scores; preservation of classifier predictions in generated images is evaluated separately. The artifact includes utilities for cohort preparation and inversion, C3 generation, model-based evaluation, subgroup summaries, and the supplementary verification experiments.

### Security/Privacy Issues and Ethical Concerns

The experiments use existing face datasets. The separate Zenodo deposit contains the selected source images, their C3 edits, and matching per-image latents. It does not include the private identity-overlap audit, face embeddings, or raw service responses. Keep per-image reports local and do not submit face data to an external service without authorization. The no-data tests and the C3 launcher do not call Face++ or Amazon Rekognition. The separate service collectors require credentials and may incur charges; no credentials are included. Load model checkpoints only from trusted sources: some historical loaders deserialize Python objects. Reduced linkage or increased verifier rejection does not establish anonymity.

## Basic Requirements

### Hardware Requirements

- The public synthetic checks run on a regular CPU-equipped laptop or workstation. They do not need a GPU or model weights.
- Local ArcFace and demographic-classifier smoke checks ran on CPU. C3 image synthesis uses a compatible Linux/NVIDIA GPU environment with matching CUDA and compiler support for legacy TensorFlow custom operations. The authors' smoke run used a Linux host with NVIDIA RTX A5000 GPUs. This is a tested hardware configuration, not a minimum GPU-memory specification.

### Software Requirements

- Python 3.8 or later for the no-data checks, with optional NumPy for the additional numerical tests. Bash is used for the launcher and its syntax check.
- Separate Conda environments for real-data workflows: `sg2tf1gpu38` for TensorFlow StyleGAN2 generation and output validation, `deepface` for ArcFace with MTCNN, and `fairface` for YOLO and FairFace. The [environment guide](environments/README.md) documents environment exports and host CUDA/compiler requirements. The Linux exports, when provided, record the author's package builds; they are not a portable Windows or macOS installation.
- For image synthesis, use the compatible TensorFlow StyleGAN2 implementation, the exact `stylegan2-ffhq-config-f.pkl` network, and the author-produced C3 boundary files `gender.npy` and `race_black_svm.npy`. For image scoring, use the exact ArcFace, YOLO race, and FairFace gender checkpoints. See [Data, models, and access](DATA_AND_MODELS.md) for expected names and paths.
- The real-data workflows use the prepared cohorts from the public Zenodo deposit and, for generation, the matching single-W latents. The synthetic checks construct input arrays, paired path fixtures, and score records; they exercise selected downstream computations without substituting a different face-recognition model or dataset for the paper's evaluation.

### Estimated Time and Storage Consumption

The public test takes seconds after Python is available. No face data or checkpoints are downloaded and it needs no bulk storage. For the small real-data check, budget a few minutes per stage after the environments, checkpoints, and dataset are in place; first-time compilation of the TensorFlow plugins may take longer. The sample contains 16 original images and produces 48 JPEGs across three C3 settings, plus small reports. Full-cohort execution is substantially larger and depends on the available hardware and prepared inputs; these smoke-test estimates do not cover installation, inversion, or full inference.

## Environment

### Accessibility

The single entry point is [UTA-SPLAB/DemoPreserve on GitHub](https://github.com/UTA-SPLAB/DemoPreserve). It contains the code and this appendix, and the README points to the public [DemoPreserve Data v1 deposit on Zenodo](https://doi.org/10.5281/zenodo.25021903). The deposit contains the original images and three C3 edit sets for both cohorts, matching archived latents, and the experiment-specific YOLO race checkpoint. See the [download and verification instructions](DATA_AND_MODELS.md#full-cohort-download-and-tests) for filenames, SHA-256 checksums, and setup. The synthetic checks, pairing validation, and local scoring workflows do not require commercial API credentials.

The repository's `LICENSE` covers the project code; third-party dependencies, models, and datasets retain their own terms. The [BFW source](https://github.com/visionjo/facerec-bias-bfw) and the [RFW source reference](https://openaccess.thecvf.com/content_ICCV_2019/papers/Wang_Racial_Faces_in_the_Wild_Reducing_Racial_Bias_by_Information_ICCV_2019_paper.pdf) identify the upstream datasets, not downloads of our exact cohorts. Subset100 comprises 800 identities and 1,600 photos. The released balanced BFW cohort comprises 656 identities and 1,312 photos before overlap exclusions; the screened external analysis in the paper retains 631 identities.

### Set Up the Environment

```bash
git clone https://github.com/UTA-SPLAB/DemoPreserve.git
cd DemoPreserve
python3 --version
```

For the standard-library check, no further Python installation is required. To enable the optional NumPy tests, install a NumPy version that supports `numpy.quantile(..., method=...)` in the Python environment used to launch the suite. For real-data use, follow the [environment guide](environments/README.md), download the prepared inputs from Zenodo, and arrange the checkpoints as described in the [input layout](DATA_AND_MODELS.md#local-input-layout). For regeneration only, place the exact boundary files under `assets/boundaries/` or set `C3_DIRECTIONS_ROOT` to their directory. Keep outputs in a separate local directory outside the repository and input archive.

### Testing the Environment

```bash
python3 -B test_modules.py --stdlib-only
# With NumPy installed, also run:
python3 -B test_modules.py
# On a Bash-equipped host, inspect the launcher:
bash run_c3.sh --help
```

Expect the test runner to finish with `OK`, with explicit skips when NumPy or a native Bash is unavailable. The tests check the projection and C3 configuration, cross-photo pairing, score handling and coverage, subgroup metrics, and selected linkability and adaptive-verification calculations. They do not use face data or test GPU synthesis, detector performance, or paid APIs.

## Artifact Evaluation

### Main Results and Claims

| Paper component | Corresponding implementation | Scope of the included checks |
| --- | --- | --- |
| Projected latent edits and C3 settings (Sections 3 and 4.4) | `code/generation/generate_paper_c3_edits.py`, `code/generation/validate_paper_c3_outputs.py` | Projection and movement on synthetic vectors; image synthesis and decoded-image validation with authorized inputs. |
| Cross-dataset verification and demographic prediction agreement (Sections 5.1–5.2, Tables 2–5) | `code/evaluation/calc_c3_arcface_osr_crossphoto.py`, `code/evaluation/calc_c3_demographic_preservation.py` | Compare original/edited pairing, coverage handling, and local model execution with authorized inputs. Paired prediction agreement and source-folder-label agreement are separate outputs. |
| Verifier and subgroup comparisons (Tables 6–7) | `code/evaluation/`, `code/revision/recompute_bfw_631_tables.py` | Check selected scoring and subgroup aggregation logic with synthetic records. Exact comparisons require cleared records or the original data and services. |
| Repeated-release linkability and limited adaptive verification (Sections 5.3–5.4, Table 8, Appendix B.5) | `code/revision/calc_arcface_obfuscated_linkability.py`, `code/revision/calc_limited_adaptive_arcface.py` | Check distance, ranking, and threshold calculations with synthetic scores. The repeated-release experiment pairs different photos of the same identity; it is not a randomized repeat of one photograph. |

### Experiments

#### Experiment 1: Public synthetic functionality check

Run the commands in [Testing the Environment](#testing-the-environment). The suite reports whether the tested numerical operations and data-handling rules behave as expected. No quantitative paper results are inferred from the synthetic checks. Runtime is seconds with dependencies available.

#### Experiment 2: Validate the public BFW and Subset100 cohorts

Follow the [download and verification instructions](DATA_AND_MODELS.md#full-cohort-download-and-tests) for the versioned Zenodo cohort ZIP. `run_full_data.sh` checks both complete cohorts with a single command. Alternatively, set `POPETS166_ARCHIVE_ROOT` to its extracted input root or another prepared archive in the documented layout. Choose a fresh local run directory outside the repository and the archive. The commands below validate file layout and intended pairs without running any verifier:

```bash
export POPETS166_ARCHIVE_ROOT=/path/to/extracted/demopreserve-inputs
run_root=$(mktemp -d)
bash run_c3.sh arcface BFW --run-root "$run_root"
bash run_c3.sh arcface Subset100 --run-root "$run_root"
```

With the original prepared inventory, expect `Validation passed` and one `validation_only.json` report per command. Each of the three C3 settings should show 1,312 BFW or 1,600 Subset100 planned directed comparisons. The BFW inventory check is before the overlap exclusions. Runtime depends mainly on filesystem access.

#### Experiment 3: Score archived C3 edits and optionally regenerate them

To score the archived edits, complete the [scoring setup](DATA_AND_MODELS.md#score-the-archived-edits) and run `run_full_data.sh --evaluate` with the input and output paths specified there. This runs both cohorts without regenerating images, requiring the scoring checkpoints but not the boundary arrays or the legacy StyleGAN2 environment.

Use the same `run_root` and archive settings from Experiment 2. Extract the latent sidecar and configure the exact StyleGAN2 code, weights, boundaries, and verifier caches using the [generation and scoring setup](DATA_AND_MODELS.md#score-the-archived-edits). Stop before generation if the exact boundary arrays or compatible legacy runtime are unavailable. To generate and score all three settings for a prepared BFW cohort, run:

```bash
conda run -n sg2tf1gpu38 --no-capture-output bash run_c3.sh generate BFW --run --run-root "$run_root"
conda run -n deepface --no-capture-output bash run_c3.sh arcface BFW --edits generated --run --run-root "$run_root"
conda run -n fairface --no-capture-output bash run_c3.sh preservation BFW --edits generated --run --run-root "$run_root"
```

Use `Subset100` instead of `BFW` for that cohort. Use a fresh run directory for an independent repeat. Generation writes images and a manifest; the local evaluators write comparison and aggregate reports including detection or prediction failures and coverage. These commands do not apply the final BFW overlap exclusions automatically.

For a smaller test on a reference archive, `python3 -B test_popets166_realdata.py --help` documents the separate 16-photo runner. It expects the authors' historical archive layout (a `Demographic_Preserving/` tree and a `stylegan2-ada-pytorch/` tree under the archive root), not the `run_c3.sh` staging layout. In the authors' BFW smoke run, all 48 generated images decoded and matched their recorded hashes. In separate evaluation runs on archived edits, all 16 demographic-prediction pairs were scored; ArcFace yielded 15 valid directed comparisons out of 16, with one face-detection failure logged and excluded. These are execution checks, not target percentages for a reproduction. Allow a few minutes for a small test after setup; complete cohorts require more time and storage.

## Limitations

- Zenodo provides the prepared C3 cohorts before the BFW overlap exclusions. Recreating the final screened tables additionally requires the overlap-audit records, exact compatible checkpoints, and the applicable verifier and baseline data. The synthetic tests do not validate effect sizes or the full adaptive experiment.
- The code package includes environment instructions and an export helper, not the original pinned environment YAML files or saved C3 boundary arrays. The two exact boundary arrays are needed for edit regeneration, but not for pairing checks or scoring the archived edits. A successful C3 smoke test does not verify fresh installation or every baseline workflow. The demo starts from prepared latents; it is not a rerun of inversion or manual curation.
- Fresh Face++ or Rekognition evaluations require authorized service access and may differ from archived outputs as third-party services change. The public smoke path does not depend on those services.

## Notes on Reusability

The local pairing and metric code can be used with authorized, independently prepared cohorts that follow the documented layout. C3 can protect other linear latent scores by supplying compatible boundary directions and adapting the projection configuration. Validate the resulting image-domain attribute predictions and subgroup coverage separately; the latent constraint does not imply either demographic invariance or anonymity.
