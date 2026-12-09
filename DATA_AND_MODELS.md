# Data, models, and access

The repository is the entry point for code, setup, and tests. It is not a
mirror of the datasets or a distribution of the private research archive.
Use the [environment guide](environments/README.md) to select a runtime.

| Resource | Where to obtain it | What the repository provides |
| --- | --- | --- |
| BFW | [BFW authors' repository and data links](https://github.com/visionjo/facerec-bias-bfw#balanced-faces-in-the-wild-bfw-data-code-evaluations) | Curation and evaluation code in `code/curation/` and `code/evaluation/`. The upstream source-code license is not evidence of permission to rehost face images. |
| Subset100 | Obtain RFW through its original provider; see the [RFW authors' paper and project reference](https://openaccess.thecvf.com/content_ICCV_2019/papers/Wang_Racial_Faces_in_the_Wild_Reducing_Racial_Bias_by_Information_ICCV_2019_paper.pdf). Subset100 is an RFW-derived cohort, not a separate upstream download. | Subset preparation and audit code; release exact selection metadata only where the source terms and privacy review permit it. |
| StyleGAN2 implementation | The reference checkout uses the TensorFlow code based on [`generators-with-stylegan2`](https://github.com/a312863063/generators-with-stylegan2). Set `C3_STYLEGAN2_ROOT` to the compatible checkout directory containing `dnnlib/`. | The C3 launcher and model interface; the vendor checkout is separate. |
| StyleGAN2 network | [NVIDIA's pretrained network directory](https://nvlabs-fi-cdn.nvidia.com/stylegan2/networks/), file `stylegan2-ffhq-config-f.pkl` (TensorFlow FFHQ config F). | Generation setup below and in the [environment guide](environments/README.md). Match the original network and generator implementation when reproducing results. |
| ArcFace | [DeepFace pretrained weights](https://github.com/serengil/deepface_models/releases/expanded_assets/v1.0), file `arcface_weights.h5`, not the ONNX or PyTorch asset. | Local cache layout below. |
| FairFace gender | [FairFace authors' model links](https://github.com/joojs/fairface#code--model), file `res34_fair_align_multi_7_20190809.pt`. | Local classifier path below. Do not substitute a newer checkpoint. |
| YOLO race | `yolo11l_rfw_4race2.pt`, the experiment-specific checkpoint in the companion deposit. | Verified SHA-256 in [`DATA_FILES.sha256`](DATA_FILES.sha256). A generic YOLO checkpoint is not a substitute. |

## Full-cohort download and tests

The exact artifact inputs are available in the public
[DemoPreserve Data v1 deposit](https://doi.org/10.5281/zenodo.25021903)
([Zenodo file listing](https://zenodo.org/records/25021903)). No sign-in is
needed to see the file list. The GitHub repository does not host these
files, and the upstream BFW and RFW links above are not substitutes for this deposit.

| Exact filename | Required for |
| --- | --- |
| [`DemoPreserve-cohorts-v1.zip`](https://zenodo.org/records/25021903/files/DemoPreserve-cohorts-v1.zip?download=1) | Inventory checks and scoring. It contains 1,312 BFW and 1,600 Subset100 original images, plus all three matching C3 edit sets. |
| [`DemoPreserve-latents-v1.zip`](https://zenodo.org/records/25021903/files/DemoPreserve-latents-v1.zip?download=1) | Regeneration. It adds 2,912 matching single-W latents to the extracted image tree. It does not replace the image ZIP. |
| [`yolo11l_rfw_4race2.pt`](https://zenodo.org/records/25021903/files/yolo11l_rfw_4race2.pt?download=1) | The race-classifier portion of demographic prediction agreement. |

Zenodo may report that the cohort archive has too many entries to preview.
Use the download link and verify the downloaded ZIP instead.

The verified SHA-256 values for all three files are in
[`DATA_FILES.sha256`](DATA_FILES.sha256). Download the files you need to one
directory outside the repository. In Bash, run the following from the
repository root after replacing `downloads` with that directory. The
pairing-only check needs only the image ZIP.

```bash
downloads=/absolute/path/to/downloaded/files
archive_root="$PWD/../demopreserve-inputs"
repo_root="$PWD"
(cd "$downloads" && sha256sum --check --ignore-missing "$repo_root/DATA_FILES.sha256") &&
python3 -B download_full_data.py \
  --file "$downloads/DemoPreserve-cohorts-v1.zip" \
  --sha256 41c9964bd45310bacd174bd500e28ae376e2a5dd067931404b3d0db254223634 \
  --archive-root "$archive_root" &&
bash run_full_data.sh \
  --archive-root "$archive_root" \
  --run-root ../demopreserve-reports-pairing
```

Stop if a checksum does not match. `--ignore-missing` allows a pairing-only
run with just the image ZIP; it does not allow a mismatched download to pass.
The downloader also checks the original/edited path match before unpacking.
Use a new output directory, with enough free space for both the ZIP and its
extracted contents. Pairing requires Python with NumPy and Bash, but no
checkpoints and no model inference.

### Score the archived edits

Set up the `deepface` and `fairface` Conda environments using the
[environment guide](environments/README.md). The source bundle includes
the environment documentation and export helper, not build-pinned YAMLs.
Download the upstream ArcFace
and FairFace weights listed above and verify their provenance before use.
Place `arcface_weights.h5` in `$DEEPFACE_HOME/.deepface/weights/`, where
`DEEPFACE_HOME` defaults to your home directory. After verifying the YOLO
checkpoint against `DATA_FILES.sha256`, set the classifier paths and run:

```bash
export C3_RACE_MODEL="$downloads/yolo11l_rfw_4race2.pt"
export C3_GENDER_MODEL=/absolute/path/to/res34_fair_align_multi_7_20190809.pt
export C3_ARCFACE_GPU=cpu C3_PRESERVATION_DEVICE=cpu
bash run_full_data.sh --archive-root "$archive_root" \
  --run-root ../demopreserve-reports-scored --evaluate
```

CPU avoids requiring a GPU for scoring; it can be slow on the full cohorts.
This runs local ArcFace and demographic preservation on the three archived C3
settings. It does not rerun commercial verifiers, generate the additional
method baselines, or apply the BFW overlap exclusions for the paper's
631-identity analysis.

### Regenerate the C3 edits from the archived latents

Install the matching `sg2tf1gpu38` environment, StyleGAN2 implementation and
checkpoint, and the two C3 boundary vectors. After the latent ZIP's SHA-256
has passed, unpack it **into the same archive root** as the extracted image
ZIP; `-n` prevents replacing existing files. Set the exact model and code
paths if they are not under the locations in [Local input layout](#local-input-layout).

```bash
(cd "$downloads" && sha256sum --check --ignore-missing "$repo_root/DATA_FILES.sha256") &&
  unzip -n "$downloads/DemoPreserve-latents-v1.zip" -d "$archive_root"

export POPETS166_ARCHIVE_ROOT="$archive_root"
export C3_STYLEGAN2_ROOT=/absolute/path/to/compatible/generators-with-stylegan2
export C3_STYLEGAN2_NETWORK=/absolute/path/to/stylegan2-ffhq-config-f.pkl
export C3_DIRECTIONS_ROOT="$repo_root/assets/boundaries"
conda run -n sg2tf1gpu38 --no-capture-output bash run_c3.sh generate BFW \
  --run-root ../demopreserve-generated --run
conda run -n sg2tf1gpu38 --no-capture-output bash run_c3.sh generate Subset100 \
  --run-root ../demopreserve-generated --run
```

This starts from prepared latents. It does not rerun photo inversion or
manual curation. If the exact boundary files are supplied separately, set
`C3_DIRECTIONS_ROOT` to their directory. Generated files stay in the separate
run directory.

### Preparing the cohort ZIP

On the authorized storage host, from the repository root:

```bash
python3 -B prepare_full_data_zip.py \
  --source-archive /path/to/PoPETs166_private_archive \
  --output /path/to/private/DemoPreserve-cohorts.zip
```

The source is the authors' research storage archive, not a GitHub checkout.
The command stages the two full original and C3 edit cohorts privately and
prints a SHA-256 digest. It does not upload the file. Add `--include-latents`
only if that release should include the exact per-image latents. Host the
resulting ZIP at the designated distribution location, and record its direct
download URL, digest, and version together. Do not include the full research
storage archive as a substitute.

## C3 boundary vectors

C3 expects two author-produced parameters, `gender.npy` and
`race_black_svm.npy`. These are global boundary vectors, not per-image
inversion latents. Their repository location is `assets/boundaries/`; use
the exact experimental files, supplied separately from this source bundle.
They represent normals in the single-W space
of the compatible TensorFlow StyleGAN2 FFHQ generator. The C3 launcher uses
the zero-intercept convention for the race boundary. Redistribution of
these author-produced vectors does not confer rights to any third-party
checkpoint, dataset, or per-image latent. The ignore rules allowlist only
these two boundary filenames, not other NumPy files.

When both boundary files are present in the repository, run from its root:

```sh
export C3_DIRECTIONS_ROOT="$PWD/assets/boundaries"
```

## Local input layout

`POPETS166_ARCHIVE_ROOT` in `run_c3.sh` points to a separately prepared,
authorized input tree. The following are relative to that root:

```text
private/data/
  BFWsubset_balanced_82x2_after_human/
    BFW/                         source images
    BFW_W/                       matching single-W latents
    BFW_C_race_black_svm_c3_delta28/
    BFW_C_race_black_svm_c3_delta32/
    BFW_C_race_black_svm_c3_delta32_vpush4/
  Subset100_data/
    Subset100/                   source images
    Subset100_W/                 matching single-W latents
    Subset100_C_race_black_svm_c3_delta28/
    Subset100_C_race_black_svm_c3_delta32/
    Subset100_C_race_black_svm_c3_delta32_vpush4/
private/models/
  stylegan2/stylegan2-ffhq-config-f.pkl
  stylegan2/latest_latent_directions/   if C3_DIRECTIONS_ROOT is not set
  classifiers/yolo11l_rfw_4race2.pt
  classifiers/FairFace_gender/res34_fair_align_multi_7_20190809.pt
code/vendor/generators-with-stylegan2/
```

The ArcFace checkpoint follows the cache setup in the environment guide.
Within each source and edited image tree, preserve the
`demographic/identity/filename.jpg` structure. The BFW inventory used for
initial pairing contains 656 identities and 1,312 photos; analyses reported
on the overlap-screened BFW cohort use 631 identities. Subset100 contains 800
identities and 1,600 photos. Inventory validation is not a rerun of the
screened paper results.

## Access and verification

- **No-data check:** `python3 -B test_modules.py` runs with synthetic inputs.
- **Authorized data:** use the same source and edit paths to check pairing or
  run local model inference. Keep generated outputs and per-image reports in
  a separate private run directory.
- **Release scope:** the companion deposit is separate from the private
  research archive. It does not include the full archive, embedding caches,
  or raw commercial-service responses. The code license does not establish
  redistribution rights for third-party data or checkpoints.

For a PoPETs artifact, the [venue's artifact instructions](https://petsymposium.org/artifacts.php)
specify a permanent public entry point and do not accept Google Drive or
Dropbox as artifact hosting. If additional redistributable assets are too
large for the repository, use a versioned public deposit (for example, Zenodo)
and link the exact record from the repository. Document any access-restricted
components and the resulting reproduction limits in `ARTIFACT-APPENDIX.md`.
