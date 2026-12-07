# Data, models, and access

The repository is the entry point for code, setup, and tests. It is not a
mirror of the datasets or a distribution of the private research archive.
Use the [environment guide](environments/README.md) to select a runtime.

| Resource | Where to obtain it | What the repository provides |
| --- | --- | --- |
| BFW | [BFW authors' repository and data links](https://github.com/visionjo/facerec-bias-bfw#balanced-faces-in-the-wild-bfw-data-code-evaluations) | Curation and evaluation code in `code/curation/` and `code/evaluation/`. The upstream source-code license is not evidence of permission to rehost face images. |
| Subset100 | Obtain RFW through its original provider; see the [RFW authors' paper and project reference](https://openaccess.thecvf.com/content_ICCV_2019/papers/Wang_Racial_Faces_in_the_Wild_Reducing_Racial_Bias_by_Information_ICCV_2019_paper.pdf). Subset100 is an RFW-derived cohort, not a separate upstream download. | Subset preparation and audit code; release exact selection metadata only where the source terms and privacy review permit it. |
| StyleGAN2 network | [Upstream TensorFlow StyleGAN2](https://github.com/NVlabs/stylegan2), network `stylegan2-ffhq-config-f.pkl`. | Setup instructions. Verify that the downloaded network and generator implementation match the experiment, using recorded digests and revisions when available. |
| ArcFace, YOLO, and FairFace checkpoints | Obtain the exact versions from the upstream providers or an authorized resource. In-house weights require a separate redistribution check. | Expected filenames and cache layout below and in the environment guide. Do not substitute checkpoints when claiming reproduction. |

## C3 boundary vectors

C3 expects two author-produced parameters, `gender.npy` and
`race_black_svm.npy`. These are global boundary vectors, not per-image
inversion latents. Their repository location is `assets/boundaries/`; use
the exact experimental files. They represent normals in the single-W space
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
- **Release material:** release reviewed aggregate tables and attrition counts,
  and only reconstruction metadata permitted by the relevant terms. Do not
  publish face images, per-person latents, embedding caches, identity mappings,
  or unreviewed service responses. Private sharing is also subject to the
  source terms and any applicable institutional requirements.

For a PoPETs artifact, the [venue's artifact instructions](https://petsymposium.org/artifacts.php)
specify a permanent public entry point and do not accept Google Drive or
Dropbox as artifact hosting. If additional redistributable assets are too
large for the repository, use a versioned public deposit (for example, Zenodo)
and link the exact record from the repository. Document any access-restricted
components and the resulting reproduction limits in `ARTIFACT-APPENDIX.md`.
