# Demographic-Preserving Face Obfuscation via Constrained Latent Editing

[Paper (arXiv)](https://arxiv.org/abs/YOUR_ARXIV_ID) |
[Dataset (Zenodo)](https://doi.org/10.5281/zenodo.25021903)

Code and tests for PoPETs paper 166. The method edits StyleGAN2 latents
while constraining selected linear attribute scores. The experiments
evaluate demographic prediction agreement, verifier rejection and subgroup
disparities, and residual cross-photo linkability.

Start with [Data, models, and access](DATA_AND_MODELS.md) for upstream
dataset links, checkpoint provenance, and the expected input layout.
The [artifact appendix](ARTIFACT-APPENDIX.md) describes the tests,
evaluation workflows, and limitations for the PoPETs artifact.

To test on the complete curated BFW and Subset100 cohorts rather than the
synthetic fixtures, download [DemoPreserve Data v1 from Zenodo](https://doi.org/10.5281/zenodo.25021903)
and follow the [full-cohort setup and test instructions](DATA_AND_MODELS.md#full-cohort-download-and-tests).
The deposit provides the original and C3-edited images, matching latents,
and the custom race checkpoint. The repository holds the software and a
[checksum manifest](DATA_FILES.sha256), not the large downloads.

## Offline checks

```sh
python3 -B test_modules.py
```

The tests require Python 3.8 or later and use synthetic inputs. They check
Python syntax, projection, cross-photo pairing, and selected metric logic;
they do not run model inference or reproduce paper results. NumPy enables
the additional numerical checks. Use `--stdlib-only` to deliberately skip
those checks. Bash syntax is also checked when Bash is available on a
Unix-like host. No credentials, face images, weights, or GPU are needed.

## Code

| Path | Purpose |
| --- | --- |
| `code/curation/`, `code/inversion/` | Subset preparation, inventory checks, and StyleGAN2 inversion |
| `code/modeling/`, `code/generation/` | Constrained latent edits, C3 operating points, and generative baselines |
| `code/evaluation/` | Demographic agreement, ArcFace comparisons, and explicit commercial verifier workflows |
| `code/revision/` | Identity-overlap screening, repeated-release linkability, limited adaptive verification, and the screened BFW summaries |
| `environments/` | Historical environment roles, runtime requirements, and installation notes |

## Reproduction inputs

The archive layout expected by the C3 launcher is separate from this repository:
`private/data` holds prepared cohorts, latents, and edited variants;
`private/models` holds trusted historical checkpoints and learned boundaries;
`code/vendor` holds compatible upstream implementations. See
[Environment setup](environments/README.md) for runtime and checkpoint details.
Private records and score caches are not part of this repository.

With appropriate access to a separately prepared archive, a read-only image
and pair inventory check can be run as follows. Validation reports are written
to the run root; model inference requires the explicit `--run` flag.

```sh
export POPETS166_ARCHIVE_ROOT=/path/to/controlled/artifact
bash run_c3.sh arcface BFW --run-root /path/to/private/runs
bash run_c3.sh --help
```

Use the exact archived inputs to compare with the paper. Subset100 has
1,600 photos. The balanced BFW input has 1,312 photos; the final
overlap-screened BFW results use 631 identities after exclusion. The input
inventory check is not a computation of those screened results. Some
historical scripts use layout-specific defaults; supply explicit local
paths and the compatible environment for each stage. External API calls
are not part of the default tests or the C3 launcher.

The Zenodo release contains curated reproduction inputs, not the full
research archive. Identity-linked audit records, embedding caches,
raw service responses, and credentials are not shipped with the code.
