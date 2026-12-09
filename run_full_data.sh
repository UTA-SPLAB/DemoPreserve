#!/usr/bin/env bash
# Validate both prepared cohorts; optionally evaluate their archived C3 edits.
set -euo pipefail
umask 077

usage() {
  cat <<'EOF'
Usage: bash run_full_data.sh --archive-root DIR --run-root DIR [--evaluate]

The archive must use the layout in DATA_AND_MODELS.md, with original and
archived C3 images for all three operating points. The output directory must
be outside the archive and the repository; keep it private. Use a new output
directory for each evaluation to avoid mixing run results.

Default: check layout, original/edit path equality and cross-photo pairing.
Requires Python 3.8+ with NumPy (or set C3_ARCFACE_PYTHON to that Python).

--evaluate: validate first, then run local ArcFace and demographic preservation
on all archived C3 settings for both cohorts. Requires the deepface and
fairface Conda environments and local checkpoints from environments/README.md.
Set C3_ARCFACE_GPU=cpu and C3_PRESERVATION_DEVICE=cpu for CPU inference.

Subset100: 800 identities, 1,600 originals. BFW: 656 identities, 1,312 originals
before the overlap exclusions. The BFW stage does not apply the 631-identity
screening, so it is not the published screened BFW result. This launcher
does not run inversion, generate images, call Face++ or Rekognition, or
reproduce every paper result. ArcFace caches and per-image outputs stay local.
EOF
}

die() { printf 'run_full_data.sh: %s\n' "$*" >&2; exit 2; }

archive_arg=''
run_root=''
evaluate=no
while (( $# > 0 )); do
  case $1 in
    --archive-root)
      (( $# >= 2 )) && [[ -n $2 && $2 != --* ]] || die '--archive-root requires a directory'
      [[ -z $archive_arg ]] || die '--archive-root was specified twice'
      archive_arg=$2
      shift 2
      ;;
    --run-root)
      (( $# >= 2 )) && [[ -n $2 && $2 != --* ]] || die '--run-root requires a directory'
      [[ -z $run_root ]] || die '--run-root was specified twice'
      run_root=$2
      shift 2
      ;;
    --evaluate) evaluate=yes; shift ;;
    --help|-h) usage; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done
[[ -n $archive_arg && -n $run_root ]] || die 'specify both --archive-root and --run-root'

repo=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
launcher="$repo/run_c3.sh"
[[ -f $launcher ]] || die "cannot find $launcher"
archive=$(cd -P -- "$archive_arg" && pwd) || die "cannot open archive: $archive_arg"
[[ $archive != / && -d $archive/private/data ]] || die 'archive must contain private/data/'
export POPETS166_ARCHIVE_ROOT="$archive"
# The explicit archive argument is authoritative for the dataset trees.
export C3_DATA_ROOT="$archive/private/data"

if [[ $evaluate == yes ]]; then
  command -v conda >/dev/null || die '--evaluate requires Conda'
  arcface_weights="${DEEPFACE_HOME:-$HOME}/.deepface/weights/arcface_weights.h5"
  race_weights=${C3_RACE_MODEL:-"$archive/private/models/classifiers/yolo11l_rfw_4race2.pt"}
  gender_weights=${C3_GENDER_MODEL:-"$archive/private/models/classifiers/FairFace_gender/res34_fair_align_multi_7_20190809.pt"}
  for weights in "$arcface_weights" "$race_weights" "$gender_weights"; do
    [[ -f $weights && -s $weights ]] || die "local model checkpoint not found: $weights"
  done
fi

datasets=(BFW Subset100)
for dataset in "${datasets[@]}"; do
  args=("$launcher" arcface "$dataset" --run-root "$run_root")
  if [[ $evaluate == yes ]]; then
    conda run --no-capture-output -n deepface env C3_ARCFACE_PYTHON=python bash "${args[@]}"
  else
    bash "${args[@]}"
  fi
done
printf 'Validated archived C3 pairing for BFW and Subset100 (pre-screen BFW).\n'

if [[ $evaluate == yes ]]; then
  for dataset in "${datasets[@]}"; do
    conda run --no-capture-output -n deepface env C3_ARCFACE_PYTHON=python \
      bash "$launcher" arcface "$dataset" --run-root "$run_root" --edits archived --run
    conda run --no-capture-output -n fairface env C3_PRESERVATION_PYTHON=python \
      bash "$launcher" preservation "$dataset" --run-root "$run_root" --edits archived --run
  done
  printf 'Local C3 evaluation complete. Check the reports for inference failures and coverage.\n'
fi
