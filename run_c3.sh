#!/usr/bin/env bash
# Local matched C3 generation and evaluation, without changing staged inputs.
set -euo pipefail
umask 077

usage() {
  cat <<'EOF'
Usage: bash run_c3.sh COMMAND DATASET --run-root DIR [--run] [OPTIONS]

Commands:
  generate       Validate input images/latents and the protected directions.
                 With --run, generate and verify the three C3 operating points.
  arcface        Validate cross-photo pairs. With --run, score with ArcFace.
  preservation  Validate paired source/edit paths. With --run, score demographic
                 prediction agreement and the separate source-label diagnostic.

DATASET is Subset100 (1,600 images) or BFW (1,312 before overlap exclusions).
Without --run, no images are generated and no verifier or classifier is run.
The run root must be outside the code directory and the staged archive.
Reports, generated edits, and validation scratch space are created there.

Options:
  --run-root DIR              Required; output area separate from the archive.
  --run                       Run synthesis or local model inference.
  --edits archived|generated  Which image trees to evaluate (default: archived).
                              Generated trees come from this same run root.
  --resume                    Continue a recorded generation run with --run.
  --help                      Show this help.

Optional environment settings:
  C3_GENERATION_PYTHON, C3_ARCFACE_PYTHON, C3_PRESERVATION_PYTHON
      Python executables for the three environments (default: python3).
  POPETS166_ARCHIVE_ROOT
      Optional independent, access-controlled staged archive containing
      private/data, private/models, and code/vendor. Defaults to this folder.
  C3_STYLEGAN2_ROOT, C3_STYLEGAN2_NETWORK, C3_DIRECTIONS_ROOT, C3_DATA_ROOT
      Override locations of trusted inputs from the staged archive.
  C3_ARCFACE_GPU, C3_PRESERVATION_DEVICE
      Model devices for local evaluation (default: 0; use cpu for CPU mode).
  DEEPFACE_HOME
      ArcFace requires an existing .deepface/weights/arcface_weights.h5 in
      this directory (default: the home directory); preflight need not load it.
  C3_RACE_MODEL, C3_GENDER_MODEL
      Local YOLO11-L and FairFace checkpoint files for preservation inference.

C3 settings: delta 28, delta 32, and delta 32 with vertical push beta 4.
These evaluators validate the balanced BFW inventory of 82 identities per
group. Published external BFW summaries further apply the overlap exclusions;
the full balanced-cohort reports here are not the published BFW summaries.
No Face++ or Rekognition requests are made by this launcher.
EOF
}

die() { printf 'run_c3.sh: %s\n' "$*" >&2; exit 2; }

if [[ ${1-} == --help || ${1-} == -h ]]; then usage; exit 0; fi
if (( $# < 2 )); then usage >&2; exit 2; fi
command_name=$1
case ${2,,} in
  subset100)
    dataset=Subset100
    cohort_parent=Subset100_data
    identities=100
    images=1600
    metadata=subset100_ours_c3_generation
    ;;
  bfw)
    dataset=BFW
    cohort_parent=BFWsubset_balanced_82x2_after_human
    identities=82
    images=1312
    metadata=bfw_ours_c3_generation
    ;;
  *) die 'dataset must be Subset100 or BFW' ;;
esac
shift 2
case $command_name in generate|arcface|preservation) ;; *) die "unknown command: $command_name" ;; esac

run_root_arg=''
run=no
resume=no
edits=archived
edits_option=no
while (( $# > 0 )); do
  case $1 in
    --run-root)
      (( $# >= 2 )) && [[ -n $2 && $2 != --* ]] || die '--run-root requires a directory'
      [[ -z $run_root_arg ]] || die '--run-root was specified twice'
      run_root_arg=$2
      shift 2
      ;;
    --run) run=yes; shift ;;
    --resume) resume=yes; shift ;;
    --edits)
      (( $# >= 2 )) && [[ $2 == archived || $2 == generated ]] || die '--edits must be archived or generated'
      edits=$2
      edits_option=yes
      shift 2
      ;;
    --help|-h) usage; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done
[[ -n $run_root_arg ]] || die '--run-root is required'
if [[ $resume == yes && ( $command_name != generate || $run != yes ) ]]; then
  die '--resume is valid only for generate --run'
fi
[[ $command_name != generate || $edits_option == no ]] || die '--edits is valid only for evaluation'

artifact_dir=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
archive_dir=$(cd -P -- "${POPETS166_ARCHIVE_ROOT:-$artifact_dir}" && pwd) \
  || die 'POPETS166_ARCHIVE_ROOT does not exist or is not accessible'
[[ $archive_dir != / ]] || die 'the filesystem root is not an artifact archive'
run_root=$(realpath -m -- "$run_root_arg")
[[ $run_root != / && $run_root != "$artifact_dir" && $run_root != "$artifact_dir/"* ]] \
  || die 'choose a run root outside the artifact directory'
[[ $run_root != "$archive_dir" && $run_root != "$archive_dir/"* ]] \
  || die 'choose a run root outside the private archive'

dataset_run="$run_root/$dataset"
generation_root="$dataset_run/generation"
eval_root="$dataset_run/$command_name-$edits"
validation_root="$dataset_run/preflight"

# Paths already below the canonical Run root must not resolve through a symlink.
safe_output() {
  local path=$1
  [[ $(realpath -m -- "$path") == "$path" ]] || die "output path traverses a symlink: $path"
}
safe_output "$dataset_run"

# New evaluations use exclusive directories so evaluators cannot replace
# fixed-name reports or inherit caches from a different experiment.
new_output() {
  local path=$1
  safe_output "$path"
  mkdir -p -- "$dataset_run"
  mkdir -- "$path" || die "cannot create a fresh output directory: $path"
}

data_root=${C3_DATA_ROOT:-"$archive_dir/private/data"}
stylegan_root=${C3_STYLEGAN2_ROOT:-"$archive_dir/code/vendor/generators-with-stylegan2"}
network=${C3_STYLEGAN2_NETWORK:-"$archive_dir/private/models/stylegan2/stylegan2-ffhq-config-f.pkl"}
directions=${C3_DIRECTIONS_ROOT:-"$archive_dir/private/models/stylegan2/latest_latent_directions"}
for input_directory in "$data_root" "$stylegan_root" "$directions"; do
  canonical_input=$(realpath -m -- "$input_directory")
  [[ $dataset_run != "$canonical_input" && $dataset_run != "$canonical_input/"* ]] \
    || die "run output must not be written inside an input directory: $canonical_input"
done
input_parent="$data_root/$cohort_parent"
source_root="$input_parent/$dataset"
latents_root="$input_parent/${dataset}_W"

case $command_name in
  generate) python_command=${C3_GENERATION_PYTHON:-python3} ;;
  arcface) python_command=${C3_ARCFACE_PYTHON:-python3} ;;
  preservation) python_command=${C3_PRESERVATION_PYTHON:-python3} ;;
esac
command -v -- "$python_command" >/dev/null || die "Python executable not found: $python_command"
[[ -d $source_root ]] || die "source image tree not found: $source_root"

if [[ $command_name == generate ]]; then
  generator="$artifact_dir/code/generation/generate_paper_c3_edits.py"
  validator="$artifact_dir/code/generation/validate_paper_c3_outputs.py"
  [[ -f $generator && -f $validator ]] || die 'staged C3-generation code not found'
  [[ -d $latents_root ]] || die "prepared single-W latent tree not found: $latents_root"
  [[ -f $network ]] || die "StyleGAN2-FFHQ network not found: $network"
  [[ -d $stylegan_root/dnnlib ]] || die "StyleGAN2 dnnlib not found under: $stylegan_root"
  [[ -f $directions/gender.npy && -f $directions/race_black_svm.npy ]] \
    || die "gender.npy and race_black_svm.npy are required in: $directions"
  safe_output "$generation_root"
  expected=(--expected-images "$images" --expected-demographics 8
            --expected-identities-per-demographic "$identities" --expected-images-per-identity 2)
  gen_args=(--dataset-prefix "$dataset" --metadata-prefix "$metadata"
            --source-root "$source_root" --latents-root "$latents_root"
            --output-parent "$generation_root" --directions-root "$directions"
            --network "$network" --stylegan2-root "$stylegan_root"
            --race-bias 0 --steps 64 --base-seed 0 --jpeg-quality 95 "${expected[@]}")
  if [[ $run == no ]]; then
    exec "$python_command" -u "$generator" "${gen_args[@]}" --validate-only
  elif [[ $resume == yes ]]; then
    [[ -f $generation_root/${metadata}_config.json ]] || die 'no recorded generation run to resume'
    if [[ -n $(find -P "$generation_root" -type l -print -quit) ]]; then
      die "refusing to write through a symlink in: $generation_root"
    fi
    gen_args+=(--resume)
  else
    new_output "$generation_root"
  fi
  "$python_command" -u "$generator" "${gen_args[@]}"
  exec "$python_command" -u "$validator" --root "$generation_root" --dataset-prefix "$dataset" \
    --source-root "$source_root" --metadata-prefix "$metadata" "${expected[@]}"
fi

if [[ $edits == generated ]]; then
  safe_output "$generation_root"
  edit_parent=$generation_root
else
  edit_parent=$input_parent
fi
edit_prefix="$edit_parent/${dataset}_C_race_black_svm_c3"
edit28="${edit_prefix}_delta28"
edit32="${edit_prefix}_delta32"
edit32push="${edit_prefix}_delta32_vpush4"
for input in "$edit28" "$edit32" "$edit32push"; do
  [[ -d $input ]] || die "edited image tree not found: $input"
done
eval_args=(--dataset-prefix "$dataset" --expected-identities-per-demographic "$identities"
           --original-root "$source_root" --delta28-root "$edit28" --delta32-root "$edit32"
           --delta32-vpush4-root "$edit32push")

if [[ $command_name == arcface || $run == no ]]; then
  # The common archive inventory check has no classifier imports; preservation
  # preflight uses it so Ultralytics initialization cannot contact a service.
  evaluator="$artifact_dir/code/evaluation/calc_c3_arcface_osr_crossphoto.py"
  [[ -f $evaluator ]] || die 'staged C3 ArcFace evaluator and inventory checker not found'
  eval_args+=(--threshold 0.69 --detector-backend mtcnn --normalization base
              --gpu "${C3_ARCFACE_GPU:-0}" --seed 12345)
  if [[ $run == yes ]]; then
    arcface_weights="${DEEPFACE_HOME:-$HOME}/.deepface/weights/arcface_weights.h5"
    [[ -s $arcface_weights ]] || die "local ArcFace weights required before inference: $arcface_weights"
  fi
else
  evaluator="$artifact_dir/code/evaluation/calc_c3_demographic_preservation.py"
  [[ -f $evaluator ]] || die 'staged C3 demographic-preservation evaluator not found'
  race_model=${C3_RACE_MODEL:-"$archive_dir/private/models/classifiers/yolo11l_rfw_4race2.pt"}
  gender_model=${C3_GENDER_MODEL:-"$archive_dir/private/models/classifiers/FairFace_gender/res34_fair_align_multi_7_20190809.pt"}
  eval_args+=(--race-model "$race_model" --gender-model "$gender_model"
              --device "${C3_PRESERVATION_DEVICE:-0}" --batch 32 --race-imgsz 224)
  if [[ $run == yes ]]; then
    [[ -s $race_model ]] || die "set C3_RACE_MODEL to the local YOLO checkpoint: $race_model"
    [[ -s $gender_model ]] || die "set C3_GENDER_MODEL to the local FairFace checkpoint: $gender_model"
  fi
fi

if [[ $run == no ]]; then
  # ArcFace writes its validation JSON; keep it separate from scored reports.
  safe_output "$validation_root"
  mkdir -p -- "$validation_root"
  eval_root=$(mktemp -d -- "$validation_root/$command_name-$edits.XXXXXXXX")
  eval_args+=(--validate-only)
else
  new_output "$eval_root"
fi

if [[ $command_name == preservation && $run == yes ]]; then
  # Keep Ultralytics settings out of the staged archive and avoid auto-installs.
  export YOLO_CONFIG_DIR="$eval_root/ultralytics" YOLO_AUTOINSTALL=false
fi
exec "$python_command" -u "$evaluator" "${eval_args[@]}" --output-dir "$eval_root"
