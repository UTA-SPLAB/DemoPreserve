#!/usr/bin/env python3
import os
import re
import csv
import json
import argparse
import statistics
from collections import Counter
from pathlib import Path


THRESHOLD_DEFAULT = 0.69
METHOD = "CIAGAN"
SCENARIO = "S2_cross_photo"

DEMOGRAPHICS = {
    "asianfemales": ("AF", "Asian Females"),
    "asianmales": ("AM", "Asian Males"),
    "blackfemales": ("BF", "Black Females"),
    "blackmales": ("BM", "Black Males"),
    "indianfemales": ("IF", "Indian Females"),
    "indianmales": ("IM", "Indian Males"),
    "whitefemales": ("WF", "White Females"),
    "whitemales": ("WM", "White Males"),
}

DEMO_ORDER = ["AF", "AM", "BF", "BM", "IF", "IM", "WF", "WM"]


def normalize_demo(name):
    return re.sub(r"[^a-z]", "", name.lower())


def jpg_files(root):
    return sorted(
        (
            p for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() == ".jpg"
        ),
        key=lambda p: p.as_posix(),
    )


def atomic_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def find_demographics(root):
    found = {}
    unknown = []

    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        key = normalize_demo(directory.name)
        if key not in DEMOGRAPHICS:
            unknown.append(directory.name)
            continue

        code, name = DEMOGRAPHICS[key]
        if code in found:
            raise RuntimeError(
                f"Duplicate demographic {code} under {root}"
            )
        found[code] = (name, directory)

    missing = sorted(set(DEMO_ORDER) - set(found))
    if missing or unknown:
        raise RuntimeError(
            f"Invalid demographic folders under {root}; "
            f"missing={missing}, unknown={unknown}"
        )

    return found


def construct_pairs(spec):
    original_root = spec["original_root"]
    ciagan_root = spec["ciagan_root"]

    if not original_root.is_dir():
        raise FileNotFoundError(f"Original root missing: {original_root}")
    if not ciagan_root.is_dir():
        raise FileNotFoundError(f"CIAGAN root missing: {ciagan_root}")

    pairs = []
    demo_validation = {}
    demographics = find_demographics(original_root)
    original_relative_paths = set()

    for demo_code in DEMO_ORDER:
        demo_name, demo_directory = demographics[demo_code]
        identities = sorted(p for p in demo_directory.iterdir() if p.is_dir())

        if len(identities) != spec["expected_per_demo"]:
            raise RuntimeError(
                f"{spec['name']} {demo_name}: expected "
                f"{spec['expected_per_demo']} identities, found "
                f"{len(identities)}"
            )

        demo_image_count = 0

        for identity_directory in identities:
            images = jpg_files(identity_directory)

            if len(images) != 2:
                raise RuntimeError(
                    f"{identity_directory}: expected exactly 2 JPGs, "
                    f"found {len(images)}"
                )

            relative_a = images[0].relative_to(original_root)
            relative_b = images[1].relative_to(original_root)
            original_relative_paths.update(
                [relative_a.as_posix(), relative_b.as_posix()]
            )
            demo_image_count += 2

            directions = [
                (relative_a, relative_b, "A_to_B"),
                (relative_b, relative_a, "B_to_A"),
            ]

            for ciagan_relative, reference_relative, direction in directions:
                pairs.append({
                    "dataset": spec["name"],
                    "method": METHOD,
                    "scenario": SCENARIO,
                    "demographic_code": demo_code,
                    "demographic": demo_name,
                    "identity": identity_directory.name,
                    "direction": direction,
                    "ciagan_relative_path": ciagan_relative.as_posix(),
                    "original_reference_relative_path":
                        reference_relative.as_posix(),
                    "ciagan_path": str(ciagan_root / ciagan_relative),
                    "original_reference_path":
                        str(original_root / reference_relative),
                })

        demo_validation[demo_code] = {
            "demographic": demo_name,
            "identities": len(identities),
            "original_images": demo_image_count,
            "intended_pairs": demo_image_count,
        }

    ciagan_relative_paths = {
        p.relative_to(ciagan_root).as_posix()
        for p in jpg_files(ciagan_root)
    }

    missing_ciagan = sorted(
        original_relative_paths - ciagan_relative_paths
    )
    unexpected_ciagan = sorted(
        ciagan_relative_paths - original_relative_paths
    )

    validation = {
        "dataset": spec["name"],
        "original_root": str(original_root),
        "ciagan_root": str(ciagan_root),
        "expected_identities_per_demographic":
            spec["expected_per_demo"],
        "original_images": len(original_relative_paths),
        "ciagan_images": len(ciagan_relative_paths),
        "intended_pairs": len(pairs),
        "missing_ciagan_count": len(missing_ciagan),
        "unexpected_ciagan_count": len(unexpected_ciagan),
        "missing_ciagan_paths": missing_ciagan,
        "unexpected_ciagan_paths": unexpected_ciagan,
        "per_demographic": demo_validation,
    }

    return pairs, validation


def safe_number(value, digits=6):
    if value == "":
        return ""
    return round(float(value), digits)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float,
                        default=THRESHOLD_DEFAULT)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--strict-parity", action="store_true")
    parser.add_argument("--strict-single-face", action="store_true")
    parser.add_argument("--fail-on-embedding-error", action="store_true")

    parser.add_argument(
        "--bfw-original",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFWsubset_balanced_82x2_after_human/BFW"
        ),
    )
    parser.add_argument(
        "--bfw-ciagan",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "BFWsubset_balanced_82x2_after_human/BFW_CIAGAN"
        ),
    )
    parser.add_argument(
        "--subset100-original",
        type=Path,
        default=Path(
            "/home/sadegh/stylegan2-ada-pytorch/"
            "Subset100_data/Subset100"
        ),
    )
    parser.add_argument(
        "--subset100-ciagan",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/Subset100_CIAGAN"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/home/sadegh/Demographic_Preserving/"
            "results_arcface_ciagan_crossphoto"
        ),
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    datasets = [
        {
            "name": "BFW_CIAGAN",
            "original_root": args.bfw_original.resolve(),
            "ciagan_root": args.bfw_ciagan.resolve(),
            "expected_per_demo": 82,
        },
        {
            "name": "Subset100_CIAGAN",
            "original_root": args.subset100_original.resolve(),
            "ciagan_root": args.subset100_ciagan.resolve(),
            "expected_per_demo": 100,
        },
    ]

    all_pairs = []
    validations = []

    for spec in datasets:
        pairs, validation = construct_pairs(spec)
        all_pairs.extend(pairs)
        validations.append(validation)

        print(
            f"[VALIDATION] {spec['name']}: "
            f"original={validation['original_images']}, "
            f"CIAGAN={validation['ciagan_images']}, "
            f"intended={validation['intended_pairs']}, "
            f"missing={validation['missing_ciagan_count']}, "
            f"unexpected={validation['unexpected_ciagan_count']}",
            flush=True,
        )

        if args.strict_parity and (
            validation["missing_ciagan_count"] > 0
            or validation["unexpected_ciagan_count"] > 0
        ):
            raise RuntimeError(
                f"{spec['name']} does not have exact original/CIAGAN "
                "relative-path parity"
            )

    validation_path = (
        args.output_dir / "arcface_crossphoto_validation.json"
    )
    atomic_text(
        validation_path,
        json.dumps(validations, indent=2) + "\n",
    )

    if args.validate_only:
        print(f"[DONE] Validation: {validation_path}")
        return

    # These must be set before importing TensorFlow/DeepFace.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import numpy as np
    from deepface import DeepFace

    print("[INFO] Loading ArcFace once...", flush=True)
    DeepFace.build_model("ArcFace")

    embedding_cache = {}
    embedding_failures = []

    def extract_embedding(dataset, role, relative_path, absolute_path):
        cache_key = str(absolute_path)

        if cache_key in embedding_cache:
            return embedding_cache[cache_key]

        path = Path(absolute_path)
        result = {
            "ok": False,
            "embedding": None,
            "face_count": 0,
            "confidence": "",
            "error": "",
        }

        if not path.is_file():
            result["error"] = "missing_file"
            embedding_cache[cache_key] = result
            embedding_failures.append({
                "dataset": dataset,
                "role": role,
                "relative_path": relative_path,
                "absolute_path": str(path),
                "error": result["error"],
            })
            return result

        try:
            representations = DeepFace.represent(
                img_path=str(path),
                model_name="ArcFace",
                detector_backend="mtcnn",
                enforce_detection=True,
                align=True,
                normalization="base",
            )

            if isinstance(representations, dict):
                representations = [representations]

            result["face_count"] = len(representations)

            if not representations:
                raise RuntimeError("no_embedding_returned")

            if args.strict_single_face and len(representations) != 1:
                raise RuntimeError(
                    f"expected_one_face_found_{len(representations)}"
                )

            selected = representations[0]
            vector = np.asarray(
                selected["embedding"], dtype=np.float32
            )

            if vector.ndim != 1 or vector.size == 0:
                raise RuntimeError("invalid_embedding_shape")
            if not np.all(np.isfinite(vector)):
                raise RuntimeError("nonfinite_embedding")

            norm = float(np.linalg.norm(vector))
            if not np.isfinite(norm) or norm <= 0:
                raise RuntimeError("zero_or_invalid_embedding_norm")

            vector = (
                vector / np.float32(norm)
            ).astype(np.float32, copy=False)

            result.update({
                "ok": True,
                "embedding": vector,
                "confidence": selected.get(
                    "face_confidence",
                    selected.get("confidence", ""),
                ),
            })

        except Exception as error:
            result["error"] = (
                f"{type(error).__name__}: {str(error)}"
            )
            embedding_failures.append({
                "dataset": dataset,
                "role": role,
                "relative_path": relative_path,
                "absolute_path": str(path),
                "error": result["error"],
            })

        embedding_cache[cache_key] = result
        return result

    evaluated_pairs = []
    total_pairs = len(all_pairs)

    for index, pair in enumerate(all_pairs, start=1):
        source = extract_embedding(
            pair["dataset"],
            "ciagan",
            pair["ciagan_relative_path"],
            pair["ciagan_path"],
        )
        reference = extract_embedding(
            pair["dataset"],
            "original_reference",
            pair["original_reference_relative_path"],
            pair["original_reference_path"],
        )

        row = dict(pair)
        row.update({
            "status": "",
            "error": "",
            "ciagan_face_count": source["face_count"],
            "ciagan_face_confidence": source["confidence"],
            "reference_face_count": reference["face_count"],
            "reference_face_confidence": reference["confidence"],
            "cosine_distance": "",
            "threshold": args.threshold,
            "arcface_match": "",
            "obfuscation_success": "",
        })

        errors = []
        if not source["ok"]:
            errors.append("ciagan=" + source["error"])
        if not reference["ok"]:
            errors.append("reference=" + reference["error"])

        if errors:
            row["status"] = "embedding_failure"
            row["error"] = " | ".join(errors)
        else:
            distance = 1.0 - float(np.dot(
                source["embedding"],
                reference["embedding"],
            ))

            arcface_match = distance <= args.threshold
            obfuscation_success = distance > args.threshold

            row.update({
                "status": "ok",
                "cosine_distance": distance,
                "arcface_match": int(arcface_match),
                "obfuscation_success": int(obfuscation_success),
            })

        evaluated_pairs.append(row)

        if index % 25 == 0 or index == total_pairs:
            valid_so_far = sum(
                r["status"] == "ok" for r in evaluated_pairs
            )
            print(
                f"[PROGRESS] {index}/{total_pairs}; "
                f"valid={valid_so_far}; "
                f"failed={index-valid_so_far}",
                flush=True,
            )

    pair_fields = [
        "dataset", "method", "scenario",
        "demographic_code", "demographic", "identity",
        "direction",
        "ciagan_relative_path",
        "original_reference_relative_path",
        "ciagan_path", "original_reference_path",
        "status", "error",
        "ciagan_face_count", "ciagan_face_confidence",
        "reference_face_count", "reference_face_confidence",
        "cosine_distance", "threshold",
        "arcface_match", "obfuscation_success",
    ]

    failure_pairs = [
        row for row in evaluated_pairs if row["status"] != "ok"
    ]

    demographic_rows = []
    dataset_rows = []
    paper_rows = []

    for spec in datasets:
        dataset_pairs = [
            row for row in evaluated_pairs
            if row["dataset"] == spec["name"]
        ]
        demo_osrs = {}
        demo_rows_for_dataset = []

        for demo_code in DEMO_ORDER:
            rows = [
                row for row in dataset_pairs
                if row["demographic_code"] == demo_code
            ]
            valid = [row for row in rows if row["status"] == "ok"]
            distances = [
                float(row["cosine_distance"]) for row in valid
            ]

            identity_names = sorted({row["identity"] for row in rows})
            valid_counts = Counter(
                row["identity"] for row in valid
            )

            identities_with_0 = sum(
                valid_counts[name] == 0 for name in identity_names
            )
            identities_with_1 = sum(
                valid_counts[name] == 1 for name in identity_names
            )
            identities_with_2 = sum(
                valid_counts[name] == 2 for name in identity_names
            )

            successes = sum(
                int(row["obfuscation_success"]) for row in valid
            )
            matches = sum(
                int(row["arcface_match"]) for row in valid
            )

            intended = len(rows)
            valid_count = len(valid)
            failed = intended - valid_count
            coverage = (
                100.0 * valid_count / intended if intended else 0.0
            )
            osr = (
                100.0 * successes / valid_count
                if valid_count else ""
            )
            verification_rate = (
                100.0 * matches / valid_count
                if valid_count else ""
            )

            demo_name = (
                rows[0]["demographic"]
                if rows
                else DEMOGRAPHICS[
                    next(
                        key for key, value in DEMOGRAPHICS.items()
                        if value[0] == demo_code
                    )
                ][1]
            )

            summary = {
                "dataset": spec["name"],
                "method": METHOD,
                "scenario": SCENARIO,
                "demographic_code": demo_code,
                "demographic": demo_name,
                "identities_selected": len(identity_names),
                "identities_with_0_valid_trials": identities_with_0,
                "identities_with_1_valid_trial": identities_with_1,
                "identities_with_2_valid_trials": identities_with_2,
                "intended_pairs": intended,
                "valid_pairs": valid_count,
                "failed_pairs": failed,
                "coverage_percent": safe_number(coverage, 4),
                "obfuscation_successes": successes,
                "arcface_matches": matches,
                "osr_percent": safe_number(osr, 4),
                "attack_verification_rate_percent":
                    safe_number(verification_rate, 4),
                "mean_distance": safe_number(
                    statistics.mean(distances)
                    if distances else ""
                ),
                "median_distance": safe_number(
                    statistics.median(distances)
                    if distances else ""
                ),
                "std_distance": safe_number(
                    statistics.pstdev(distances)
                    if len(distances) > 1
                    else (0.0 if distances else "")
                ),
                "threshold": args.threshold,
            }

            demographic_rows.append(summary)
            demo_rows_for_dataset.append(summary)
            demo_osrs[demo_code] = osr

        valid_dataset = [
            row for row in dataset_pairs if row["status"] == "ok"
        ]
        intended_dataset = len(dataset_pairs)
        valid_count = len(valid_dataset)
        failed_count = intended_dataset - valid_count
        successes = sum(
            int(row["obfuscation_success"])
            for row in valid_dataset
        )
        matches = sum(
            int(row["arcface_match"]) for row in valid_dataset
        )

        osr_values = [
            float(demo_osrs[code])
            for code in DEMO_ORDER
            if demo_osrs[code] != ""
        ]

        macro_osr = (
            sum(osr_values) / len(osr_values)
            if osr_values else ""
        )
        micro_osr = (
            100.0 * successes / valid_count
            if valid_count else ""
        )
        coverage = (
            100.0 * valid_count / intended_dataset
            if intended_dataset else 0.0
        )

        dataset_summary = {
            "dataset": spec["name"],
            "method": METHOD,
            "scenario": SCENARIO,
            "demographic_groups": 8,
            "identities": sum(
                row["identities_selected"]
                for row in demo_rows_for_dataset
            ),
            "intended_pairs": intended_dataset,
            "valid_pairs": valid_count,
            "failed_pairs": failed_count,
            "coverage_percent": safe_number(coverage, 4),
            "obfuscation_successes": successes,
            "arcface_matches": matches,
            "paper_overall_macro_osr_percent":
                safe_number(macro_osr, 4),
            "diagnostic_micro_osr_percent":
                safe_number(micro_osr, 4),
            "attack_verification_rate_percent":
                safe_number(
                    100.0 * matches / valid_count
                    if valid_count else "",
                    4,
                ),
            "threshold": args.threshold,
        }
        dataset_rows.append(dataset_summary)

        paper_row = {
            "dataset": spec["name"],
            "method": METHOD,
            "scenario": SCENARIO,
        }
        for code in DEMO_ORDER:
            paper_row[code] = safe_number(demo_osrs[code], 4)

        paper_row.update({
            "Overall": safe_number(macro_osr, 4),
            "Micro_overall": safe_number(micro_osr, 4),
            "Coverage_percent": safe_number(coverage, 4),
        })
        paper_rows.append(paper_row)

    demographic_fields = [
        "dataset", "method", "scenario",
        "demographic_code", "demographic",
        "identities_selected",
        "identities_with_0_valid_trials",
        "identities_with_1_valid_trial",
        "identities_with_2_valid_trials",
        "intended_pairs", "valid_pairs", "failed_pairs",
        "coverage_percent",
        "obfuscation_successes", "arcface_matches",
        "osr_percent", "attack_verification_rate_percent",
        "mean_distance", "median_distance", "std_distance",
        "threshold",
    ]

    dataset_fields = [
        "dataset", "method", "scenario",
        "demographic_groups", "identities",
        "intended_pairs", "valid_pairs", "failed_pairs",
        "coverage_percent",
        "obfuscation_successes", "arcface_matches",
        "paper_overall_macro_osr_percent",
        "diagnostic_micro_osr_percent",
        "attack_verification_rate_percent",
        "threshold",
    ]

    failure_fields = [
        "dataset", "role", "relative_path",
        "absolute_path", "error",
    ]

    paper_fields = [
        "dataset", "method", "scenario",
        "AF", "AM", "BF", "BM",
        "IF", "IM", "WF", "WM",
        "Overall", "Micro_overall", "Coverage_percent",
    ]

    output = args.output_dir

    atomic_csv(
        output / "arcface_crossphoto_pairs.csv",
        evaluated_pairs,
        pair_fields,
    )
    atomic_csv(
        output / "arcface_crossphoto_failures.csv",
        failure_pairs,
        pair_fields,
    )
    atomic_csv(
        output / "arcface_embedding_failures.csv",
        embedding_failures,
        failure_fields,
    )
    atomic_csv(
        output / "arcface_crossphoto_osr_by_demographic.csv",
        demographic_rows,
        demographic_fields,
    )
    atomic_csv(
        output / "arcface_crossphoto_dataset_summary.csv",
        dataset_rows,
        dataset_fields,
    )
    atomic_csv(
        output / "arcface_crossphoto_paper_table.csv",
        paper_rows,
        paper_fields,
    )

    summary_lines = [
        "CIAGAN ARCFACE CROSS-PHOTO VERIFICATION ATTACK",
        "=" * 60,
        "Model: ArcFace",
        "Detector: MTCNN",
        "Alignment: enabled",
        "DeepFace normalization: base",
        f"Cosine threshold: {args.threshold}",
        "Obfuscation success rule: cosine distance > threshold",
        "",
    ]

    for dataset_row in dataset_rows:
        summary_lines.extend([
            dataset_row["dataset"],
            "-" * len(dataset_row["dataset"]),
            f"Intended comparisons: "
            f"{dataset_row['intended_pairs']}",
            f"Valid comparisons: {dataset_row['valid_pairs']}",
            f"Failed comparisons: {dataset_row['failed_pairs']}",
            f"Coverage: {dataset_row['coverage_percent']}%",
            f"Paper overall macro OSR: "
            f"{dataset_row['paper_overall_macro_osr_percent']}%",
            f"Diagnostic pooled micro OSR: "
            f"{dataset_row['diagnostic_micro_osr_percent']}%",
        ])

        for row in demographic_rows:
            if row["dataset"] == dataset_row["dataset"]:
                summary_lines.append(
                    f"  {row['demographic_code']} "
                    f"{row['demographic']}: "
                    f"OSR={row['osr_percent']}%, "
                    f"valid={row['valid_pairs']}/"
                    f"{row['intended_pairs']}, "
                    f"coverage={row['coverage_percent']}%"
                )
        summary_lines.append("")

    atomic_text(
        output / "arcface_crossphoto_summary.txt",
        "\n".join(summary_lines) + "\n",
    )

    print("\n".join(summary_lines), flush=True)
    print(f"[DONE] Results: {output}", flush=True)

    if args.fail_on_embedding_error and failure_pairs:
        raise RuntimeError(
            f"{len(failure_pairs)} intended comparisons failed"
        )


if __name__ == "__main__":
    main()