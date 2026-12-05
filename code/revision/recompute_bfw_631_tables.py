#!/usr/bin/env python3
"""Recompute the paper's BFW Tables 2--7 on the screened 631-ID cohort.

This script performs no model or cloud inference.  It filters saved pair-level
records using the manually reviewed overlap-exclusion list and re-aggregates
the BFW results from unrounded subgroup counts.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence


GROUPS = ("AF", "AM", "BF", "BM", "IF", "IM", "WF", "WM")
EXPECTED_COMPARISONS = {
    "AF": 156,
    "AM": 164,
    "BF": 156,
    "BM": 152,
    "IF": 150,
    "IM": 156,
    "WF": 164,
    "WM": 164,
}
METHOD_ORDER = (
    "dp2",
    "ciagan",
    "stylegan0-3",
    "stylegan0-4",
    "c3_delta28",
    "c3_delta32",
    "c3_delta32_vpush4",
)
DISPLAY = {
    "dp2": "DeepPrivacy2",
    "ciagan": "CIAGAN",
    "stylegan0-3": "StyleGAN0--3",
    "stylegan0-4": "StyleGAN0--4",
    "c3_delta28": r"C3, $\Delta=28$",
    "c3_delta32": r"C3, $\Delta=32$",
    "c3_delta32_vpush4": r"C3, $\Delta=32,\beta=4$",
}
DEMO_TOKEN_TO_CODE = {
    "asianfemales": "AF",
    "asianmales": "AM",
    "blackfemales": "BF",
    "blackmales": "BM",
    "indianfemales": "IF",
    "indianmales": "IM",
    "whitefemales": "WF",
    "whitemales": "WM",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclusions", required=True, type=Path)
    parser.add_argument(
        "--arcface-pairs",
        required=True,
        action="append",
        type=Path,
        help="Pair-level ArcFace CSV; repeat for DP2, CIAGAN, StyleGAN, and C3.",
    )
    parser.add_argument(
        "--demographic-pairs",
        required=True,
        action="append",
        type=Path,
        help="Pair-level demographic CSV; repeat for DP2, CIAGAN, and C3.",
    )
    parser.add_argument("--rekognition-pairs", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail unless all seven verifier methods and all five preservation rows are present.",
    )
    return parser.parse_args()


def token(value: object) -> str:
    return "".join(ch for ch in str(value).lower() if ch.isalnum())


def read_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def read_exclusions(path: Path) -> set[str]:
    identities = {
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    if len(identities) != 25:
        raise ValueError(f"Expected 25 excluded BFW identities, found {len(identities)}")
    return identities


def is_bfw(row: Mapping[str, str]) -> bool:
    return "bfw" in token(row.get("dataset", ""))


def method_key(row: Mapping[str, str]) -> str:
    combined = token(f"{row.get('method', '')} {row.get('dataset', '')}")
    if "delta32vpush4" in combined or ("delta32" in combined and "vpush4" in combined):
        return "c3_delta32_vpush4"
    if "delta32" in combined:
        return "c3_delta32"
    if "delta28" in combined:
        return "c3_delta28"
    if "stylegan03" in combined or "stylegan0to3" in combined:
        return "stylegan0-3"
    if "stylegan04" in combined or "stylegan0to4" in combined:
        return "stylegan0-4"
    if "deepprivacy2" in combined or token(row.get("method", "")) == "dp2":
        return "dp2"
    if "ciagan" in combined:
        return "ciagan"
    raise ValueError(f"Cannot infer method from dataset={row.get('dataset')!r}, method={row.get('method')!r}")


def group_code(row: Mapping[str, str]) -> str:
    direct = row.get("demographic_code", "").strip().upper()
    if direct in GROUPS:
        return direct
    inferred = DEMO_TOKEN_TO_CODE.get(token(row.get("demographic", "")))
    if inferred:
        return inferred
    raise ValueError(f"Cannot infer demographic group from row: {row}")


def to_flag(value: object) -> int | None:
    text = str(value).strip().lower()
    if text in {"1", "1.0", "true", "yes"}:
        return 1
    if text in {"0", "0.0", "false", "no"}:
        return 0
    return None


def percent(numerator: int, denominator: int) -> float | None:
    return 100.0 * numerator / denominator if denominator else None


def mean_complete(values: Sequence[float | None]) -> float | None:
    return sum(value for value in values if value is not None) / len(values) if values and all(value is not None for value in values) else None


def fairness(rates: Mapping[str, float | None], tolerance: float = 10.0) -> Dict[str, float | None]:
    ordered = [rates.get(code) for code in GROUPS]
    if any(value is None for value in ordered):
        return {"range": None, "ab": None, "db": None}
    values = [float(value) for value in ordered if value is not None]
    gap = max(values) - min(values)
    pair_gaps = [abs(left - right) for left, right in itertools.combinations(values, 2)]
    ab = 100.0 * sum(delta > tolerance + 1e-12 for delta in pair_gaps) / len(pair_gaps)
    sorted_values = sorted(values)
    db = 100.0 * sum(value - sorted_values[0] > tolerance + 1e-12 for value in sorted_values[1:]) / 7
    return {"range": gap, "ab": ab, "db": db}


def aggregate_binary(
    rows: Iterable[Mapping[str, str]],
    valid_field: str,
    success_field: str,
) -> Dict[str, Dict[str, float | int | None]]:
    groups: MutableMapping[str, List[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        groups[group_code(row)].append(row)
    result: Dict[str, Dict[str, float | int | None]] = {}
    for code in GROUPS:
        items = groups.get(code, [])
        valid_items = [row for row in items if to_flag(row.get(valid_field, "")) == 1]
        successes = sum(to_flag(row.get(success_field, "")) == 1 for row in valid_items)
        result[code] = {
            "intended": len(items),
            "valid": len(valid_items),
            "successes": successes,
            "rate": percent(successes, len(valid_items)),
            "coverage": percent(len(valid_items), len(items)),
        }
    return result


def arcface_valid(row: Mapping[str, str]) -> bool:
    return row.get("status", "").strip().lower() == "ok" and to_flag(row.get("obfuscation_success", "")) is not None


def collect_arcface(paths: Sequence[Path], exclusions: set[str]) -> Dict[str, Dict[str, Dict[str, float | int | None]]]:
    by_method: MutableMapping[str, List[Dict[str, str]]] = defaultdict(list)
    for path in paths:
        for row in read_rows(path):
            if is_bfw(row) and row.get("identity", "").strip() not in exclusions:
                by_method[method_key(row)].append(row)
    output = {}
    for method, rows in by_method.items():
        for row in rows:
            row["_valid"] = "1" if arcface_valid(row) else "0"
        output[method] = aggregate_binary(rows, "_valid", "obfuscation_success")
    return output


def demographic_fields(row: Mapping[str, str]) -> Dict[str, tuple[str, str]]:
    if "race_pair_valid" in row:
        return {
            "race": ("race_pair_valid", "race_preserved"),
            "gender": ("gender_pair_valid", "gender_preserved"),
            "joint": ("joint_pair_valid", "joint_preserved"),
        }
    if "paired_race_valid" in row:
        return {
            "race": ("paired_race_valid", "paired_race_agreement"),
            "gender": ("paired_gender_valid", "paired_gender_agreement"),
            "joint": ("paired_joint_valid", "paired_joint_agreement"),
        }
    raise ValueError("Unrecognized demographic-pair CSV schema")


def collect_demographics(
    paths: Sequence[Path], exclusions: set[str]
) -> Dict[str, Dict[str, Dict[str, Dict[str, float | int | None]]]]:
    by_method: MutableMapping[str, List[Dict[str, str]]] = defaultdict(list)
    for path in paths:
        rows = read_rows(path)
        for row in rows:
            if is_bfw(row) and row.get("identity", "").strip() not in exclusions:
                by_method[method_key(row)].append(row)
    output = {}
    for method, rows in by_method.items():
        if not rows:
            continue
        fields = demographic_fields(rows[0])
        output[method] = {
            metric: aggregate_binary(rows, valid_field, success_field)
            for metric, (valid_field, success_field) in fields.items()
        }
    return output


def collect_rekognition(path: Path, exclusions: set[str]) -> Dict[str, Dict[str, Dict[str, float | int | None]]]:
    by_method: MutableMapping[str, List[Dict[str, str]]] = defaultdict(list)
    for row in read_rows(path):
        if is_bfw(row) and row.get("identity", "").strip() not in exclusions:
            row["_valid"] = "1" if row.get("status", "").strip().lower() == "ok" and to_flag(row.get("osr_indicator", "")) is not None else "0"
            by_method[method_key(row)].append(row)
    return {
        method: aggregate_binary(rows, "_valid", "osr_indicator")
        for method, rows in by_method.items()
    }


def collect_rekognition_thresholds(
    path: Path,
    exclusions: set[str],
    thresholds: Sequence[float],
) -> Dict[float, Dict[str, Dict[str, Dict[str, float | int | None]]]]:
    """Re-apply offline thresholds to the saved BFW similarity scores."""
    retained: List[Dict[str, str]] = []
    for row in read_rows(path):
        if is_bfw(row) and row.get("identity", "").strip() not in exclusions:
            retained.append(row)

    output: Dict[float, Dict[str, Dict[str, Dict[str, float | int | None]]]] = {}
    for threshold in thresholds:
        by_method: MutableMapping[str, List[Dict[str, str]]] = defaultdict(list)
        for source in retained:
            row = dict(source)
            try:
                similarity = float(row.get("similarity", ""))
            except (TypeError, ValueError):
                similarity = float("nan")
            valid = row.get("status", "").strip().lower() == "ok" and similarity == similarity
            row["_valid"] = "1" if valid else "0"
            row["_threshold_success"] = "1" if valid and similarity < threshold else "0"
            by_method[method_key(row)].append(row)
        output[threshold] = {
            method: aggregate_binary(rows, "_valid", "_threshold_success")
            for method, rows in by_method.items()
        }
    return output


def rekognition_inventory(path: Path, exclusions: set[str]) -> Dict[str, object]:
    """Count intended, path-matched, and valid rows after BFW exclusions."""
    rows = [
        row
        for row in read_rows(path)
        if not is_bfw(row) or row.get("identity", "").strip() not in exclusions
    ]
    by_dataset: Dict[str, Dict[str, int]] = {}
    for dataset in ("BFW", "Subset100"):
        selected = [row for row in rows if row.get("dataset", "").strip() == dataset]
        by_dataset[dataset] = {
            "intended": len(selected),
            "missing_output": sum(row.get("status", "").strip().lower() == "missing_output" for row in selected),
            "permanent_error": sum(row.get("status", "").strip().lower() == "permanent_error" for row in selected),
            "valid": sum(row.get("status", "").strip().lower() == "ok" for row in selected),
        }
        by_dataset[dataset]["matched_paths"] = (
            by_dataset[dataset]["intended"] - by_dataset[dataset]["missing_output"]
        )
    total = {
        field: sum(dataset_counts[field] for dataset_counts in by_dataset.values())
        for field in ("intended", "missing_output", "permanent_error", "valid", "matched_paths")
    }
    bfw_error_groups: MutableMapping[str, int] = defaultdict(int)
    for row in rows:
        if is_bfw(row) and row.get("status", "").strip().lower() == "permanent_error":
            bfw_error_groups[group_code(row)] += 1
    return {
        "by_dataset": by_dataset,
        "total": total,
        "bfw_permanent_errors_by_group": dict(sorted(bfw_error_groups.items())),
    }


def metric_summary(groups: Mapping[str, Mapping[str, float | int | None]]) -> Dict[str, float | int | None]:
    rates = [groups.get(code, {}).get("rate") for code in GROUPS]
    intended = sum(int(groups.get(code, {}).get("intended", 0) or 0) for code in GROUPS)
    valid = sum(int(groups.get(code, {}).get("valid", 0) or 0) for code in GROUPS)
    return {
        "macro_rate": mean_complete(rates),
        "coverage": percent(valid, intended),
        "intended": intended,
        "valid": valid,
    }


def fmt(value: float | int | None, digits: int = 2) -> str:
    return "--" if value is None else f"{float(value):.{digits}f}"


def write_csv(path: Path, rows: Sequence[Mapping[str, object]], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def flatten_subgroups(
    family: str,
    data: Mapping[str, Mapping[str, Mapping[str, float | int | None]]],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for method in METHOD_ORDER:
        if method not in data:
            continue
        for code in GROUPS:
            rows.append({"family": family, "method": method, "group": code, **data[method][code]})
    return rows


def main() -> int:
    args = parse_args()
    exclusions = read_exclusions(args.exclusions)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    arcface = collect_arcface(args.arcface_pairs, exclusions)
    demographics = collect_demographics(args.demographic_pairs, exclusions)
    rekognition = collect_rekognition(args.rekognition_pairs, exclusions)
    rekognition_thresholds = collect_rekognition_thresholds(
        args.rekognition_pairs, exclusions, (70.0, 80.0, 90.0, 95.0, 99.0)
    )
    rekognition_audit = rekognition_inventory(args.rekognition_pairs, exclusions)

    expected_arcface = set(METHOD_ORDER)
    expected_demo = {"dp2", "ciagan", "c3_delta28", "c3_delta32", "c3_delta32_vpush4"}
    missing_arcface = sorted(expected_arcface - set(arcface))
    missing_demo = sorted(expected_demo - set(demographics))
    missing_rekognition = sorted(expected_arcface - set(rekognition))
    if args.strict and (missing_arcface or missing_demo or missing_rekognition):
        raise RuntimeError(
            f"Incomplete inputs: ArcFace missing={missing_arcface}; demographics missing={missing_demo}; "
            f"Rekognition missing={missing_rekognition}"
        )

    # The complete Rekognition inventory is the canonical intended-cohort check.
    for method, groups in rekognition.items():
        observed = {code: int(groups[code]["intended"]) for code in GROUPS}
        if observed != EXPECTED_COMPARISONS:
            raise ValueError(f"{method}: screened cohort mismatch: {observed}")
    identity_count = sum(EXPECTED_COMPARISONS.values()) // 2
    if identity_count != 631:
        raise AssertionError(identity_count)

    subgroup_rows = flatten_subgroups("arcface_osr", arcface)
    subgroup_rows += flatten_subgroups("rekognition_osr", rekognition)
    for method in METHOD_ORDER:
        for metric in ("race", "gender", "joint"):
            if method in demographics:
                subgroup_rows += flatten_subgroups(
                    f"preservation_{metric}", {method: demographics[method][metric]}
                )
    write_csv(
        args.output_dir / "bfw_631_subgroup_counts.csv",
        subgroup_rows,
        ("family", "method", "group", "intended", "valid", "successes", "rate", "coverage"),
    )

    summaries: List[Dict[str, object]] = []
    for family, dataset in (("arcface_osr", arcface), ("rekognition_osr", rekognition)):
        for method in METHOD_ORDER:
            if method in dataset:
                summaries.append({"family": family, "method": method, **metric_summary(dataset[method])})
    for method in METHOD_ORDER:
        if method in demographics:
            for metric in ("race", "gender", "joint"):
                summaries.append(
                    {
                        "family": f"preservation_{metric}",
                        "method": method,
                        **metric_summary(demographics[method][metric]),
                    }
                )
    write_csv(
        args.output_dir / "bfw_631_method_summary.csv",
        summaries,
        ("family", "method", "macro_rate", "coverage", "intended", "valid"),
    )

    fairness_rows: List[Dict[str, object]] = []
    fairness_sources: List[tuple[str, str, Mapping[str, Mapping[str, float | int | None]]]] = []
    for method, groups in arcface.items():
        fairness_sources.append(("arcface_osr", method, groups))
    for method, groups in rekognition.items():
        fairness_sources.append(("rekognition_osr", method, groups))
    for method, metrics in demographics.items():
        for metric, groups in metrics.items():
            fairness_sources.append((f"preservation_{metric}", method, groups))
    for family, method, groups in fairness_sources:
        rates = {code: groups[code]["rate"] for code in GROUPS}
        fairness_rows.append({"family": family, "method": method, **fairness(rates)})
    fairness_rows.sort(key=lambda row: (str(row["family"]), METHOD_ORDER.index(str(row["method"]))))
    write_csv(
        args.output_dir / "bfw_631_fairness.csv",
        fairness_rows,
        ("family", "method", "range", "ab", "db"),
    )

    threshold_rows: List[Dict[str, object]] = []
    for threshold, methods in rekognition_thresholds.items():
        for method in METHOD_ORDER:
            if method in methods:
                threshold_rows.append(
                    {
                        "threshold": threshold,
                        "method": method,
                        **metric_summary(methods[method]),
                    }
                )
    write_csv(
        args.output_dir / "bfw_631_rekognition_threshold_sweep.csv",
        threshold_rows,
        ("threshold", "method", "macro_rate", "coverage", "intended", "valid"),
    )
    (args.output_dir / "rekognition_631_inventory.json").write_text(
        json.dumps(rekognition_audit, indent=2) + "\n", encoding="utf-8"
    )

    summary_lookup = {(str(row["family"]), str(row["method"])): row for row in summaries}
    fair_lookup = {(str(row["family"]), str(row["method"])): row for row in fairness_rows}
    lines = [
        "% Auto-generated BFW cells for manuscript Tables 2--7.",
        "% Table 2: C3 R / G / J / ArcFace OSR (coverage) / Rekognition OSR (coverage)",
    ]
    for method in ("c3_delta28", "c3_delta32", "c3_delta32_vpush4"):
        if method not in demographics or method not in arcface or method not in rekognition:
            continue
        race = summary_lookup[("preservation_race", method)]
        gender = summary_lookup[("preservation_gender", method)]
        joint = summary_lookup[("preservation_joint", method)]
        af = summary_lookup[("arcface_osr", method)]
        rek = summary_lookup[("rekognition_osr", method)]
        lines.append(
            f"{DISPLAY[method]} & {fmt(race['macro_rate'])} & {fmt(gender['macro_rate'])} & "
            f"{fmt(joint['macro_rate'])} & {fmt(af['macro_rate'])} ({fmt(af['coverage'])}) & "
            f"{fmt(rek['macro_rate'])} ({fmt(rek['coverage'])}) \\\\"
        )

    lines += ["", "% Table 3: BFW ArcFace subgroup OSR and macro"]
    for method in METHOD_ORDER:
        if method not in arcface:
            continue
        values = [fmt(arcface[method][code]["rate"], 1) for code in GROUPS]
        values.append(fmt(summary_lookup[("arcface_osr", method)]["macro_rate"], 1))
        lines.append(f"{DISPLAY[method]} & " + " & ".join(values) + r" \\")

    lines += ["", "% Table 4: BFW paired race/gender agreement and macro"]
    for method in ("dp2", "ciagan", "c3_delta28", "c3_delta32", "c3_delta32_vpush4"):
        if method not in demographics:
            continue
        values = [
            f"{fmt(demographics[method]['race'][code]['rate'], 1)}/{fmt(demographics[method]['gender'][code]['rate'], 1)}"
            for code in GROUPS
        ]
        values.append(
            f"{fmt(summary_lookup[('preservation_race', method)]['macro_rate'], 1)}/"
            f"{fmt(summary_lookup[('preservation_gender', method)]['macro_rate'], 1)}"
        )
        lines.append(f"{DISPLAY[method]} & " + " & ".join(values) + r" \\")

    lines += ["", "% Table 5: BFW race fairness / gender fairness"]
    for method in ("dp2", "ciagan", "c3_delta28", "c3_delta32", "c3_delta32_vpush4"):
        if ("preservation_race", method) not in fair_lookup:
            continue
        race = fair_lookup[("preservation_race", method)]
        gender = fair_lookup[("preservation_gender", method)]
        lines.append(
            f"{DISPLAY[method]} & {fmt(race['range'])}/{fmt(race['ab'], 1)}/{fmt(race['db'], 1)} & "
            f"{fmt(gender['range'])}/{fmt(gender['ab'], 1)}/{fmt(gender['db'], 1)} \\\\"
        )

    lines += ["", "% Table 6: BFW Rekognition macro OSR / coverage"]
    for method in METHOD_ORDER:
        if method in rekognition:
            row = summary_lookup[("rekognition_osr", method)]
            lines.append(f"{DISPLAY[method]} & {fmt(row['macro_rate'])} & {fmt(row['coverage'])} \\\\ ")

    lines += ["", "% Table 7: BFW ArcFace fairness / Rekognition fairness"]
    for method in METHOD_ORDER:
        if ("arcface_osr", method) not in fair_lookup or ("rekognition_osr", method) not in fair_lookup:
            continue
        af = fair_lookup[("arcface_osr", method)]
        rek = fair_lookup[("rekognition_osr", method)]
        lines.append(
            f"{DISPLAY[method]} & {fmt(af['range'])}/{fmt(af['ab'], 1)}/{fmt(af['db'], 1)} & "
            f"{fmt(rek['range'])}/{fmt(rek['ab'], 1)}/{fmt(rek['db'], 1)} \\\\"
        )
    lines += ["", "% Appendix: BFW Rekognition threshold sweep (T=70/80/90/95/99)"]
    threshold_lookup = {
        (float(row["threshold"]), str(row["method"])): row for row in threshold_rows
    }
    for method in METHOD_ORDER:
        values = [
            fmt(threshold_lookup[(threshold, method)]["macro_rate"])
            for threshold in (70.0, 80.0, 90.0, 95.0, 99.0)
        ]
        lines.append(f"{DISPLAY[method]} & " + " & ".join(values) + " \\\\")

    (args.output_dir / "bfw_631_latex_rows.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "screened_identity_count": identity_count,
        "screened_comparison_count": sum(EXPECTED_COMPARISONS.values()),
        "excluded_identity_count": len(exclusions),
        "excluded_identities": sorted(exclusions),
        "expected_comparisons_by_group": EXPECTED_COMPARISONS,
        "inputs": {
            "arcface_pairs": [str(path.resolve()) for path in args.arcface_pairs],
            "demographic_pairs": [str(path.resolve()) for path in args.demographic_pairs],
            "rekognition_pairs": str(args.rekognition_pairs.resolve()),
        },
        "available_methods": {
            "arcface": sorted(arcface),
            "demographics": sorted(demographics),
            "rekognition": sorted(rekognition),
        },
        "missing_methods": {
            "arcface": missing_arcface,
            "demographics": missing_demo,
            "rekognition": missing_rekognition,
        },
    }
    (args.output_dir / "bfw_631_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest["available_methods"], indent=2))
    if missing_arcface or missing_demo or missing_rekognition:
        print(f"WARNING: missing ArcFace={missing_arcface}; demographics={missing_demo}; Rekognition={missing_rekognition}")
    print(f"Wrote screened-cohort aggregates to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
