#!/usr/bin/env python3
import os
import csv
from collections import defaultdict

from facepp_client import call_facepp_compare

# Paths
DATA_ROOT = "/home/sadegh/stylegan2-ada-pytorch/Subset100_data"
ORIG_ROOT = os.path.join(DATA_ROOT, "Subset100_aligned")
EDITED_BASE = os.path.join(DATA_ROOT, "edited100", "race_black_svm_c3")

# The C3 variants we care about
VARIANTS = [
    "delta36",
    "delta24",
    "delta32",
    "delta28",
    "delta36-vpush2",
    "delta36-vpush1",
    "delta24-vpush2",
    "delta24-vpush1",
]

SCENARIO = "S2"
TAU_CONF = 70.0

PAIR_CSV = "facepp_race_black_svm_c3_S2_pairs.csv"
SUMMARY_CSV = "facepp_race_black_svm_c3_S2_summary.csv"


def list_demographics():
    demos = []
    for name in sorted(os.listdir(ORIG_ROOT)):
        path = os.path.join(ORIG_ROOT, name)
        if os.path.isdir(path):
            demos.append(name)
    return demos


def build_orig_index(demographics):
    """
    orig_index[demo][id] = sorted list of image paths in Subset100_aligned
    (we expect exactly 2 images per identity).
    """
    orig_index = {}
    for demo in demographics:
        demo_root = os.path.join(ORIG_ROOT, demo)
        demo_map = {}
        for id_name in sorted(os.listdir(demo_root)):
            id_root = os.path.join(demo_root, id_name)
            if not os.path.isdir(id_root):
                continue
            imgs = [
                os.path.join(id_root, f)
                for f in sorted(os.listdir(id_root))
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ]
            if len(imgs) < 2:
                # skip weird identities
                continue
            demo_map[id_name] = imgs
        orig_index[demo] = demo_map
    return orig_index


def load_existing_pairs():
    """
    Returns:
        existing_conf: dict[
            (variant, scenario, demo, identity, orig_rel, edited_rel) -> confidence (float)
        ]
    """
    existing_conf = {}
    if not os.path.exists(PAIR_CSV):
        return existing_conf

    with open(PAIR_CSV, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (
                row["variant"],
                row["scenario"],
                row["demo"],
                row["identity"],
                row["orig_relpath"],
                row["edited_relpath"],
            )
            conf_str = row.get("confidence", "").strip()
            if conf_str:
                try:
                    existing_conf[key] = float(conf_str)
                except ValueError:
                    # leave as missing
                    pass
    return existing_conf


def main():
    demos = list_demographics()
    print("Demographics:", demos)

    orig_index = build_orig_index(demos)
    print("Built original index.")

    existing_conf = load_existing_pairs()
    print(f"Loaded {len(existing_conf)} existing non-empty confidences from {PAIR_CSV}")

    fieldnames = [
        "variant",
        "scenario",
        "demo",
        "identity",
        "orig_relpath",
        "edited_relpath",
        "confidence",
    ]

    rows_for_csv = []
    summary_counts = defaultdict(lambda: defaultdict(lambda: {"succ": 0, "total": 0}))

    for variant in VARIANTS:
        print(f"\n=== Processing variant {variant} (Scenario {SCENARIO}) ===")
        edited_root = os.path.join(EDITED_BASE, variant)

        for demo in demos:
            demo_root = os.path.join(edited_root, demo)
            if not os.path.isdir(demo_root):
                continue

            for id_name in sorted(os.listdir(demo_root)):
                id_root = os.path.join(demo_root, id_name)
                if not os.path.isdir(id_root):
                    continue

                if demo not in orig_index or id_name not in orig_index[demo]:
                    # missing original pair for this identity
                    continue

                orig_imgs = orig_index[demo][id_name]
                # Scenario S2: "other photo" of the same identity.
                # Use the second original image (index 1) consistently.
                orig_img = orig_imgs[1]

                for fname in sorted(os.listdir(id_root)):
                    if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                        continue
                    edited_img = os.path.join(id_root, fname)

                    orig_rel = os.path.relpath(orig_img, DATA_ROOT)
                    edited_rel = os.path.relpath(edited_img, DATA_ROOT)

                    key = (variant, SCENARIO, demo, id_name, orig_rel, edited_rel)

                    # Default: missing confidence
                    conf_val = None

                    if key in existing_conf:
                        conf_val = existing_conf[key]
                    else:
                        conf_val = call_facepp_compare(orig_img, edited_img)

                    # Build row
                    row = {
                        "variant": variant,
                        "scenario": SCENARIO,
                        "demo": demo,
                        "identity": id_name,
                        "orig_relpath": orig_rel,
                        "edited_relpath": edited_rel,
                        "confidence": "" if conf_val is None else f"{conf_val:.4f}",
                    }
                    rows_for_csv.append(row)

                    # Update OSR summary only if we got a valid confidence
                    if conf_val is not None:
                        summary_counts[variant][demo]["total"] += 1
                        # OSR: success = Face++ rejects as different (conf < tau)
                        if conf_val < TAU_CONF:
                            summary_counts[variant][demo]["succ"] += 1

        print(f"[INFO] Finished variant {variant}. Total rows so far: {len(rows_for_csv)}")

    # Write pairs CSV (full rewrite, idempotent)
    with open(PAIR_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows_for_csv:
            writer.writerow(row)
    print(f"[INFO] Pair CSV written to: {PAIR_CSV}")

    # Build summary table
    summary_fieldnames = [
        "variant",
        "demo",
        "osr_percent",
        "num_pairs",
    ]
    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fieldnames)
        writer.writeheader()
        for variant in VARIANTS:
            if variant not in summary_counts:
                continue
            for demo in demos:
                cnt = summary_counts[variant].get(demo, {"succ": 0, "total": 0})
                succ = cnt["succ"]
                total = cnt["total"]
                if total > 0:
                    osr_pct = 100.0 * succ / total
                else:
                    osr_pct = ""
                writer.writerow(
                    {
                        "variant": variant,
                        "demo": demo,
                        "osr_percent": "" if osr_pct == "" else f"{osr_pct:.2f}",
                        "num_pairs": total,
                    }
                )

    print(f"[INFO] Summary CSV written to: {SUMMARY_CSV}")
    print("[DONE] race_black_svm_c3 Face++ OSR S2 collection + summary complete.")


if __name__ == "__main__":
    main()
