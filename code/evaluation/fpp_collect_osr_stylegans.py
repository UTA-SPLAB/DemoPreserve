#!/usr/bin/env python3
import os
import csv
import time
import random
import requests
from collections import defaultdict

# ================= CONFIG =====================

ORIG_ROOT = "/home/sadegh/stylegan2-ada-pytorch/Subset100_data/Subset100_aligned"
STYLEGAN_ROOT_BASE = "/home/sadegh/stylegan2-ada-pytorch/Subset100_data/edited100/stylegans"
STYLEGAN_SETS = ["stylegan02", "stylegan03", "stylegan04", "stylegan05"]

THR = 70.0           # Face++ threshold
SLEEP_BETWEEN = 0.8  # seconds between successful calls
FACEPP_URL = "https://api-us.faceplusplus.com/facepp/v3/compare"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

KEY_POOLS = []

OUT_DIR = "facepp_stylegan_osr"

# ================= UTILS =====================

def load_key_pools():
    """Read user-supplied credentials without storing them in source or outputs."""
    pools = []
    for suffix in ("", "_2", "_3", "_4"):
        key = os.environ.get("FACEPP_API_KEY" + suffix)
        secret = os.environ.get("FACEPP_API_SECRET" + suffix)
        if bool(key) != bool(secret):
            raise SystemExit("Set both FACEPP_API_KEY{0} and FACEPP_API_SECRET{0}.".format(suffix))
        if key and secret:
            pools.append({"name": "Face++" + suffix, "api_key": key, "api_secret": secret})
    if not pools:
        raise SystemExit("Set FACEPP_API_KEY and FACEPP_API_SECRET before running Face++ collection.")
    return pools


def is_img(fname):
    return os.path.splitext(fname)[1].lower() in IMG_EXTS

def find_stylegan_demo_dir(set_root, demo_name):
    """
    Some sets might be /styleganXX/<demo>/...
    others /styleganXX/Subset100/<demo>/...
    Try both.
    """
    cand1 = os.path.join(set_root, demo_name)
    cand2 = os.path.join(set_root, "Subset100", demo_name)
    if os.path.isdir(cand1):
        return cand1
    if os.path.isdir(cand2):
        return cand2
    return None

def collect_pairs_for_set(set_name):
    """
    Build Scenario S1 and S2 pairs for a given stylegan set.

    S1: stylegan(img_i) vs same original image.
    S2: stylegan(img_i) vs other original of same identity.
    """
    set_root = os.path.join(STYLEGAN_ROOT_BASE, set_name)
    pairs_s1 = []  # (demo, edited_path, orig_path)
    pairs_s2 = []

    if not os.path.isdir(set_root):
        print(f"[WARN] set root does not exist: {set_root}")
        return pairs_s1, pairs_s2

    demos = [d for d in os.listdir(ORIG_ROOT)
             if os.path.isdir(os.path.join(ORIG_ROOT, d))]
    demos.sort()

    for demo in demos:
        orig_demo_dir = os.path.join(ORIG_ROOT, demo)
        sg_demo_dir = find_stylegan_demo_dir(set_root, demo)
        if sg_demo_dir is None:
            print(f"[WARN] demo {demo} missing in {set_root}")
            continue

        id_names = [i for i in os.listdir(orig_demo_dir)
                    if os.path.isdir(os.path.join(orig_demo_dir, i))]
        id_names.sort()

        for id_name in id_names:
            orig_id_dir = os.path.join(orig_demo_dir, id_name)
            sg_id_dir = os.path.join(sg_demo_dir, id_name)
            if not os.path.isdir(sg_id_dir):
                # no stylegan images for this id
                continue

            orig_files = [f for f in os.listdir(orig_id_dir) if is_img(f)]
            sg_files = [f for f in os.listdir(sg_id_dir) if is_img(f)]
            if not orig_files or not sg_files:
                continue

            # Map by stem (basename without extension) to allow .png vs .jpg
            orig_map = {
                os.path.splitext(f)[0]: os.path.join(orig_id_dir, f)
                for f in orig_files
            }
            sg_map = {
                os.path.splitext(f)[0]: os.path.join(sg_id_dir, f)
                for f in sg_files
            }

            common_stems = sorted(set(orig_map.keys()) & set(sg_map.keys()))
            if not common_stems:
                continue

            # Scenario S1: pair with same stem
            for stem in common_stems:
                pairs_s1.append((demo, sg_map[stem], orig_map[stem]))

            # Scenario S2: edited vs other original of same id
            if len(common_stems) >= 2:
                stems = common_stems
                for i, stem in enumerate(stems):
                    if len(stems) == 2:
                        other_stem = stems[1 - i]  # simple swap
                    else:
                        choices = stems[:i] + stems[i+1:]
                        other_stem = random.choice(choices)
                    pairs_s2.append((demo, sg_map[stem], orig_map[other_stem]))

    return pairs_s1, pairs_s2

def call_facepp(path1, path2, key_index):
    """
    Call Face++ compare on two local image paths, rotating keys if needed.
    Returns (confidence, new_key_index).
    """
    num_keys = len(KEY_POOLS)
    tries = 0
    while tries < num_keys:
        kp = KEY_POOLS[key_index]
        name = kp["name"]
        data = {"api_key": kp["api_key"], "api_secret": kp["api_secret"]}
        files = {
            "image_file1": open(path1, "rb"),
            "image_file2": open(path2, "rb"),
        }
        try:
            resp = requests.post(FACEPP_URL, data=data, files=files, timeout=30)
        finally:
            files["image_file1"].close()
            files["image_file2"].close()

        if resp.status_code == 200:
            j = resp.json()
            if "confidence" in j:
                conf = float(j["confidence"])
                return conf, (key_index + 1) % num_keys
            else:
                msg = j.get("error_message", "no confidence field")
                print(f"[WARN] Face++ error with key {name}: {msg}")
        else:
            print(f"[WARN] HTTP {resp.status_code} from Face++ using key {name}")

        key_index = (key_index + 1) % num_keys
        tries += 1
        time.sleep(2.0)

    raise RuntimeError("Face++ failed with all keys")

def process_set(set_name):
    pairs_s1, pairs_s2 = collect_pairs_for_set(set_name)
    print(f"\n==============================")
    print(f"Processing {set_name}")
    print(f"  S1 pairs: {len(pairs_s1)}")
    print(f"  S2 pairs: {len(pairs_s2)}")
    print(f"==============================")

    scenarios = [("S1", pairs_s1), ("S2", pairs_s2)]
    key_index = 0

    for scen_name, pairs in scenarios:
        if not pairs:
            print(f"[WARN] No pairs for {set_name} scenario {scen_name}")
            continue

        stats = defaultdict(lambda: {"pairs": 0, "osr_count": 0})
        total = 0

        csv_name = os.path.join(
            OUT_DIR,
            f"facepp_{set_name}_osr_{scen_name}.csv",
        )
        with open(csv_name, "w", newline="") as f_csv:
            writer = csv.writer(f_csv)
            writer.writerow(
                ["set", "scenario", "demo", "idx",
                 "edited_path", "orig_path", "confidence", "osr_indicator"]
            )

            for idx, (demo, edit_path, orig_path) in enumerate(pairs, start=1):
                conf, key_index = call_facepp(edit_path, orig_path, key_index)
                osr_ind = 1 if conf < THR else 0

                stats[demo]["pairs"] += 1
                stats[demo]["osr_count"] += osr_ind
                stats["_overall"]["pairs"] += 1
                stats["_overall"]["osr_count"] += osr_ind
                total += 1

                writer.writerow(
                    [set_name, scen_name, demo, idx,
                     edit_path, orig_path, f"{conf:.4f}", osr_ind]
                )

                if idx % 50 == 0 or idx == len(pairs):
                    print(f"[{set_name} {scen_name}] processed {idx}/{len(pairs)} pairs")
                time.sleep(SLEEP_BETWEEN)

        # Print summary table
        print(f"\nOSR summary for {set_name} (scenario {scen_name}, thr={THR}):")
        print("---------------------------------------------------------------")
        print(f"{'Demo':<16} {'#Pairs':>8} {'OSR (%)':>8}")
        print("---------------------------------------------------------------")
        for demo in sorted(d for d in stats.keys() if d != "_overall"):
            n = stats[demo]["pairs"]
            fp = stats[demo]["osr_count"]
            osr = 100.0 * fp / n if n > 0 else 0.0
            print(f"{demo:<16} {n:>8d} {osr:>8.1f}")

        n_tot = stats["_overall"]["pairs"]
        fp_tot = stats["_overall"]["osr_count"]
        osr_tot = 100.0 * fp_tot / n_tot if n_tot > 0 else 0.0
        print("---------------------------------------------------------------")
        print(f"{'Overall':<16} {n_tot:>8d} {osr_tot:>8.1f}")
        print(f"(results written to {csv_name})\n")

def main():
    global KEY_POOLS
    KEY_POOLS = load_key_pools()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"[INFO] ORIG_ROOT = {ORIG_ROOT}")
    print(f"[INFO] STYLEGAN_ROOT_BASE = {STYLEGAN_ROOT_BASE}")
    for set_name in STYLEGAN_SETS:
        process_set(set_name)

if __name__ == "__main__":
    main()
