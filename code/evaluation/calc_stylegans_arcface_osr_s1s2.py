#!/usr/bin/env python3
import os
import sys
import numpy as np
import pandas as pd
from collections import defaultdict
from deepface import DeepFace

# ---------------------------------------------------
# CONFIG
# ---------------------------------------------------
ORIG_ROOT = "/home/sadegh/stylegan2-ada-pytorch/Subset100_data/Subset100"
STYLEGANS_ROOT = "/home/sadegh/stylegan2-ada-pytorch/Subset100_data/edited100/stylegans"

STYLEGAN_METHODS = ["stylegan02", "stylegan03", "stylegan04", "stylegan05"]

# Demographic column order (must match folder names)
DEMO_ORDER = [
    "Asian_Females",
    "Asian_Males",
    "Black_Females",
    "Black_Males",
    "Indian_Females",
    "Indian_Males",
    "White_Females",
    "White_Males",
]

THR = 0.69  # OSR threshold: distance > THR => success

RESULTS_CSV = "results_arcface_stylegans/stylegans_arcface_osr_distances.csv"
OUT_DIR = "tables_arcface_stylegans"
os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------
# UTILS
# ---------------------------------------------------
def l2_normalize(v):
    v = np.asarray(v, dtype="float32")
    n = np.linalg.norm(v)
    if n < 1e-12:
        return v
    return v / n

def arcface_distance(e1, e2):
    e1 = l2_normalize(e1)
    e2 = l2_normalize(e2)
    cos = float(np.dot(e1, e2))
    return 1.0 - cos  # larger => more dissimilar

def build_dataset_structure(root):
    """
    root/demo/id/*.jpg
    returns: data[demo][id] = [img_paths...]
    """
    data = {}
    if not os.path.isdir(root):
        return data
    for demo in sorted(os.listdir(root)):
        demo_path = os.path.join(root, demo)
        if not os.path.isdir(demo_path):
            continue
        for pid in sorted(os.listdir(demo_path)):
            pid_path = os.path.join(demo_path, pid)
            if not os.path.isdir(pid_path):
                continue
            for fname in sorted(os.listdir(pid_path)):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                img_path = os.path.join(pid_path, fname)
                data.setdefault(demo, {}).setdefault(pid, []).append(img_path)
    return data

# global embedding cache
EMB = {}
FAILED = []

def get_embedding(path):
    if path in EMB:
        return EMB[path]
    try:
        reps = DeepFace.represent(
            path,
            model_name="ArcFace",
            detector_backend="mtcnn",
            enforce_detection=True,
        )
        if isinstance(reps, list):
            emb = reps[0]["embedding"]
        else:
            emb = reps["embedding"]
        emb = np.asarray(emb, dtype="float32")
        EMB[path] = emb
        return emb
    except Exception as e:
        FAILED.append(path)
        print(f"[WARN] Embedding failed for {path}: {e}")
        EMB[path] = None
        return None

# ---------------------------------------------------
# MAIN
# ---------------------------------------------------
def make_table(stats_scenario, scenario_name):
    """
    stats_scenario[method][demo] = {"succ": x, "total": y}
    returns df_tab (with AVG row) or (None, None) if empty
    """
    methods_sorted = [m for m in STYLEGAN_METHODS if m in stats_scenario]
    if not methods_sorted:
        return None, None

    table_rows = []
    for method in methods_sorted:
        row = {"delta": method}  # keep column name 'delta' for consistency
        totals = []
        for demo in DEMO_ORDER:
            succ = stats_scenario[method][demo]["succ"]
            tot  = stats_scenario[method][demo]["total"]
            if tot > 0:
                osr = 100.0 * succ / tot
                row[demo] = osr
                totals.append((succ, tot))
            else:
                row[demo] = np.nan
        if totals:
            succ_sum = sum(s for (s, t) in totals)
            tot_sum  = sum(t for (s, t) in totals)
            overall_osr = 100.0 * succ_sum / tot_sum
        else:
            overall_osr = np.nan
        row["Overall"] = overall_osr
        table_rows.append(row)

    df_tab = pd.DataFrame(table_rows)
    df_tab = df_tab[["delta"] + DEMO_ORDER + ["Overall"]]

    # AVG row (mean across methods, ignore NaNs)
    avg_row = {"delta": "AVG"}
    for col in DEMO_ORDER + ["Overall"]:
        avg_row[col] = df_tab[col].mean()
    df_tab = pd.concat([df_tab, pd.DataFrame([avg_row])], ignore_index=True)

    return df_tab, methods_sorted

def main():
    # 1) Load originals
    print(f"[INFO] Loading original dataset from {ORIG_ROOT}")
    orig = build_dataset_structure(ORIG_ROOT)
    if not orig:
        print("[ERROR] No original images found.")
        sys.exit(1)
    print(f"[INFO] Found demographics in originals: {list(orig.keys())}")

    # 2) Load stylegans & collect all image paths
    all_images = set()
    # originals
    for demo, ids in orig.items():
        for pid, imgs in ids.items():
            all_images.update(imgs)

    stylegan_data = {}
    for method in STYLEGAN_METHODS:
        method_root = os.path.join(STYLEGANS_ROOT, method)
        if not os.path.isdir(method_root):
            print(f"[WARN] Missing stylegan directory: {method_root}; skipping.")
            continue
        print(f"[INFO] Loading {method} from {method_root}")
        mdata = build_dataset_structure(method_root)
        if not mdata:
            print(f"[WARN] No images under {method_root}")
            continue
        stylegan_data[method] = mdata
        for demo, ids in mdata.items():
            for pid, imgs in ids.items():
                all_images.update(imgs)

    if not stylegan_data:
        print("[ERROR] No stylegan datasets loaded.")
        sys.exit(1)

    all_images = sorted(all_images)
    print(f"[INFO] Total unique images to embed (orig + stylegans): {len(all_images)}")
    print("[INFO] Using DeepFace.represent with ArcFace + mtcnn")

    # 3) Compute embeddings
    for i, img_path in enumerate(all_images, start=1):
        _ = get_embedding(img_path)
        if i % 50 == 0 or i == len(all_images):
            print(f"[INFO] Embedded {i}/{len(all_images)} images")
    ok = sum(e is not None for e in EMB.values())
    print(f"[INFO] Successful embeddings: {ok}")
    print(f"[INFO] Failed embeddings:     {len(FAILED)}")

    # 4) Generate pairs + distances for S1 and S2
    rows = []

    # stats[scenario][method][demo] = {"succ": 0, "total": 0}
    stats = {
        "S1": defaultdict(lambda: defaultdict(lambda: {"succ": 0, "total": 0})),
        "S2": defaultdict(lambda: defaultdict(lambda: {"succ": 0, "total": 0})),
    }

    for method, mdata in stylegan_data.items():
        print(f"[INFO] Processing method: {method}")
        for demo, ids in mdata.items():
            for pid, obf_imgs in ids.items():
                orig_demo_ids = orig.get(demo, {})
                orig_imgs = sorted(orig_demo_ids.get(pid, []))
                orig_imgs = [p for p in orig_imgs if EMB.get(p) is not None]
                if len(orig_imgs) == 0:
                    continue

                # map basename -> index
                basename_to_idx = {os.path.basename(p): i for i, p in enumerate(orig_imgs)}

                for obf_img in obf_imgs:
                    if EMB.get(obf_img) is None:
                        continue
                    obf_base = os.path.basename(obf_img)
                    e_obf = EMB[obf_img]

                    # --- S1: same photo ---
                    s1_orig = os.path.join(ORIG_ROOT, demo, pid, obf_base)
                    if os.path.isfile(s1_orig) and EMB.get(s1_orig) is not None:
                        e_org = EMB[s1_orig]
                        dist = arcface_distance(e_obf, e_org)
                        succ = int(dist > THR)
                        stats["S1"][method][demo]["succ"]  += succ
                        stats["S1"][method][demo]["total"] += 1
                        rows.append({
                            "method": method,
                            "scenario": "S1",
                            "demographic": demo,
                            "identity": pid,
                            "img_obf": obf_img,
                            "img_orig": s1_orig,
                            "distance": dist,
                        })

                    # --- S2: different photo of same ID ---
                    if len(orig_imgs) >= 2 and obf_base in basename_to_idx:
                        idx = basename_to_idx[obf_base]
                        if len(orig_imgs) == 2:
                            alt_idx = 1 - idx
                        else:
                            alt_idx = (idx + 1) % len(orig_imgs)
                        s2_orig = orig_imgs[alt_idx]
                        if EMB.get(s2_orig) is not None:
                            e_org = EMB[s2_orig]
                            dist = arcface_distance(e_obf, e_org)
                            succ = int(dist > THR)
                            stats["S2"][method][demo]["succ"]  += succ
                            stats["S2"][method][demo]["total"] += 1
                            rows.append({
                                "method": method,
                                "scenario": "S2",
                                "demographic": demo,
                                "identity": pid,
                                "img_obf": obf_img,
                                "img_orig": s2_orig,
                                "distance": dist,
                            })

    if not rows:
        print("[ERROR] No valid pairs were produced.")
        sys.exit(1)

    # 5) Save distances CSV
    df_rows = pd.DataFrame(rows)
    df_rows.to_csv(RESULTS_CSV, index=False)
    print(f"[INFO] Distance CSV written to: {RESULTS_CSV}")

    # 6) Tables for S1 and S2
    # ---------- S1 ----------
    df_s1, _ = make_table(stats["S1"], "S1")
    if df_s1 is not None:
        print("\n" + "="*72)
        print(f"ArcFace OSR summary for StyleGAN methods, Scenario S1 (same-photo), thr={THR}")
        print("="*72)
        print(df_s1.round(1).to_string(index=False))

        tex_s1 = os.path.join(OUT_DIR, f"arcface_stylegans_osr_S1_thr{int(THR*100):02d}.tex")
        with open(tex_s1, "w") as f:
            f.write("\\begin{table}[t]\n")
            f.write("  \\centering\n")
            f.write(f"  \\caption{{ArcFace OSR (\\%) for StyleGAN methods on Subset100 under Scenario~S1 (same-photo), distance threshold {THR}.}}\n")
            f.write("  \\label{tab:arcface_stylegans_osr_S1}\n")
            latex_df = df_s1.copy()
            latex_df[DEMO_ORDER + ["Overall"]] = latex_df[DEMO_ORDER + ["Overall"]].round(1)
            f.write(latex_df.to_latex(index=False, escape=True, na_rep="--"))
            f.write("\\end{table}\n")
        print(f"[INFO] LaTeX table for S1 written to: {tex_s1}")

    # ---------- S2 ----------
    df_s2, _ = make_table(stats["S2"], "S2")
    if df_s2 is not None:
        print("\n" + "="*72)
        print(f"ArcFace OSR summary for StyleGAN methods, Scenario S2 (different-photo), thr={THR}")
        print("="*72)
        print(df_s2.round(1).to_string(index=False))

        tex_s2 = os.path.join(OUT_DIR, f"arcface_stylegans_osr_S2_thr{int(THR*100):02d}.tex")
        with open(tex_s2, "w") as f:
            f.write("\\begin{table}[t]\n")
            f.write("  \\centering\n")
            f.write(f"  \\caption{{ArcFace OSR (\\%) for StyleGAN methods on Subset100 under Scenario~S2 (different-photo), distance threshold {THR}.}}\n")
            f.write("  \\label{tab:arcface_stylegans_osr_S2}\n")
            latex_df = df_s2.copy()
            latex_df[DEMO_ORDER + ["Overall"]] = latex_df[DEMO_ORDER + ["Overall"]].round(1)
            f.write(latex_df.to_latex(index=False, escape=True, na_rep="--"))
            f.write("\\end{table}\n")
        print(f"[INFO] LaTeX table for S2 written to: {tex_s2}")

    print("\n[DONE] StyleGAN ArcFace OSR S1/S2 distances + tables generated.")

if __name__ == "__main__":
    main()
