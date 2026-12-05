#!/usr/bin/env python3
import os, sys, glob, argparse, pickle, hashlib, json
import numpy as np, PIL.Image
import tensorflow as tf  # TF1 (NVlabs StyleGAN2)

# ---------------- TF1 StyleGAN2 loader ----------------
def _add_stylegan2_root_to_syspath(network_pkl: str):
    cands = []
    cands.append(os.getcwd())
    try:
        cands.append(os.path.dirname(os.path.abspath(__file__)))
    except Exception:
        pass
    net_abs = os.path.abspath(network_pkl)
    cands.append(os.path.dirname(os.path.dirname(net_abs)))
    env = os.environ.get("STYLEGAN2_TF1_ROOT")
    if env:
        cands.append(env)

    for root in cands:
        if root and os.path.isdir(os.path.join(root, "dnnlib")):
            if root not in sys.path:
                sys.path.insert(0, root)
            return root

    raise ModuleNotFoundError(
        "Could not locate TF1 StyleGAN2 repo root containing 'dnnlib/'. "
        "Run from the StyleGAN2 repo root (e.g., ~/generators-with-stylegan2), "
        "or set STYLEGAN2_TF1_ROOT=/path/to/generators-with-stylegan2, "
        "or pass an absolute --network path inside that repo."
    )

def load_stylegan2_tf1(network_pkl):
    _add_stylegan2_root_to_syspath(network_pkl)
    import dnnlib.tflib as tflib
    tflib.init_tf()
    with open(network_pkl, 'rb') as f:
        _G, _D, Gs = pickle.load(f, encoding='latin1')

    try:
        w_avg = Gs.vars['dlatent_avg'].eval()
    except Exception:
        try:
            w_avg = Gs.get_var('dlatent_avg')
        except Exception:
            w_avg = None

    def synth(ws_18x512):
        if ws_18x512.ndim == 2:
            ws_18x512 = ws_18x512[None, ...]  # (1,18,512)
        img = Gs.components.synthesis.run(
            ws_18x512.astype(np.float32),
            randomize_noise=False,
            output_transform=dict(func=tflib.convert_images_to_uint8, nchw_to_nhwc=True))
        return img[0]

    return synth, w_avg

# ---------------- I/O helpers ----------------
IMG_EXTS = ('.png', '.jpg', '.jpeg')

def find_image(base_root, rel_path_stem):
    if base_root is None:
        return None
    for ext in IMG_EXTS:
        p = os.path.join(base_root, rel_path_stem + ext)
        if os.path.isfile(p):
            return p
    return None

def tile_w_to_ws(w512):
    return np.tile(w512[None, :], (18, 1)).astype(np.float32)  # (18,512)

def load_preserve_normals_ws(droot, names):
    """
    Load preserve normals as (18,512).
    Accepts:
      - (18,512): kept as-is
      - (512,): tiled to (18,512)
    Then L2-normalize in flattened space.
    """
    U = []
    for nm in names:
        path = os.path.join(droot, f'{nm}.npy')
        if not os.path.isfile(path):
            print(f'[warn] missing direction: {path}', flush=True)
            continue
        u = np.load(path)
        if u.ndim == 1 and u.shape[0] == 512:
            u = tile_w_to_ws(u.astype(np.float32))
        elif u.ndim == 2 and u.shape == (18,512):
            u = u.astype(np.float32)
        else:
            raise ValueError(f'unexpected direction shape for {nm}: {u.shape}')

        uf = u.reshape(-1).astype(np.float32)
        uf /= (np.linalg.norm(uf) + 1e-9)
        U.append(u)

    if not U:
        return np.zeros((0,18,512), dtype=np.float32)
    return np.stack(U, axis=0).astype(np.float32)  # (m,18,512)

def projector_from_U_flat(U_flat_2d):
    """
    U_flat_2d: (D, m) where columns are unit normals in flattened space.
    Returns a function P(v_flat)-> projected v_flat.
    """
    if U_flat_2d.size == 0:
        return lambda v: v
    Q, _ = np.linalg.qr(U_flat_2d)  # (D,r)
    return lambda v: v - Q @ (Q.T @ v)

def save_panel_row(images, out_path, target_h=256):
    rs = []
    for im in images:
        H, W = im.shape[:2]
        new_w = int(W * (target_h / float(H)))
        rs.append(PIL.Image.fromarray(im).resize((new_w, target_h), PIL.Image.LANCZOS))
    total_w = sum(im.size[0] for im in rs)
    canvas = PIL.Image.new('RGB', (total_w, target_h))
    x = 0
    for im in rs:
        canvas.paste(im, (x, 0))
        x += im.size[0]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path)

def det_seed_for(rel_stem: str, k: int, base_seed: int) -> int:
    h = hashlib.sha256((rel_stem + f'|k={k}|seed={base_seed}').encode()).digest()
    return int.from_bytes(h[:8], 'little', signed=False) % (2**32 - 1)

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--latents-root', required=True, help='datasets/Subset_W tree')
    ap.add_argument('--orig-root', required=True, help='datasets/Subset tree (images)')
    ap.add_argument('--recon-root', required=True, help='datasets/Subset_reconstruct tree (images)')
    ap.add_argument('--directions-root', required=True, help='dir containing *.npy directions')
    ap.add_argument('--network', required=True, help='path to stylegan2-ffhq-config-f.pkl')
    ap.add_argument('--out-root', required=True, help='e.g., edited/delta24_svm')
    ap.add_argument('--out-panels-root', required=True, help='e.g., edited/delta24_svm/panel')
    ap.add_argument('--datasets-root', default='/home/sadegh/generators-with-stylegan2/datasets',
                    help='ONLY seeds jsons are written here')

    ap.add_argument('--delta', type=float, required=True)
    ap.add_argument('--num-cands', type=int, default=6)
    ap.add_argument('--steps', type=int, default=64)

    # NEW meaning here: keep layers [0..keep-coarse] frozen, edit ONLY the rest.
    # For "preserve 0-3", set keep-coarse=3.
    ap.add_argument('--keep-coarse', type=int, default=3)

    # still used: shrink towards w_avg during the walk, but applied per edited layer
    ap.add_argument('--style-shrink', type=float, default=0.0025)

    ap.add_argument('--preserve', nargs='*', default=[
        'gender', 'race_african_svm', 'race_asian_svm', 'race_caucasian_svm', 'race_indian_svm'
    ])
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    out_panels_norm = os.path.normpath(args.out_panels_root)
    if '/generators-with-stylegan2/datasets/' in out_panels_norm:
        raise SystemExit(f'--out-panels-root must be under edited/, not datasets/: {out_panels_norm}')

    synth, w_avg = load_stylegan2_tf1(args.network)

    # Load preserve normals in WS space
    U_ws = load_preserve_normals_ws(args.directions_root, args.preserve)  # (m,18,512) or (0,18,512)
    if U_ws.shape[0] == 0:
        print('[info] No preserve normals found; edits will be unconstrained.')
    else:
        print(f'[info] loaded {U_ws.shape[0]} preserve normals (WS)', flush=True)

    kc = max(0, min(args.keep_coarse, 17))  # freeze layers 0..kc
    tail_layers = 18 - (kc + 1)
    D = tail_layers * 512

    # Build projector ONLY in tail space (layers kc+1..17)
    if U_ws.shape[0] == 0:
        Pperp = lambda v: v
    else:
        cols = []
        for i in range(U_ws.shape[0]):
            u_tail = U_ws[i, kc+1:, :].reshape(-1).astype(np.float32)  # (D,)
            nrm = np.linalg.norm(u_tail) + 1e-9
            if nrm < 1e-8:
                continue
            u_tail /= nrm
            cols.append(u_tail)
        if not cols:
            print('[info] Preserve normals have ~0 energy in edited layers; edits unconstrained in tail.')
            Pperp = lambda v: v
        else:
            U_flat = np.stack(cols, axis=1).astype(np.float32)  # (D,m2)
            Pperp = projector_from_U_flat(U_flat)

    seed_log = {}

    lat_paths = sorted(glob.glob(os.path.join(args.latents_root, '**', '*.npy'), recursive=True))
    if not lat_paths:
        print(f'No latents found under {args.latents_root}')
        return

    step_size = args.delta / float(args.steps)

    for p in lat_paths:
        w0 = np.load(p).reshape(-1).astype(np.float32)
        if w0.shape[0] != 512:
            print(f'[skip] not 512-D: {p}')
            continue

        rel = os.path.relpath(p, args.latents_root)
        rel_stem = os.path.splitext(rel)[0]
        rel_dir  = os.path.dirname(rel_stem)
        base     = os.path.basename(rel_stem)

        # originals / recon
        img_orig = None
        op = find_image(args.orig_root, rel_stem)
        if op:
            img_orig = np.array(PIL.Image.open(op).convert('RGB'))

        ws_orig = tile_w_to_ws(w0)

        rp = find_image(args.recon_root, rel_stem)
        if rp:
            img_recon = np.array(PIL.Image.open(rp).convert('RGB'))
        else:
            img_recon = synth(ws_orig)

        cand_imgs = []
        seeds_k = []

        for k in range(args.num_cands):
            seed_k = det_seed_for(rel_stem, k, args.seed)
            seeds_k.append(int(seed_k))
            rng_k = np.random.RandomState(seed_k)

            # Random direction ONLY in tail layers
            v_tail = rng_k.randn(D).astype(np.float32)
            d_tail = Pperp(v_tail)
            d_tail /= (np.linalg.norm(d_tail) + 1e-9)
            d_tail = d_tail.reshape(tail_layers, 512).astype(np.float32)

            ws = ws_orig.copy()

            for _ in range(args.steps):
                ws[kc+1:, :] = ws[kc+1:, :] + step_size * d_tail

                # shrink towards w_avg for edited layers only
                if args.style_shrink > 0 and w_avg is not None:
                    ws[kc+1:, :] = w_avg[None, :] + (1.0 - args.style_shrink) * (ws[kc+1:, :] - w_avg[None, :])

            # IMPORTANT: layers 0..kc are preserved exactly (never touched)
            img_k = synth(ws)
            cand_imgs.append(img_k)

            out_img = os.path.join(args.out_root, f'c{k+1}', rel_dir, base + '.png')
            os.makedirs(os.path.dirname(out_img), exist_ok=True)
            PIL.Image.fromarray(img_k).save(out_img)

        seed_log[rel] = seeds_k

        left = img_orig if img_orig is not None else img_recon
        row = [left, img_recon] + cand_imgs
        out_panel = os.path.join(args.out_panels_root, rel_dir, base + '.png')
        save_panel_row(row, out_panel, target_h=256)
        print('PANEL:', out_panel, flush=True)

    seeds_dir = os.path.join(args.datasets_root, 'panel_seeds')
    os.makedirs(seeds_dir, exist_ok=True)
    seeds_path = os.path.join(seeds_dir, f'delta-{int(args.delta)}_svm_tail_seeds.json')
    with open(seeds_path, 'w') as f:
        json.dump(seed_log, f, indent=2)
    print('SEEDS:', seeds_path, flush=True)

if __name__ == '__main__':
    main()
