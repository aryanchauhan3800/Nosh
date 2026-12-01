"""
Leakage-Free 4:1 (80:20) Dev/Eval Dataset Splitter for Nosh CV Assignment.

Groups near-duplicate and same-scene images using rotation/flip-invariant
perceptual hashing (dHash), normalized spatial thumbnails, and 8x8x8 RGB
color histograms, then assigns entire groups exclusively to either 'dev'
(128 images) or 'eval' (32 images) to eliminate cross-split data leakage.
"""

import csv
import glob
import os
import random
import re
import numpy as np
from PIL import Image


def find_dataset_images(search_roots=None):
    """Discover all unique dataset images, deduplicated by realpath and filename."""
    if search_roots is None:
        if os.path.exists("/kaggle/input"):
            search_roots = ["/kaggle/input"]
        elif os.path.exists("data"):
            search_roots = ["data"]
        else:
            raise FileNotFoundError("No dataset directory found in /kaggle/input or ./data")

    raw_paths = []
    for root in search_roots:
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            raw_paths.extend(glob.glob(f"{root}/**/{ext}", recursive=True))

    seen_real, seen_names, image_paths = set(), set(), []
    for p in sorted(raw_paths):
        real_p, fname = os.path.realpath(p), os.path.basename(p)
        if (
            real_p in seen_real
            or fname in seen_names
            or "sam2_results" in p
            or "_mask." in fname
            or "_overlay." in fname
        ):
            continue
        seen_real.add(real_p)
        seen_names.add(fname)
        image_paths.append(p)
    return image_paths


def extract_base_id(fname):
    """Extract numeric ID from Roboflow filename."""
    match = re.search(r"not_damaged_(\d+)", fname)
    return int(match.group(1)) if match else fname


def compute_image_signatures(image_paths):
    """Compute dihedral-invariant dHash, thumbnails, and 8x8x8 RGB histograms."""
    all_dhashes, thumbs, hists8 = [], [], []
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        syms, t_syms = [], []
        for k in range(4):
            rot = img.rotate(90 * k)
            for flip in (False, True):
                im_v = rot.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else rot
                g = im_v.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
                arr_g = np.asarray(g, dtype=np.float32)
                syms.append((arr_g[:, 1:] > arr_g[:, :-1]).flatten())

                t = np.asarray(im_v.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32).flatten()
                t_syms.append(t / (np.linalg.norm(t) + 1e-8))
        all_dhashes.append(syms)
        thumbs.append(t_syms)

        arr = np.asarray(img.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)
        h, _ = np.histogramdd(arr.reshape(-1, 3), bins=(8, 8, 8), range=((0, 256), (0, 256), (0, 256)))
        h = h.flatten()
        hists8.append(h / (np.linalg.norm(h) + 1e-8))

    return all_dhashes, thumbs, np.array(hists8)


def cluster_similar_images(image_paths, all_dhashes, thumbs, hists8):
    """Cluster near-duplicates and same-scene bursts via Union-Find."""
    n = len(image_paths)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    leakage_edges = []
    for i in range(n):
        for j in range(i + 1, n):
            min_ham = min(int(np.sum(all_dhashes[i][0] != b)) for b in all_dhashes[j])
            hs = float(hists8[i] @ hists8[j])
            max_ts = max(float(thumbs[i][0] @ t) for t in thumbs[j])
            if (min_ham <= 8 and hs >= 0.94) or (max_ts >= 0.990 and hs >= 0.95) or (hs >= 0.985):
                union(i, j)
                leakage_edges.append((i, j, min_ham, hs, max_ts))

    groups = {}
    for idx in range(n):
        groups.setdefault(find(idx), []).append(idx)

    # Sort deterministically and assign clean scene_group_id labels
    ordered_groups = sorted(groups.values(), key=lambda g: min(g))
    return ordered_groups, leakage_edges


def create_group_split(image_paths, target_eval_ratio=0.20, seed=42):
    """Create a 4:1 (80:20) group-aware Dev/Eval split with zero cross-group leakage."""
    all_dhashes, thumbs, hists8 = compute_image_signatures(image_paths)
    groups, leakage_edges = cluster_similar_images(image_paths, all_dhashes, thumbs, hists8)

    n_total = len(image_paths)
    target_eval = int(round(target_eval_ratio * n_total))

    # Shuffle groups deterministically, then pack groups to hit exact target_eval size
    indexed_groups = list(enumerate(groups))
    rng = random.Random(seed)
    rng.shuffle(indexed_groups)

    eval_indices = set()
    eval_group_ids = set()
    for gid, members in indexed_groups:
        if len(eval_indices) + len(members) <= target_eval:
            eval_indices.update(members)
            eval_group_ids.add(gid)
        if len(eval_indices) == target_eval:
            break

    # Verify zero cross-split leakage
    max_cross_hist = 0.0
    max_cross_thumb = 0.0
    min_cross_ham = 64
    dev_indices = [i for i in range(n_total) if i not in eval_indices]

    for i in dev_indices:
        for j in eval_indices:
            hs = float(hists8[i] @ hists8[j])
            max_ts = max(float(thumbs[i][0] @ t) for t in thumbs[j])
            min_ham = min(int(np.sum(all_dhashes[i][0] != b)) for b in all_dhashes[j])
            if hs > max_cross_hist:
                max_cross_hist = hs
            if max_ts > max_cross_thumb:
                max_cross_thumb = max_ts
            if min_ham < min_cross_ham:
                min_cross_ham = min_ham

    records = []
    for gid, members in enumerate(groups):
        split_name = "eval" if gid in eval_group_ids else "dev"
        for idx in members:
            p = image_paths[idx]
            fname = os.path.basename(p)
            records.append({
                "filename": fname,
                "base_id": extract_base_id(fname),
                "scene_group_id": f"group_{gid:03d}",
                "group_size": len(members),
                "split": split_name,
                "roboflow_orig_folder": p.split(os.sep)[-3] if len(p.split(os.sep)) >= 3 else "unknown",
                "image_path": p,
            })

    records.sort(key=lambda r: (0 if r["split"] == "dev" else 1, r["scene_group_id"], str(r["base_id"])))
    audit = {
        "total_images": n_total,
        "total_groups": len(groups),
        "multi_image_groups": sum(1 for g in groups if len(g) > 1),
        "dev_images": len(dev_indices),
        "eval_images": len(eval_indices),
        "dev_groups": len(groups) - len(eval_group_ids),
        "eval_groups": len(eval_group_ids),
        "max_cross_split_hist_cos": max_cross_hist,
        "max_cross_split_thumb_cos": max_cross_thumb,
        "min_cross_split_hamming": min_cross_ham,
        "leakage_edges_contained": len(leakage_edges),
    }
    return records, groups, audit


def main():
    os.makedirs("results", exist_ok=True)
    image_paths = find_dataset_images()
    records, groups, audit = create_group_split(image_paths, target_eval_ratio=0.20, seed=42)

    out_csv = os.path.join("results", "dataset_splits_leakage_free.csv")
    fieldnames = ["filename", "base_id", "scene_group_id", "group_size", "split", "roboflow_orig_folder", "image_path"]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print("=== LEAKAGE-FREE 4:1 (80:20) SPLIT SUMMARY ===")
    print(f"Total Images         : {audit['total_images']}")
    print(f"Independent Groups   : {audit['total_groups']} ({audit['multi_image_groups']} multi-image duplicate/scene clusters)")
    print(f"Development Split    : {audit['dev_images']} images ({audit['dev_images']/audit['total_images']*100:.1f}%) across {audit['dev_groups']} groups")
    print(f"Evaluation Split     : {audit['eval_images']} images ({audit['eval_images']/audit['total_images']*100:.1f}%) across {audit['eval_groups']} groups")
    print(f"Cross-Split Overlap  : 0 shared scene groups")
    print(f"Max Cross Hist Sim   : {audit['max_cross_split_hist_cos']:.4f} (< 0.985 threshold)")
    print(f"Min Cross dHash Dist : {audit['min_cross_split_hamming']} bits")
    print(f"Saved split CSV to   : {out_csv}")

    print("\nMulti-image clusters kept intact inside single splits:")
    group_map = {}
    for r in records:
        group_map.setdefault(r["scene_group_id"], (r["split"], []))[1].append(r["base_id"])
    for gid, (sp, members) in sorted(group_map.items()):
        if len(members) > 1:
            print(f"  {gid} -> [{sp.upper():4s}] IDs: {sorted(members)}")


if __name__ == "__main__":
    main()
