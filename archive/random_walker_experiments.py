"""
Archived Random Walker Segmentation Experiments (Task 2 Exploration).

These graph-based Random Walker variants were explored as intermediate classical
experiments on the 128 Dev split and archived in favor of focusing on the two
primary color-space approaches (HSV + CIE LAB) and egg boundary refinement.

Archived Variants:
1. segment_egg_rw_baseline          : Geometric center/border seeds on grayscale (beta=130)
2. segment_egg_rw_refined           : LAB-salience + distance-transform seeds + shape filter
3. segment_egg_lab_plus_rw          : Controlled raw LAB seeds (FG=1, BG=2, Unknown=0)
4. segment_egg_lab_shape_seeds_rw   : Shape-guided LAB seeds on 1-ch grayscale RW
5. segment_egg_shape_seeds_lab_aware_rw : Shape-guided seeds on 3-ch CIE LAB RW
"""

import inspect
import cv2
import numpy as np
from skimage.segmentation import random_walker


def _score_egg_seed_contour(cnt, rw_size):
    total_px = float(rw_size * rw_size)
    area = cv2.contourArea(cnt)
    area_frac = area / total_px
    if area_frac < 0.015 or area_frac > 0.92:
        return 0.0
    perim = cv2.arcLength(cnt, True)
    if perim == 0 or area < 25:
        return 0.0
    circularity = min(1.0, (4.0 * np.pi * (area / (perim ** 2))) / 0.75)
    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    solidity = float(area) / hull_area if hull_area > 0 else 0.0
    if len(cnt) >= 5:
        (_, _), (ax_a, ax_b), _ = cv2.fitEllipse(cnt)
        mn, mx = min(ax_a, ax_b), max(ax_a, ax_b)
        ar = (mx / mn) if mn > 0 else 99.0
    else:
        _, (w_b, h_b), _ = cv2.minAreaRect(cnt)
        mn, mx = min(w_b, h_b), max(w_b, h_b)
        ar = (mx / mn) if mn > 0 else 99.0
    if ar < 0.8 or ar > 2.8:
        return 0.0
    M = cv2.moments(cnt)
    cx, cy = (M["m10"] / M["m00"], M["m01"] / M["m00"]) if M["m00"] > 0 else (rw_size / 2.0, rw_size / 2.0)
    c_dist = np.sqrt(((cx - rw_size / 2.0) ** 2 + (cy - rw_size / 2.0) ** 2)) / np.sqrt(2.0 * ((rw_size / 2.0) ** 2))
    centrality = max(0.1, 1.0 - 0.5 * c_dist)
    return float((solidity ** 2.0) * circularity * (1.0 / (1.0 + abs(ar - 1.35))) * centrality * min(1.0, area_frac / 0.10))


def segment_egg_rw_baseline(image_rgb, rw_size=160, beta=130):
    h_orig, w_orig = image_rgb.shape[:2]
    gray = cv2.cvtColor(cv2.GaussianBlur(image_rgb, (5, 5), 0), cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (rw_size, rw_size), interpolation=cv2.INTER_AREA).astype(np.float64) / 255.0

    markers = np.zeros((rw_size, rw_size), dtype=np.int32)
    margin = max(2, int(0.05 * rw_size))
    markers[:margin, :] = markers[-margin:, :] = markers[:, :margin] = markers[:, -margin:] = 1
    yy, xx = np.ogrid[:rw_size, :rw_size]
    cy, cx = rw_size // 2, rw_size // 2
    markers[((yy - cy) ** 2 + (xx - cx) ** 2) <= (int(0.08 * rw_size) ** 2)] = 2

    labels = random_walker(small, markers, beta=beta, mode="bf")
    mask_full = cv2.resize((labels == 2).astype(np.uint8) * 255, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
    return mask_full, markers


def segment_egg_lab_plus_rw(image_bgr, rw_size=160, beta=130):
    h_orig, w_orig = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    blurred_bgr = cv2.GaussianBlur(image_bgr, (5, 5), 0)
    lab = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    dC = np.sqrt((a - 128.0) ** 2 + (b - 128.0) ** 2)

    lab_mask_full = np.where((L >= 115.0) & (dC <= 14.0), 255, 0).astype(np.uint8)
    lab_small = cv2.resize(lab_mask_full, (rw_size, rw_size), interpolation=cv2.INTER_NEAREST)

    fg_seeds = cv2.erode(lab_small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    if not np.any(fg_seeds):
        fg_seeds[rw_size // 2, rw_size // 2] = True
    dilated_lab = cv2.dilate(lab_small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
    bg_seeds = (~dilated_lab) & (~fg_seeds)
    if not np.any(bg_seeds):
        bg_seeds[0, 0] = True
        fg_seeds[0, 0] = False

    markers = np.zeros((rw_size, rw_size), dtype=np.int32)
    markers[fg_seeds] = 1
    markers[bg_seeds] = 2

    gray = cv2.cvtColor(cv2.GaussianBlur(image_rgb, (5, 5), 0), cv2.COLOR_RGB2GRAY)
    small_gray = cv2.resize(gray, (rw_size, rw_size), interpolation=cv2.INTER_AREA).astype(np.float64) / 255.0
    labels = random_walker(small_gray, markers, beta=beta, mode="bf")
    return cv2.resize((labels == 1).astype(np.uint8) * 255, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST), markers


def segment_egg_shape_seeds_lab_aware_rw(image_bgr, rw_size=160, beta=130):
    h_orig, w_orig = image_bgr.shape[:2]
    blurred_bgr = cv2.GaussianBlur(image_bgr, (5, 5), 0)
    lab_u8 = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2LAB)
    lab = lab_u8.astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    dC = np.sqrt((a - 128.0) ** 2 + (b - 128.0) ** 2)

    lab_small = cv2.resize(np.where((L >= 115.0) & (dC <= 14.0), 255, 0).astype(np.uint8), (rw_size, rw_size), interpolation=cv2.INTER_NEAREST)
    seed_cand = cv2.morphologyEx(lab_small, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(seed_cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_cnt = max(contours, key=lambda c: _score_egg_seed_contour(c, rw_size)) if contours else None

    sel = np.zeros((rw_size, rw_size), dtype=np.uint8)
    if best_cnt is not None and cv2.contourArea(best_cnt) > 25:
        cv2.drawContours(sel, [best_cnt], -1, 255, thickness=-1)

    fg_seeds = cv2.erode(sel, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    if not np.any(fg_seeds):
        fg_seeds[rw_size // 2, rw_size // 2] = True
    bg_seeds = (~(cv2.dilate(sel, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0)) & (~fg_seeds)
    if not np.any(bg_seeds):
        bg_seeds[0, 0] = True
        fg_seeds[0, 0] = False

    markers = np.zeros((rw_size, rw_size), dtype=np.int32)
    markers[fg_seeds] = 1
    markers[bg_seeds] = 2

    small_lab_norm = cv2.resize(lab_u8, (rw_size, rw_size), interpolation=cv2.INTER_AREA).astype(np.float64) / 255.0
    rw_params = inspect.signature(random_walker).parameters
    rw_kwargs = {"beta": beta, "mode": "bf"}
    if "channel_axis" in rw_params:
        rw_kwargs["channel_axis"] = -1
    else:
        rw_kwargs["multichannel"] = True

    labels = random_walker(small_lab_norm, markers, **rw_kwargs)
    return cv2.resize((labels == 1).astype(np.uint8) * 255, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST), markers
