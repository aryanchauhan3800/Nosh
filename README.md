# Nosh Technologies — CV Intern Assignment (Egg Segmentation & Multi-Egg Tracking)

**Author:** Aryan Chauhan  
**Dataset:** Roboflow Egg Dataset (`160` images)  
**Final Report:** [Nosh_CV_Intern_Report.pdf](./Nosh_CV_Intern_Report.pdf)  
**Task 4 Tracked Video (Primary Classical Output):** [`task4_classical_tracked.mp4` (Google Drive)](https://drive.google.com/file/d/1bDUh0NCuSuGdLVQSxKBPZO5zlah4obij/view?usp=sharing)  
**Task 4 Side-by-Side vs. SAM 2 Video:** [`task4_comparison_side_by_side.mp4` (Google Drive)](https://drive.google.com/file/d/16MmT55dKOqqTyvd3xYjTCPNoIWe9gJK-/view?usp=sharing)

---

## Key Results Summary

| Task | Scope / Evaluation Set | Key Method | Headline Result |
| :--- | :--- | :--- | :--- |
| **Task 1 (GT)** | All `160` dataset images | Pretrained SAM 2 (`sam2.1_hiera_large.pt`, 5-pt anchors + 95% cap + solidity) | `not_damaged_101`: `0.050 → 0.979` IoU (`0.995` vs. Grounded-SAM 2) |
| **Data Split** | `160` images → `141` scene clusters | Dihedral dHash + `8×8×8` RGB histogram clustering (`80:20`) | **`128` Dev / `32` Eval** (`0` shared scene clusters) |
| **Task 2 (Dev)** | Full `128` Dev (`View A` headline) | **Shape-First Step 4** (`1,911`-template 3D egg FFT + 6-cue verifier + `1.15×` Bounded GrabCut + `std_ab`/Canny guard) | **`0.4954 → 0.6461` Mean \| `0.8841` Median IoU** (`+0.1507` bootstrap `95% CI [+0.0934, +0.2094]`) |
| **Task 2 (Dev Clean)** | `121/128` clean solid-egg GT (`View B` secondary) | Same frozen **Shape-First Step 4** (`GT-only` exclusion rule) | **`0.5301 → 0.6999` Mean \| `0.8928` Median IoU** (`68/121 >= 0.85`) |
| **Task 3 (Eval)** | Strictly held-out `32` Eval (`1` touch after freeze) | Frozen **Shape-First Step 4** vs. SAM 2 GT | `0.4416` All-32 (`40.6% >= 0.85`) \| **`0.5096` Mean / `0.6754` Med** on Valid-GT (`29/32`, `48.3% >= 0.85`) |
| **Task 4 (Video)** | Spinning egg video [`Y4JyV94y2_A`](https://www.youtube.com/watch?v=Y4JyV94y2_A) (`360` sampled frames @ `8fps`) | Multi-scale aspect-preserving Shape Step 4 + ROI Bounded GrabCut + `cv2.KalmanFilter` + Hungarian Re-ID | **`0.9387` Mean \| `0.9724` Median IoU** vs. `SAM2VideoPredictor` (`334` paired detections, `0` title-slide false positives) |

---

## Repository Structure

```text
.
├── Nosh_CV_Intern_Report.pdf               # Full story-driven Tasks 1-4 technical PDF report
├── README.md                               # Setup, run instructions & results summary
├── kernel-metadata.json                    # Kaggle GPU kernel configuration
├── nosh-egg-segmentation-sam2.ipynb        # Main end-to-end Tasks 1-4 notebook (91 cells)
├── notebooks/
│   └── nosh-egg-segmentation-sam2.ipynb    # Synced notebook copy
├── scripts/
│   ├── create_leakage_free_split.py        # Leakage-free 4:1 scene-cluster Dev/Eval splitter
│   └── generate_notebook.py                # Deterministic generator for the complete 91-cell notebook
├── results/
│   └── dataset_splits_leakage_free.csv     # Saved 128 Dev / 32 Eval assignments (141 groups)
└── archive/
    └── random_walker_experiments.py        # Archived negative-result Random Walker trials
```

*(Large raw datasets in `data/`, Kaggle outputs/videos in `kaggle_output/`, model weights, and virtual environments are excluded via `.gitignore`.)*

---

## Setup & Reproduction Instructions

### 1. Environment Setup (Local Scripts / Verification)

```bash
git clone <YOUR_PUBLIC_GITHUB_REPO_URL>
cd Nosh-Assinment

python3 -m venv .venv
source .venv/bin/activate
pip install numpy pillow opencv-python-headless scipy matplotlib tqdm torch torchvision yt-dlp imageio-ffmpeg
```

### 2. Regenerate the Leakage-Free Split & Notebook

To reproduce the `128 Dev / 32 Eval` split (with images placed under `data/{train,valid,test}` and Task 1 masks in `kaggle_output/sam2_results/masks`):

```bash
python scripts/create_leakage_free_split.py
python scripts/generate_notebook.py
```

### 3. Run Experiments End-to-End (Recommended: Kaggle / Colab T4 GPU)

1. Upload `nosh-egg-segmentation-sam2.ipynb` to **Kaggle** (or run via Kaggle CLI after setting `dataset_sources` in `kernel-metadata.json` to your Roboflow egg dataset + optional Task 4 video cache).
2. Enable **GPU (T4/P100)** and **Internet** in the Kaggle sidebar.
3. Run all cells (`Sections 1–33`):
   * **Sections 1–12 (Task 1):** Installs `segment-anything-2` (`--no-deps`), downloads `sam2.1_hiera_large.pt`, runs SAM 2 across all `160` images, and compares against Grounded-SAM 2.
   * **Sections 13–26 (Color/Edge Ablations & Diagnosis):** Generates the leakage-free split (`128` Dev / `32` Eval), benchmarks HSV, CIE LAB, CLAHE, Canny, and GrabCut variants, documents `Sec 26` regression, and diagnoses `CandRec = 0.000` on white-on-white eggs.
   * **Sections 27–30 (Shape-First Step 1–4 + Freeze):** Runs 1,911-template 3D egg FFT search, 6-cue verification, Bounded GrabCut, OpenCV `std_ab`/Canny reranking, `10,000`-resample paired bootstrap CIs, Step 4 `26 NO_MATCH` audit, frozen hyperparameter inventory, and `numpy.fft.rfft2` numerical parity verification (`max |diff| = 5.34e-05`).
   * **Section 31 (Task 3 Eval):** Evaluates frozen pipelines once on the `32` held-out Eval images and saves metrics/overlays to `task3_eval_results/`.
   * **Section 32 (Task 4 Tracking):** Downloads `https://www.youtube.com/watch?v=Y4JyV94y2_A` via `yt-dlp`, executes multi-egg Shape-First Step 4 + `cv2.KalmanFilter` + Hungarian tracking benchmarked against `SAM2VideoPredictor`, and writes `task4_outputs/task4_classical_tracked.mp4` and `task4_outputs/task4_comparison_side_by_side.mp4`.

---

## AI Tools Disclosure

AI coding assistants (Claude and Gemini/Antigravity) were used for notebook cell scaffolding, visualization boilerplate (contact sheets, boundary error overlays, HTML-to-PDF layout), FFT batch vectorization refactoring, and statistical test formatting (`bootstrap CI` / AST checks). All experimental hypotheses, failure diagnoses (such as identifying `CandRec = 0.000` behind the pivot from color thresholding to a 3D egg silhouette dictionary, `1.15×` Bounded GrabCut envelopes, Task 1 GT mask polarity/quality audits, and Task 4 multi-scale tabletop tiling + tracking tradeoffs) were designed, verified on Kaggle outputs, and iteratively debugged directly.
# Nosh
