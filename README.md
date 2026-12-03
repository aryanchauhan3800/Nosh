# Nosh Technologies — CV Intern Assignment (Egg Segmentation & Multi-Egg Tracking)

**Author:** Aryan Chauhan  
**GitHub Repository:** https://github.com/aryanchauhan3800/Nosh  
**Final Technical Report (PDF in Repo):** [`Nosh_CV_Intern_Report.pdf`](./Nosh_CV_Intern_Report.pdf) *(14 pages — full Task 1–4 narrative, complete Task 2 experiment log with parameters/decisions, Kaggle qualitative figures, failure analysis, and Drive links)*  
**Task 4 Tracked Video (Primary Classical Output, Google Drive):** [`task4_classical_tracked.mp4`](https://drive.google.com/file/d/1bDUh0NCuSuGdLVQSxKBPZO5zlah4obij/view?usp=sharing)  
**Task 4 Side-by-Side vs. SAM 2 Video (Google Drive):** [`task4_comparison_side_by_side.mp4`](https://drive.google.com/file/d/16MmT55dKOqqTyvd3xYjTCPNoIWe9gJK-/view?usp=sharing)

> **Bottom line:** The classical shape-first method reaches **0.51 mean IoU (0.68 median)** against SAM 2 masks on the held-out Eval set after removing 3 images with faulty SAM 2 masks (**0.44 mean** on all 32). It works best on isolated eggs and fails mainly on occlusion, multi-egg scenes and candidate-selection errors. It is a deterministic, training-free method and does not match SAM 2.

| Split | Images | Mean IoU | Median IoU | IoU >= 0.85 |
| :--- | ---: | ---: | ---: | ---: |
| **Eval, all (held-out, run once)** | 32 | **0.4416** | 0.1169 | 40.6% |
| **Eval, valid-GT subset** | 29 | **0.5096** | **0.6754** | **48.3%** |
| Dev (used for tuning) | 128 | 0.6461 | 0.8841 | 68/128 (53.1%) |

<sub>*Valid-GT removes 3 Eval images whose SAM 2 mask is a non-egg fragment. Exclusion rules (`area < 2.2%` or `solidity < 0.72`) were defined on Dev before Eval was run. Dev numbers are optimistic because thresholds were tuned on them.*</sub>

---

## End-to-End Summary (Tasks 1–4)

| Task | Scope / Evaluation Set | Approach & Iteration Highlight | Verified Result |
| :--- | :--- | :--- | :--- |
| **Task 1 (GT)** | All `160` images | Pretrained SAM 2 (`sam2.1_hiera_large.pt`): iterated single-point (`0.050` IoU) -> 5-pt anchors + `95%` cap + solidity refinement | `not_damaged_101`: `0.050 -> 0.979` IoU (`0.980–0.995` vs. Grounded-SAM 2); audited `13/128` inverted Dev masks |
| **Data Split** | `160` -> `141` scene groups | Dihedral dHash + `8x8x8` RGB histogram clustering (`4:1` split via `scripts/create_leakage_free_split.py`) | **`128` Dev / `32` Eval** (`0` shared scene clusters) |
| **Task 2 (Dev)** | `128` Dev (`View A`) / `121` Clean (`View B`) | Tested HSV -> Dual-HSV -> CIE LAB -> CLAHE+Otsu -> Random Walker -> HSV+LAB+GrabCut -> Canny/CLAHE -> Seed Cleaning -> diagnosed `CandRec=0.000` -> pivoted to **Shape-First Step 4** (`1,911`-template 3D egg FFT + 6-cue verifier + `1.15x` Bounded GrabCut + `std_ab`/Canny guard) | **`0.4954 -> 0.6461` Mean \| `0.8841` Median IoU** (`+0.1507` bootstrap `95% CI [+0.0934, +0.2094]`); **`0.6999 / 0.8928`** on `121/128` Clean GT; `np.fft.rfft2` parity `5.34e-05` |
| **Task 3 (Eval)** | Held-out `32` Eval (`1` shot after freeze) | Frozen 32-parameter **Shape-First Step 4** vs. SAM 2 GT | `0.4416` All-32 (`40.6% >= 0.85`) \| **`0.5096` Mean / `0.6754` Med** Valid-GT (`29/32`, `48.3% >= 0.85`, `BF1=0.4017`) |
| **Task 4 (Video)** | Spinning egg video [`Y4JyV94y2_A`](https://www.youtube.com/watch?v=Y4JyV94y2_A) (`360` frames @ `8.0fps`) | Multi-scale aspect-preserving tiles + tabletop ovoid gates (`0` slide FPs) + ROI `1.15x` Bounded GrabCut + `cv2.KalmanFilter` + Hungarian Re-ID | **`0.9387` Mean \| `0.9724` Median IoU** vs. `SAM2VideoPredictor` (`341` tracked rows, `334` paired matches) |

> See [`Nosh_CV_Intern_Report.pdf`](./Nosh_CV_Intern_Report.pdf) Sections `3.1–3.5` for the complete trial-by-trial Task 2 decision log (`Trials A–I`, archived `Random Walker`, `Sections 20–26` forensic audits, and `Shape Steps 1–4`), parameters, negative results, paired bootstrap CIs, and `26 NO_MATCH` audit.

---

## Repository Structure

```text
.
├── Nosh_CV_Intern_Report.pdf               # Complete 14-page Tasks 1-4 PDF report (links + figures + full experiment log)
├── README.md                               # Repo guide, results summary, setup & reproduction instructions
├── requirements.txt                        # Python dependencies for local scripts & classical inference
├── kernel-metadata.json                    # Kaggle GPU kernel config pointing to root nosh-egg-segmentation-sam2.ipynb
├── nosh-egg-segmentation-sam2.ipynb        # Main end-to-end Tasks 1-4 notebook (91 cells, Kaggle entry point)
├── notebooks/
│   └── nosh-egg-segmentation-sam2.ipynb    # Synced notebook copy (generated deterministically alongside root .ipynb)
├── scripts/
│   ├── create_leakage_free_split.py        # Leakage-free 4:1 scene-cluster Dev/Eval splitter (outputs results CSV)
│   └── generate_notebook.py                # Deterministic generator keeping both .ipynb files identical
├── results/
│   ├── dataset_splits_leakage_free.csv     # Saved 128 Dev / 32 Eval assignments across 141 scene clusters
│   ├── task3_eval_metrics.csv              # Held-out Task 3 Eval per-image metrics across all 32 Eval images
│   └── task4_tracking_metrics.csv          # Task 4 per-frame & per-egg tracking metrics + IoU vs. SAM2VideoPredictor
└── archive/
    └── random_walker_experiments.py        # Archived negative-result Random Walker exploration (5 variants)
```

*(Raw dataset images in `data/`, full image mask dumps/videos in `kaggle_output/`, model checkpoints `.pt`, and Python virtual environments are excluded via `.gitignore`.)*

---

## Setup & Reproduction Instructions

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/aryanchauhan3800/Nosh.git
cd Nosh

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Prepare Dataset & Regenerate Split / Notebook (Optional Local Step)

1. Download the Roboflow Egg Dataset (`160` images) referenced in the assignment prompt and place the extracted `train/`, `valid/`, and `test/` folders under `./data/`.
2. Run the deterministic split & notebook build scripts (already committed in `results/dataset_splits_leakage_free.csv` and `nosh-egg-segmentation-sam2.ipynb`):

```bash
python scripts/create_leakage_free_split.py
python scripts/generate_notebook.py
```

*(To check the deterministic pure-NumPy/OpenCV implementation outside Kaggle, Section 30 inside the notebook defines `run_shape_first_step4_numpy`, verified at `max |diff| = 5.34e-05` vs. PyTorch FFT.)*

### 3. Run All Experiments End-to-End (Recommended: Kaggle / Colab T4 GPU)

1. Upload [`nosh-egg-segmentation-sam2.ipynb`](./nosh-egg-segmentation-sam2.ipynb) to **Kaggle** (or use `kernel-metadata.json` with Kaggle CLI after setting `dataset_sources` to your Roboflow egg dataset + optional Task 4 video cache).
2. Enable **GPU (T4 / P100)** and **Internet** in the Kaggle sidebar.
3. Run all cells (`Sections 1–33`):
   * **Sections 1–11 (Task 1):** Installs `segment-anything-2` (`--no-deps`), downloads `sam2.1_hiera_large.pt`, iterates from Trial 1 -> Trial 3 across all `160` images, and compares against Grounded-SAM 2.
   * **Sections 12–26 (Data Split, Color/Edge Ablations & Audits):** Generates the leakage-free `128 Dev / 32 Eval` split, runs Trials A–I (`HSV`, `CIE LAB`, `CLAHE`, `Otsu`, `Canny`, `GrabCut`), links archived `Random Walker`, logs `Sec 20–25` trimap/polarity discovery (`13/128` inverted SAM 2 masks), and diagnoses `CandRec = 0.000` in `Sec 26`.
   * **Sections 27–30 (Shape-First Steps 1–4 & Pre-Eval Freeze):** Runs the `1,911`-template 3D egg FFT search, 6-cue verification, `1.15x` Bounded GrabCut, OpenCV `std_ab`/Canny reranking, `10,000`-resample paired bootstrap CIs, Step 4 `26 NO_MATCH` audit, `32`-parameter freeze, and `numpy.fft.rfft2` parity check.
   * **Section 31 (Task 3 Held-Out Eval):** Runs the frozen pipeline once on all `32` held-out Eval images and exports metrics/overlays (`results/task3_eval_metrics.csv`).
   * **Section 32 (Task 4 Multi-Egg Tracking):** Fetches `https://www.youtube.com/watch?v=Y4JyV94y2_A` via `yt-dlp`, executes multi-scale Shape Step 4 + ROI Bounded GrabCut + `cv2.KalmanFilter` + Hungarian tracking benchmarked against `SAM2VideoPredictor`, and writes `task4_classical_tracked.mp4`, `task4_comparison_side_by_side.mp4`, and `task4_tracking_metrics.csv`.

---

## AI Tools Disclosure

AI coding assistants (Claude and Gemini/Antigravity) were used to accelerate notebook generator boilerplate, matplotlib diagnostic contact sheets, batched FFT tensor vectorization, paired-bootstrap / AST verification scripts, and HTML-to-PDF report formatting. All experimental hypotheses, failure diagnoses (such as identifying `CandRec = 0.000` behind the pivot from color thresholding to a 3D egg silhouette dictionary, `1.15x` Bounded GrabCut envelopes, Task 1 GT mask polarity/quality audits, negative-result retention, and Task 4 multi-scale tabletop tiling + tracking tradeoffs) were conceived, validated on Kaggle outputs, and iteratively debugged directly.
