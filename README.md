# Nosh Technologies - Computer Vision Intern Assignment

This repository contains the complete implementation and evaluation for the **Nosh Technologies Computer Vision Assignment**.

## Project Objectives

1. **Task 1 - Segmentation using Pretrained Model (SAM 2)**:
   - Identify and segment egg(s) across all images in the dataset using Meta's state-of-the-art **Segment Anything Model 2 (SAM 2)**.
   - Generate high-quality binary masks and overlay visualizations.
2. **Task 2 - Segmentation using Classical Image Processing**:
   - Split dataset into **Development** (80%) and **Evaluation** (20%) splits with strict isolation to avoid data leakage.
   - Develop a classical computer vision pipeline (color space transformation, adaptive thresholding, morphological filtering, ellipse fitting/contour analysis) to segment eggs.
   - Maintain an experiment log documenting parameter tuning, trials, and discarded variations.
3. **Task 3 - Evaluation and Analysis**:
   - Treat Task 1 SAM 2 segmentations as Ground Truth.
   - Compute quantitative metrics: **Dice / F1-Score**, **IoU (Jaccard Index)**, **Precision**, and **Recall**.
   - Conduct qualitative error analysis highlighting edge cases, specular highlights, background confusion, and potential improvements.
4. **Task 4 - Video Tracking**:
   - Track individual eggs across video frames from the assigned spinning egg experiment video using SAM 2 Video Predictor.

---

## Dataset
- Roboflow Dataset: 160 images (640x640) of eggs in hand/surfaces.
- Kaggle Dataset: `aryan3800/roboflowv3` (Private Dataset).

---

## Project Structure

```
├── README.md                           <- Project overview & documentation
├── .gitignore                          <- Git ignore rules
├── kernel-metadata.json                <- Kaggle CLI kernel configuration
├── notebooks/
│   └── nosh-egg-segmentation-sam2.ipynb <- Kaggle GPU Notebook with SAM 2 implementation
├── scripts/
│   ├── dev_eval_split.py               <- Script to generate leak-free dev/eval splits
│   └── classical_segmentation.py       <- Classical image processing baseline pipeline
└── results/                            <- Output metrics, visual comparisons, and masks
```

---

## Running on Kaggle

The notebook is configured to run on Kaggle with GPU acceleration (`enable_gpu: true`) and internet access enabled (`enable_internet: true`).

1. Push or update via Kaggle CLI:
   ```bash
   kaggle kernels push -p .
   ```
2. Monitor run status:
   ```bash
   kaggle kernels status aryan3800/nosh-egg-segmentation-sam2
   ```
3. View on Kaggle:
   `https://www.kaggle.com/code/aryan3800/nosh-egg-segmentation-sam2`
