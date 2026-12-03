# 🧠 NEUROSCAN AI — Clinical Brain Tumor MRI Classification & 3D Volumetric Segmentation

[![Live Workstation](https://img.shields.io/badge/Live_UI-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://neuroscan-ai.vercel.app)
[![Backend API](https://img.shields.io/badge/Backend_API-Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://neuroscan-ai-backend-nsvg.onrender.com/api/status)
[![Repo History](https://img.shields.io/badge/📜_Full_Repo_History-docs/history-0969da?style=for-the-badge)](docs/history/REPO_HISTORY.md)
[![Accuracy](https://img.shields.io/badge/2D_Accuracy-94.67%25_(N%3D1,914)-32D583?style=for-the-badge)](#-patient-coverage-how-many-patients-were-tested-vs-not)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-1.3+-1B5E20?style=for-the-badge)](https://monai.io/)

**NEUROSCAN AI** is a dual-engine clinical AI radiology workstation combining **2D Multi-Center MRI Classification** (Calibrated ResNet-50 + Automated Otsu Skull-Stripping + Localized Grad-CAM) and **3D Volumetric Tumor Segmentation** (MONAI 3D U-Net + Multi-Planar RGBA Mask Overlays + Marching Cubes 3D Isosurface Meshes).

> **Interactive Quick Jump:**
> [🖼️ Visual Gallery (Overlays & Audit QC)](#%EF%B8%8F-visual-gallery-mask-overlays-audit-qc--benchmarks) ·
> [🚀 Live Deployments](#-live-deployments) ·
> [🧭 What, Where & How (Full Breakdown)](#-what-where--how-complete-engineering-breakdown) ·
> [🎨 How Overlays & Masks Are Generated](#-how-overlays--segmentation-masks-are-generated) ·
> [🧑‍⚕️ Patient Coverage (Done vs Not Done)](#-patient-coverage-how-many-patients-were-tested-vs-not) ·
> [📜 GitHub Repo History](#-github-repository-history) ·
> [🗂️ Repository Structure](#-repository-structure) ·
> [⚙️ Local Setup](#%EF%B8%8F-local-setup--api-endpoints)

---

## 🖼️ Visual Gallery: Mask Overlays, Audit QC & Benchmarks

> **Workflow Shown Below:** Raw 3D MRI $\longrightarrow$ **Segmentation Mask / Intracranial Brain Mask Generated** $\longrightarrow$ **Resulting Multi-Planar Overlays & Quantitative Validation**.  
> Every 3-plane comparison below is aligned side-by-side in strict anatomical order: **1. Coronal (Y) | 2. Sagittal (X) | 3. Horizontal / Axial (Z)**.

### 1. Stage 4C Audit Results — After 3D Mask Generation (`BraTS-GLI-00481-000`)
After running full-volume 3D U-Net sliding-window inference (`64×64×64`, 50% overlap), these multi-planar segmentation mask overlays were produced against expert ground truth (**1. Coronal | 2. Sagittal | 3. Horizontal / Axial**):

<p align="center">
  <img src="reports/audit/visual_qc_coronal.png" alt="1. Coronal Plane (Y)" width="32%" />
  <img src="reports/audit/visual_qc_sagittal.png" alt="2. Sagittal Plane (X)" width="32%" />
  <img src="reports/audit/visual_qc_axial.png" alt="3. Horizontal / Axial Plane (Z)" width="32%" />
</p>
<p align="center"><em>Left: 1. Coronal (Y) &nbsp;|&nbsp; Center: 2. Sagittal (X) &nbsp;|&nbsp; Right: 3. Horizontal / Axial (Z)</em></p>

**Full Multi-Planar Audit Montage (Stage 4C Summary View):**
<p align="center">
  <img src="reports/audit/visual_qc_montage.png" alt="Stage 4C Visual QC Montage" width="100%" />
</p>

---

### 2. Intracranial Brain-Mask Constraint — Resulting False-Positive Suppression
After generating and applying the 3D intracranial brain mask (`construct_intracranial_mask` + `apply_intracranial_mask`), extra-cranial false-positive voxels outside the skull boundary were eliminated (**1. Coronal | 2. Multi-View Comparison | 3. Horizontal / Axial**):

<p align="center">
  <img src="reports/figures/exp2_brain_mask_coronal_y148.png" alt="1. Coronal Mask Result (y=148)" width="32%" />
  <img src="reports/figures/exp2_brain_mask_multiview_comparison.png" alt="2. Multi-View Before vs. After Mask" width="32%" />
  <img src="reports/figures/exp2_brain_mask_axial_z91.png" alt="3. Horizontal / Axial Mask Result (z=91)" width="32%" />
</p>
<p align="center"><em>Left: 1. Coronal (y=148) &nbsp;|&nbsp; Center: 2. Multi-View Before vs. After Mask &nbsp;|&nbsp; Right: 3. Horizontal / Axial (z=91)</em></p>

**Milestone Visual QC Montage (Post-Masking Evaluation):**
<p align="center">
  <img src="reports/figures/milestone_visual_qc_montage.png" alt="Milestone Visual QC Montage" width="100%" />
</p>

---

### 3. Patient Case 001 (`BraTS-GLI-00000-000`) — Generated Mask Overlay Results

**A. Tumor-Positive Slices (1. Coronal `slice 151` | 2. Sagittal `slice 104` | 3. Horizontal / Axial `slice 74`):**
<p align="center">
  <img src="reports/figures/case_001_coronal_positive_slice_151.png" alt="1. Case 001 Coronal Positive" width="32%" />
  <img src="reports/figures/case_001_sagittal_positive_slice_104.png" alt="2. Case 001 Sagittal Positive" width="32%" />
  <img src="reports/figures/case_001_axial_positive_slice_74.png" alt="3. Case 001 Horizontal Axial Positive" width="32%" />
</p>

**B. Tumor-Negative Control Slices (1. Coronal `slice 84` | 2. Sagittal `slice 141` | 3. Horizontal / Axial `slice 104`):**
<p align="center">
  <img src="reports/figures/case_001_coronal_negative_slice_84.png" alt="1. Case 001 Coronal Negative" width="32%" />
  <img src="reports/figures/case_001_sagittal_negative_slice_141.png" alt="2. Case 001 Sagittal Negative" width="32%" />
  <img src="reports/figures/case_001_axial_negative_slice_104.png" alt="3. Case 001 Horizontal Axial Negative" width="32%" />
</p>

**C. Case 001 Diagnostic Horizontal / Axial Overlay (`z=74`):**
<p align="center">
  <img src="reports/figures/case_001_axial_diagnostic_z74.png" alt="Case 001 Diagnostic" width="70%" />
</p>

---

### 4. Patient Case 002 (`BraTS-GLI-00002-000`) — Generated Mask Overlay Results

**A. Tumor-Positive Slices (1. Coronal `slice 139` | 2. Sagittal `slice 94` | 3. Horizontal / Axial `slice 78`):**
<p align="center">
  <img src="reports/figures/case_002_coronal_positive_slice_139.png" alt="1. Case 002 Coronal Positive" width="32%" />
  <img src="reports/figures/case_002_sagittal_positive_slice_94.png" alt="2. Case 002 Sagittal Positive" width="32%" />
  <img src="reports/figures/case_002_axial_positive_slice_78.png" alt="3. Case 002 Horizontal Axial Positive" width="32%" />
</p>

**B. Tumor-Negative Control Slices (1. Coronal `slice 71` | 2. Sagittal `slice 156` | 3. Horizontal / Axial `slice 125`):**
<p align="center">
  <img src="reports/figures/case_002_coronal_negative_slice_71.png" alt="1. Case 002 Coronal Negative" width="32%" />
  <img src="reports/figures/case_002_sagittal_negative_slice_156.png" alt="2. Case 002 Sagittal Negative" width="32%" />
  <img src="reports/figures/case_002_axial_negative_slice_125.png" alt="3. Case 002 Horizontal Axial Negative" width="32%" />
</p>

**C. Case 002 Diagnostic Horizontal / Axial Overlay (`z=78`):**
<p align="center">
  <img src="reports/figures/case_002_axial_diagnostic_z78.png" alt="Case 002 Diagnostic" width="70%" />
</p>

---

### 5. 2D Multi-Center Classification Results — After Otsu Skull-Stripping Masking ($N = 1,914$ Scans)
After applying Automated Otsu Skull-Stripping (`SkullStripper.strip_and_crop`) to remove skull borders, ResNet-50 + Domain Adaptation + Temperature Scaling achieved these verified benchmark matrices:

<p align="center">
  <img src="results/consolidated_joint_benchmark_matrix.png" alt="Consolidated Joint Benchmark (94.67%)" width="32%" />
  <img src="results/clinical_resnet50_confusion_matrix.png" alt="Clinical ResNet-50 Base Matrix" width="32%" />
  <img src="results/domain_adapted_final_matrix.png" alt="Domain-Adapted Final Matrix" width="32%" />
</p>
<p align="center"><em>Consolidated Joint Benchmark (94.67%) &nbsp;|&nbsp; Clinical ResNet-50 Base &nbsp;|&nbsp; Domain-Adapted Final</em></p>

<p align="center">
  <img src="results/external_hospital_generalization_matrix.png" alt="External Hospital Generalization" width="24%" />
  <img src="results/balanced_external_matrix.png" alt="Balanced External Matrix" width="24%" />
  <img src="results/final_clinical_clahe_matrix.png" alt="Final Clinical CLAHE Matrix" width="24%" />
  <img src="results/threshold_optimized_matrix.png" alt="Threshold Optimized Matrix" width="24%" />
</p>
<p align="center"><em>External Hospital &nbsp;|&nbsp; Balanced External &nbsp;|&nbsp; Final Clinical CLAHE &nbsp;|&nbsp; Threshold Optimized</em></p>

---

## 🚀 Live Deployments

| Component | Platform | Live Endpoint | Notes |
| :--- | :--- | :--- | :--- |
| **Clinical Radiology UI** | Vercel | [neuroscan-ai.vercel.app](https://neuroscan-ai.vercel.app) | Interactive PACS viewer, presets, 3D WebGL mesh |
| **Inference & API Server** | Render (Docker) | [neuroscan-ai-backend-nsvg.onrender.com](https://neuroscan-ai-backend-nsvg.onrender.com/api/status) | FastAPI + CPU PyTorch (512MB RAM optimized) |
| **Complete Repo Chronicle** | GitHub Docs | [docs/history/REPO_HISTORY.md](docs/history/REPO_HISTORY.md) | Why it was built, how it works, all 6 phases, all 25 commits |

---

## 🧭 What, Where & How: Complete Engineering Breakdown

This table explicitly documents **what** was built at every point, **where** it is implemented in the codebase, and **how** it works:

| # | Feature / Point | What Was Done | Where (Exact File & Symbol) | How It Works |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **Automated Skull-Stripping** | Removed skull bone & border artifacts causing shortcut learning (66.69% $\to$ 94.67%) | [`pipelines/clinical_pipeline.py`](pipelines/clinical_pipeline.py) (`SkullStripper.strip_and_crop`) | Grayscale $\to$ $5\times 5$ Gaussian blur $\to$ Otsu threshold $\to$ $7\times 7$ elliptical `CLOSE` (2×) & `OPEN` (1×) $\to$ largest contour mask, crop & resize to $224\times 224$ |
| 2 | **Calibrated 2D Classifier** | Replaced 4-layer CNN with domain-adapted ResNet-50 | [`pipelines/clinical_pipeline.py`](pipelines/clinical_pipeline.py) (`ClinicalResNet50`, `ClinicalFocalLoss`) & [`backend/model.py`](backend/model.py) (`load_model`) | ResNet-50 backbone with two-stage FC head (`2048→256→4`), trained with Class-Weighted Focal Loss ($\gamma=2.0$) & few-shot adaptation (`lr=1e-5`); strict state-dict loading |
| 3 | **Probability Calibration** | Eliminated overconfident wrong predictions | [`backend/predict.py`](backend/predict.py) (`predict_image`) & [`models/Clinical_Brain_ResNet50_Calibrated.pth`](models/Clinical_Brain_ResNet50_Calibrated.pth) | Divides raw logits by learned scalar temperature (`softmax(output / T)` where $T = 1.2972$) before returning class probabilities |
| 4 | **Localized Grad-CAM Overlay** | Generated visual saliency heatmaps without Render OOM spikes | [`backend/predict.py`](backend/predict.py) (`get_target_gradcam_layer`, `generate_gradcam`) | Forward hook on `backbone.layer4[-1]` + `torch.autograd.grad(score, feat)` + ReLU + bilinear resize + vectorized NumPy RGBA colormap encoded as Base64 PNG |
| 5 | **NIfTI Volume Ingestion** | Parsed 3D clinical MRI scans & physical voxel geometry | [`backend/segmentation/pipeline.py`](backend/segmentation/pipeline.py) (`load_nifti_file`, `normalize_intensity`) | Reads `.nii`/`.nii.gz` via `nibabel`, extracts affine matrix & voxel spacing $(dx, dy, dz)$ in mm, applies non-zero intracranial Z-score normalization |
| 6 | **3D Sliding-Window U-Net** | Segmented tumor subregions across full 3D brain volumes | [`backend/segmentation/pipeline.py`](backend/segmentation/pipeline.py) (`run_sliding_window_inference`) | Runs `64×64×64` sliding-window inference with `50%` overlap (`overlap=0.5`), maps BraTS label `4 → 3` (`0`: BG, `1`: NCR, `2`: ED, `3`: ET) |
| 7 | **Intracranial Masking** | Suppressed extra-cranial false-positive predictions | [`backend/segmentation/postprocessing.py`](backend/segmentation/postprocessing.py) (`construct_intracranial_mask`, `apply_intracranial_mask`) | Combines active voxels across modalities (`> 0`), runs 3D binary hole filling (`ndimage.binary_fill_holes`), retains largest connected component |
| 8 | **MPR Slice RGBA Overlays** | Rendered Axial, Coronal & Sagittal overlay images for PACS UI | [`backend/segmentation/pipeline.py`](backend/segmentation/pipeline.py) (`extract_slice_rgba`, `generate_volume_slice_pack`) | Auto-selects focus slice with max tumor area, scales MRI (`1.0%–99.5%` percentiles), paints discrete labels to RGBA PNGs (`NCR`: Red, `ED`: Cyan, `ET`: Yellow) |
| 9 | **3D Tumor Isosurface Mesh** | Generated interactive WebGL 3D tumor geometry | [`backend/segmentation/surface_mesh.py`](backend/segmentation/surface_mesh.py) (`extract_surface_mesh_from_mask`, `generate_subregion_meshes`) | Runs `skimage.measure.marching_cubes` (`level=0.5`) separately for WT (`{1,2,3}`), TC (`{1,3}`), ET (`{3}`), centered at centroid in mm |
| 10 | **Preset Cache & Lazy Load** | Prevented slow timeouts and 512MB RAM crashes on Render | [`backend/segmentation/router.py`](backend/segmentation/router.py) (`get_seg_model`, `PRESET_PREDICTION_CACHE`) | Caches 6 benchmark cases in memory for instant response; defers 3D U-Net loading until first `/api/segmentation/predict` call |
| 11 | **Cloud RAM Optimization** | Kept Docker container comfortably under Render's 512MB limit | [`Dockerfile`](Dockerfile), [`render.yaml`](render.yaml), [`.dockerignore`](.dockerignore), [`backend/main.py`](backend/main.py) | CPU-only PyTorch wheels, `.dockerignore` excludes ~600MB old weights, `TORCH_NUM_THREADS=2`, `MALLOC_TRIM_THRESHOLD_=100000`, `gc.collect()`, `--workers 1` |
| 12 | **Frontend PACS Routing** | Connected Vercel static UI seamlessly to Render & Localhost | [`frontend/script.js`](frontend/script.js) (`API_BASE` resolver) & [`vercel.json`](vercel.json) | Routes `localhost` to `127.0.0.1:8000`, production Vercel traffic to `https://neuroscan-ai-backend-nsvg.onrender.com`, with `localStorage` override |

---

## 🎨 How Overlays & Segmentation Masks Are Generated

```mermaid
flowchart TB
    subgraph P2D["2D Classification & Grad-CAM Overlay (backend/predict.py)"]
        A1["Input 2D MRI Slice"] --> A2["Otsu Skull-Stripping\n(Gaussian 5x5 + Morph Close/Open)"]
        A2 --> A3["ClinicalResNet50\n(Temperature T = 1.2972)"]
        A3 --> A4["Localized Grad-CAM\n(backbone.layer4[-1] + Vectorized RGBA)"]
    end

    subgraph P3D["3D Segmentation Mask & MPR Overlay (backend/segmentation/)"]
        B1["3D NIfTI (.nii / .nii.gz)"] --> B2["Non-Zero Z-Score Norm\n+ Brain Mask (data > 0)"]
        B2 --> B3["3D U-Net Sliding Window\n(64x64x64 ROI, 50% Overlap)"]
        B3 --> B4["Multi-Planar RGBA Overlay\n(Axial / Coronal / Sagittal)"]
        B3 --> B5["Marching Cubes 3D Mesh\n(WT / TC / ET Isosurfaces)"]
    end
```

### 🔬 Detailed Walkthrough: 2D Otsu Skull-Stripping & Grad-CAM Saliency Overlay

1. **Preprocessing (`SkullStripper.strip_and_crop` in [`pipelines/clinical_pipeline.py`](pipelines/clinical_pipeline.py)):**
   - Converts the uploaded MRI to grayscale, applies $5\times 5$ Gaussian smoothing, and computes an adaptive Otsu binary mask.
   - Cleans the mask with $7\times 7$ elliptical morphological `CLOSE` (2 iterations) and `OPEN` (1 iteration), keeps only the largest external contour (the brain), crops to its bounding box, and resizes to $224\times 224$.
2. **Calibrated Prediction (`predict_image` in [`backend/predict.py`](backend/predict.py)):**
   - Passes the tensor through `ClinicalResNet50` and divides logits by $T = 1.2972$ before softmax.
3. **Grad-CAM Generation (`generate_gradcam` in [`backend/predict.py`](backend/predict.py)):**
   - Captures the activation map from `backbone.layer4[-1]` via a forward hook and computes localized gradients with `torch.autograd.grad(score, feat)`.
   - Channel-pools gradients, applies ReLU, upsamples to $224\times 224$, and maps intensity values to an RGBA heatmap PNG returned as a Base64 data URL.

### 🧊 Detailed Walkthrough: 3D Segmentation Mask, Multi-Planar Overlays & Marching Cubes Mesh

1. **Volumetric Preprocessing & Inference ([`backend/segmentation/pipeline.py`](backend/segmentation/pipeline.py)):**
   - Loads `.nii`/`.nii.gz` via `nibabel`, normalizes non-zero voxels, and runs `64×64×64` sliding-window inference (`overlap=0.5`) constrained by `brain_mask = (mri_vol.data[0] > 0)`.
2. **Label Semantics & Color Mapping (`extract_slice_rgba`):**
   - `0`: Normal Brain / Background (Transparent)
   - `1`: Necrotic & Non-Enhancing Core (**NCR/NET**) $\to$ `rgba(255, 69, 58, 210)` (Red)
   - `2`: Peritumoral Edema (**ED**) $\to$ `rgba(57, 213, 255, 190)` (Cyan)
   - `3` (mapped from BraTS `4`): Enhancing Tumor (**ET**) $\to$ `rgba(255, 214, 10, 225)` (Yellow)
3. **Multi-Planar Focus & 3D Isosurfaces ([`surface_mesh.py`](backend/segmentation/surface_mesh.py)):**
   - `generate_volume_slice_pack` selects the slice with the largest tumor cross-section in Axial (Z), Coronal (Y), and Sagittal (X) planes.
   - `generate_subregion_meshes` runs `marching_cubes` (`level=0.5`) for **Whole Tumor** (`{1,2,3}`), **Tumor Core** (`{1,3}`), and **Enhancing Tumor** (`{3}`), returning centered Three.js vertices, faces, normals, and physical volumes in $\text{cm}^3$ and $\text{mm}^3$.

---

## 🧑‍⚕️ Patient Coverage: How Many Patients Were Tested vs. Not

| Cohort / Task | Total Scope | Done (Tested / Executed) | Not Done (Excluded / Quarantined / Pending) | Observed Results |
| :--- | :---: | :---: | :---: | :--- |
| **2D Multi-Center MRI Classification** (`Clinical_Brain_ResNet50_Calibrated.pth`) | **1,914 scans** | **1,914 scans** (100% evaluated) | **0** excluded in consolidated test | **94.67%** Combined Accuracy · Meningioma Recall **97.37%** · Healthy Recall **99.38%** · Pituitary Recall **99.78%** · Glioma Recall **82.29%** |
| **3D Segmentation Web Demo Cases** (`backend/segmentation/data/`) | **6 patients** (BraTS 2023) | **6 / 6 patients** (`case_001`–`006`: 4 Train, 2 Val) | **0** excluded *(Note: T1, T2, FLAIR absent; T1-CE only)* | Full ground-truth masks, MPR overlays & 3D Marching Cubes meshes live |
| **3D Multi-Modal Pilot Cohort** (`backend/segmentation/data/pilot/`) | **5 patients** (4-modality mpMRI) | **4 / 5 patients** (`3` Train: `00324`, `00442`, `00456`; `1` Val: `00481`) | **1 / 5 patient quarantined** (`BraTS-GLI-01012-000` Locked Test — 0 bytes read) | `01012-000` intentionally untouched for zero-leakage test integrity |
| **3D Expanded BraTS Cohort** (Planned Roadmap) | **15** (pilot+) / **100** (target) of 1,251 | **0** executed yet | **10** (15-study) / **95** (100-study) **Pending** | Audited in [`reports/dataset_expansion_readiness.md`](reports/dataset_expansion_readiness.md); awaiting GPU compute |

### 📋 All 11 Individual 3D BraTS Patient IDs (Demo + Pilot Breakdown)

**A. 6 Web Demo Benchmark Patients (`backend/segmentation/data/`, T1-CE + Mask):**
| Case Key | Patient ID | Split | Whole Tumor Volume |
| :--- | :--- | :---: | :---: |
| `case_001` | `BraTS-GLI-00000-000` | Validation | $57.30\text{ cm}^3$ |
| `case_002` | `BraTS-GLI-00002-000` | Validation | $190.59\text{ cm}^3$ |
| `case_003` | `BraTS-GLI-00003-000` | Training | $99.24\text{ cm}^3$ |
| `case_004` | `BraTS-GLI-00005-000` | Training | $124.78\text{ cm}^3$ |
| `case_005` | `BraTS-GLI-00006-000` | Training | $137.91\text{ cm}^3$ |
| `case_006` | `BraTS-GLI-00008-000` | Training | $18.46\text{ cm}^3$ |

**B. 5 Multi-Modal Pilot Patients (`backend/segmentation/data/pilot/`, T1n + T1c + T2w + T2f + Mask):**
| Patient ID | Split | Status | Whole Tumor Volume |
| :--- | :---: | :---: | :---: |
| `BraTS-GLI-00324-000` | Training | **Executed** | $148.06\text{ cm}^3$ |
| `BraTS-GLI-00442-000` | Training | **Executed** | $122.95\text{ cm}^3$ |
| `BraTS-GLI-00456-000` | Training | **Executed** | $192.20\text{ cm}^3$ |
| `BraTS-GLI-00481-000` | Validation | **Executed** | $173.84\text{ cm}^3$ |
| `BraTS-GLI-01012-000` | **Locked Test** | **Not Executed (Quarantined)** | $165.12\text{ cm}^3$ |

---

## 📜 GitHub Repository History

NeuroScan AI evolved over **25+ commits across 6 engineering phases** — from solving 4-layer CNN shortcut learning (66.69% accuracy) up to a calibrated ResNet-50 (94.67% accuracy), 3D BraTS segmentation, and 512MB cloud deployment.

👉 **Read the full interactive chronicle (Why it was built + How the project works + Phase-by-phase breakdown + All Commits):**
### ➡️ [**`docs/history/REPO_HISTORY.md`**](docs/history/REPO_HISTORY.md)

### ⚡ Summary of the 6 Engineering Phases

| Phase | Dates | Key Commits | Milestone |
| :--- | :---: | :--- | :--- |
| **1. Core 2D Classifier** | Sep 27, 2026 | `f6df31b` – `0eb3983` | FastAPI backend, 4-class CNN, Grad-CAM explainability, clinical workstation UI |
| **2. PACS UX & Vercel** | Sep 27–28, 2026 | `464a44c` – `b0a0c69` | 5 instant presets, Dark/Light mode, Sensitivity/AUC cards, Vercel deploy |
| **3. 3D BraTS Segmentation** | Oct 14–20, 2026 | `2567ba2` | 3D U-Net, 6 BraTS 2023 cases, MPR overlays, Marching Cubes 3D meshes |
| **4. Consolidation & Audit** | Nov 3, 2026 | `6abe1bd` | Clean repo structure, legacy prefix cleanup, Stage 4C SHA-256 audit |
| **5. Clinical ResNet-50** | Nov 10, 2026 | `1d6aaa0` – `9747542` | PR #1: Otsu skull-stripping, Focal Loss, Domain Adaptation, $N=1,914$ benchmark |
| **6. Render Cloud & OOM Fix** | Nov 10, 2026 | `323288c` – `11cbcbc` | Lazy 3D U-Net loading, CPU wheels, `.dockerignore`, localized Grad-CAM |

---

## 🗂️ Repository Structure

```text
NeuroScan AI/
├── backend/
│   ├── main.py                 # FastAPI app, CORS, /api/status, /predict
│   ├── model.py                # Model loader (ClinicalResNet50 + legacy CNN fallback)
│   ├── predict.py              # Otsu + Temperature Scaling + memory-safe Grad-CAM
│   └── segmentation/           # 3D U-Net, NIfTI ingestion, MPR overlays, Marching Cubes
├── pipelines/
│   └── clinical_pipeline.py    # SkullStripper, ClinicalFocalLoss, ClinicalResNet50
├── frontend/                   # PACS Web UI (HTML/CSS/JS + Three.js 3D viewer)
├── models/                     # Clinical_Brain_ResNet50_Calibrated.pth & 3D U-Net weights
├── results/                    # 7 multi-center confusion matrices & validation plots
├── docs/
│   ├── history/
│   │   └── REPO_HISTORY.md     # Complete interactive repository chronicle & runtime flow
│   └── training_pipeline_audit.md
├── reports/
│   ├── audit/                  # Stage 4C audit report & 4 visual_qc_*.png images
│   ├── figures/                # BraTS diagnostic overlays & brain-mask comparison plots
│   ├── baseline/               # Baseline segmentation results
│   └── dataset_expansion_readiness.md
├── scripts/                    # Verification & audit scripts
├── tests/                      # FastAPI integration & regression tests
├── Dockerfile                  # Render CPU-optimized container (<512MB RAM)
├── render.yaml                 # Render blueprint
└── vercel.json                 # Vercel static frontend routing
```

---

## ⚙️ Local Setup & API Endpoints

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start FastAPI backend (serves both API + Frontend on port 8000)
python run_server.py

# 3. Run API integration tests
python -m pytest tests/test_api_endpoints.py
```

- `GET /api/status` — Active 2D classifier metadata, accuracy metrics, and temperature scalar
- `POST /predict` — 2D MRI classification + Base64 Grad-CAM saliency overlay
- `GET /api/segmentation/status` — 3D U-Net availability and BraTS label schema
- `POST /api/segmentation/predict` — 3D volumetric inference (`sample_key` or `.nii/.nii.gz`), MPR overlays & 3D meshes

---

> **⚠️ Clinical Disclaimer:** NeuroScan AI is an investigational research prototype and educational demonstration. It is **not** a clinically certified medical device and must not be used for primary clinical diagnosis or treatment planning.
