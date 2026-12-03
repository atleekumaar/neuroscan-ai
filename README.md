# 🧠 NEUROSCAN AI — Clinical Brain Tumor MRI Classification & 3D Volumetric Segmentation

[![Live Workstation](https://img.shields.io/badge/Live_UI-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://neuroscan-ai.vercel.app)
[![Backend API](https://img.shields.io/badge/Backend_API-Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://neuroscan-ai-backend-nsvg.onrender.com/api/status)
[![Repo History](https://img.shields.io/badge/📜_Full_Repo_History-docs/history-0969da?style=for-the-badge)](docs/history/REPO_HISTORY.md)
[![Accuracy](https://img.shields.io/badge/2D_Accuracy-94.67%25_(N%3D1,914)-32D583?style=for-the-badge)](#-patient-coverage-how-many-patients-were-tested-vs-not)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-1.3+-1B5E20?style=for-the-badge)](https://monai.io/)

**NEUROSCAN AI** is a dual-engine clinical AI radiology workstation combining **2D Multi-Center MRI Classification** (Calibrated ResNet-50 + Automated Otsu Skull-Stripping + Grad-CAM) and **3D Volumetric Tumor Segmentation** (MONAI 3D U-Net + Multi-Planar Overlays + Marching Cubes 3D Isosurface Meshes).

> **Interactive Quick Jump:**
> [🚀 Live Links](#-live-deployments) ·
> [🖼️ Visual Gallery & Audit QC](#%EF%B8%8F-visual-gallery-audit-qc-overlays--benchmarks) ·
> [🎨 How Overlays & Masks Are Generated](#-how-overlays--segmentation-masks-are-generated) ·
> [🧑‍⚕️ Patient Coverage (Done vs Not Done)](#-patient-coverage-how-many-patients-were-tested-vs-not) ·
> [📜 GitHub Repo History](#-github-repository-history) ·
> [🗂️ Project Structure](#-repository-structure) ·
> [⚙️ Local Setup](#%EF%B8%8F-local-setup--api-endpoints)

---

## 🚀 Live Deployments

| Component | Platform | Live Endpoint | Notes |
| :--- | :--- | :--- | :--- |
| **Clinical Radiology UI** | Vercel / Render | [neuroscan-ai.vercel.app](https://neuroscan-ai.vercel.app) | Interactive PACS viewer, presets, 3D WebGL mesh |
| **Inference & API Server** | Render (Docker) | [neuroscan-ai-backend-nsvg.onrender.com](https://neuroscan-ai-backend-nsvg.onrender.com/api/status) | FastAPI + CPU PyTorch (512MB RAM optimized) |
| **Complete Repo Chronicle** | GitHub Docs | [docs/history/REPO_HISTORY.md](docs/history/REPO_HISTORY.md) | Why it was built, all 6 phases, all 25 commits |

---

## 🖼️ Visual Gallery: Audit QC, Overlays & Benchmarks

### 1. Stage 4C Independent Audit — Multi-Planar Visual QC (`reports/audit/`)
Full-volume 3D U-Net inspection on independent validation subject `BraTS-GLI-00481-000` across Axial, Coronal, and Sagittal planes:

![Stage 4C Visual QC Montage](reports/audit/visual_qc_montage.png)

| Axial Plane (Z) | Coronal Plane (Y) | Sagittal Plane (X) |
| :---: | :---: | :---: |
| ![Axial QC](reports/audit/visual_qc_axial.png) | ![Coronal QC](reports/audit/visual_qc_coronal.png) | ![Sagittal QC](reports/audit/visual_qc_sagittal.png) |

<details>
<summary><strong>📊 2. 2D Clinical ResNet-50 Multi-Center Confusion Matrices (N = 1,914 Scans)</strong></summary>

| Consolidated Multi-Center Matrix (94.67%) | Clinical ResNet-50 Base Matrix |
| :---: | :---: |
| ![Consolidated Benchmark](results/consolidated_joint_benchmark_matrix.png) | ![Clinical ResNet50](results/clinical_resnet50_confusion_matrix.png) |

| Domain-Adapted Final Matrix | External Hospital Generalization |
| :---: | :---: |
| ![Domain Adapted](results/domain_adapted_final_matrix.png) | ![External Hospital](results/external_hospital_generalization_matrix.png) |

</details>

<details>
<summary><strong>🧠 3. 3D Brain-Mask Constraint & BraTS Diagnostic Slice Overlays (reports/figures/)</strong></summary>

**Intracranial Brain-Mask Post-Processing Comparison (`exp2_brain_mask_multiview_comparison.png`):**
![Brain Mask Multiview](reports/figures/exp2_brain_mask_multiview_comparison.png)

| Case 001 (`BraTS-GLI-00000-000` Axial z=74) | Case 002 (`BraTS-GLI-00002-000` Axial z=78) |
| :---: | :---: |
| ![Case 001 Diagnostic](reports/figures/case_001_axial_diagnostic_z74.png) | ![Case 002 Diagnostic](reports/figures/case_002_axial_diagnostic_z78.png) |

**Milestone Visual QC Montage:**
![Milestone Visual QC Montage](reports/figures/milestone_visual_qc_montage.png)

</details>

---

## 🎨 How Overlays & Segmentation Masks Are Generated

NeuroScan AI generates **two distinct types of visual overlays and masks** for patient scans: **2D Grad-CAM Saliency Overlays** and **3D Volumetric BraTS Segmentation Masks + 3D Isosurfaces**.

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

<details>
<summary><strong>🔬 Step-by-Step: 2D Otsu Skull-Stripping & Grad-CAM Saliency Overlay</strong></summary>

Implemented in [`pipelines/clinical_pipeline.py`](pipelines/clinical_pipeline.py) and [`backend/predict.py`](backend/predict.py):

1. **Automated Otsu Skull-Stripping (`SkullStripper.strip_and_crop`):**
   - Converts the input MRI image to grayscale and applies a $5\times 5$ Gaussian blur.
   - Computes an adaptive binary mask using **Otsu thresholding**, followed by morphological `CLOSE` (2 iterations) and `OPEN` (1 iteration) with a $7\times 7$ elliptical kernel.
   - Extracts the largest external contour (brain parenchyma), zeroes out skull bone and background borders to eliminate shortcut learning, crops to the bounding rectangle, and resizes to $224\times 224$.
2. **Calibrated Inference (`ClinicalResNet50`):**
   - Runs a ResNet-50 backbone with a two-stage head (`2048 → 256 → 4`) trained with **Class-Weighted Focal Loss ($\gamma = 2.0$)** and **Few-Shot Domain Adaptation** (`lr = 1e-5`).
   - Applies **Post-Hoc Temperature Scaling** ($T = 1.2972$) to calibrate softmax probabilities (`glioma`, `meningioma`, `notumor`, `pituitary`).
3. **Memory-Safe Grad-CAM Overlay (`generate_gradcam`):**
   - Attaches a forward hook on `backbone.layer4[-1]` and computes localized gradients via `torch.autograd.grad` (avoiding full-graph backward overhead).
   - Pools channel gradients, applies ReLU, bilinearly upsamples to $224\times 224$, and applies a vectorized NumPy RGBA colormap (Cyan $\to$ Purple $\to$ Red/Yellow) returned as a Base64 PNG overlay.

</details>

<details>
<summary><strong>🧊 Step-by-Step: 3D Segmentation Mask, Multi-Planar Overlays & Marching Cubes Mesh</strong></summary>

Implemented in [`backend/segmentation/pipeline.py`](backend/segmentation/pipeline.py), [`backend/segmentation/postprocessing.py`](backend/segmentation/postprocessing.py), [`backend/segmentation/surface_mesh.py`](backend/segmentation/surface_mesh.py), and [`backend/segmentation/router.py`](backend/segmentation/router.py):

1. **NIfTI Ingestion & Normalization:**
   - Loads `.nii` / `.nii.gz` volumes with `nibabel`, preserving the RAS+ affine matrix and physical voxel spacing $(dx, dy, dz)$ in mm.
   - Applies non-zero intracranial Z-score normalization per channel.
2. **3D Sliding-Window Mask Generation (`run_sliding_window_inference`):**
   - Runs 3D U-Net inference using `64×64×64` patches with `50%` overlap (`overlap=0.5`).
   - Constrains predictions inside the intracranial brain boundary (`brain_mask = (mri_vol.data[0] > 0)`), with optional 3D binary hole-filling + largest connected component extraction (`construct_intracranial_mask`).
   - Maps BraTS label `4 → 3` so discrete mask voxels represent:
     - `0`: Normal Brain / Background
     - `1`: Necrotic & Non-Enhancing Core (**NCR/NET**)
     - `2`: Peritumoral Edema (**ED**)
     - `3`: Enhancing Tumor (**ET**)
3. **Multi-Planar RGBA Slice Overlays (`extract_slice_rgba` & `generate_volume_slice_pack`):**
   - Slices the 3D volume along **Axial (Z)**, **Coronal (Y)**, and **Sagittal (X)** planes and auto-selects the focus slice with the largest tumor cross-section.
   - Normalizes MRI intensities using robust `1.0%–99.5%` percentiles and renders discrete mask labels into an RGBA PNG overlay:
     - **NCR/NET (Label 1):** `rgba(255, 69, 58, 210)` (Red)
     - **ED (Label 2):** `rgba(57, 213, 255, 190)` (Cyan)
     - **ET (Label 3):** `rgba(255, 214, 10, 225)` (Yellow)
   - Preset benchmark cases are cached in `PRESET_PREDICTION_CACHE` for instant UI rendering.
4. **True 3D Isosurface Mesh (`generate_subregion_meshes`):**
   - Runs `skimage.measure.marching_cubes` (`level=0.5`) separately for **Whole Tumor** (`{1,2,3}`), **Tumor Core** (`{1,3}`), and **Enhancing Tumor** (`{3}`), scaled by $(dx, dy, dz)$ and centered around the geometric centroid for Three.js WebGL rendering.

</details>

---

## 🧑‍⚕️ Patient Coverage: How Many Patients Were Tested vs. Not

Because NeuroScan AI houses **both** a 2D multi-center classification benchmark and 3D BraTS volumetric segmentation cohorts, patient coverage is tracked transparently across each cohort:

| Cohort / Task | Total Scope | Done (Tested / Executed) | Not Done (Excluded / Quarantined / Pending) | Observed Results |
| :--- | :---: | :---: | :---: | :--- |
| **2D Multi-Center MRI Classification** (`Clinical_Brain_ResNet50_Calibrated.pth`) | **1,914 scans** | **1,914 scans** (100% evaluated) | **0** excluded in consolidated test | **94.67%** Combined Accuracy · Meningioma Recall **97.37%** · Healthy Recall **99.38%** · Pituitary Recall **99.78%** · Glioma Recall **82.29%** |
| **3D Segmentation Web Demo Cases** (`backend/segmentation/data/`) | **6 patients** (BraTS 2023) | **6 / 6 patients** (`case_001`–`006`: 4 Train, 2 Val) | **0** excluded *(Note: T1, T2, FLAIR absent; T1-CE only)* | Full ground-truth masks, MPR overlays & 3D Marching Cubes meshes live |
| **3D Multi-Modal Pilot Cohort** (`backend/segmentation/data/pilot/`) | **5 patients** (4-modality mpMRI) | **4 / 5 patients** (`3` Train: `00324`, `00442`, `00456`; `1` Val: `00481`) | **1 / 5 patient quarantined** (`BraTS-GLI-01012-000` Locked Test — 0 bytes read) | `01012-000` intentionally untouched for zero-leakage test integrity |
| **3D Expanded BraTS Cohort** (Planned Roadmap) | **15** (pilot+) / **100** (target) of 1,251 | **0** executed yet | **10** (15-study) / **95** (100-study) **Pending** | Audited in [`reports/dataset_expansion_readiness.md`](reports/dataset_expansion_readiness.md); awaiting GPU compute |

<details>
<summary><strong>📋 View All 11 Individual 3D BraTS Patient IDs (Demo + Pilot Breakdown)</strong></summary>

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

</details>

---

## 📜 GitHub Repository History

NeuroScan AI evolved over **25 commits across 6 engineering phases** — from solving 4-layer CNN shortcut learning (66.69% accuracy) up to a calibrated ResNet-50 (94.67% accuracy), 3D BraTS segmentation, and 512MB cloud deployment.

👉 **Read the full interactive chronicle (Why it was built + Phase-by-phase breakdown + All 25 Commits):**
### ➡️ [**`docs/history/REPO_HISTORY.md`**](docs/history/REPO_HISTORY.md)

<details>
<summary><strong>⚡ Quick Summary of the 6 Phases (Click to Expand)</strong></summary>

| Phase | Dates | Key Commits | Milestone |
| :--- | :---: | :--- | :--- |
| **1. Core 2D Classifier** | Sep 27, 2026 | `f6df31b` – `0eb3983` | FastAPI backend, 4-class CNN, Grad-CAM explainability, clinical workstation UI |
| **2. PACS UX & Vercel** | Sep 27–28, 2026 | `464a44c` – `b0a0c69` | 5 instant presets, Dark/Light mode, Sensitivity/AUC cards, Vercel deploy |
| **3. 3D BraTS Segmentation** | Oct 14–20, 2026 | `2567ba2` | 3D U-Net, 6 BraTS 2023 cases, MPR overlays, Marching Cubes 3D meshes |
| **4. Consolidation & Audit** | Nov 3, 2026 | `6abe1bd` | Clean repo structure, legacy prefix cleanup, Stage 4C SHA-256 audit |
| **5. Clinical ResNet-50** | Nov 10, 2026 | `1d6aaa0` – `9747542` | PR #1: Otsu skull-stripping, Focal Loss, Domain Adaptation, $N=1,914$ benchmark |
| **6. Render Cloud & OOM Fix** | Nov 10, 2026 | `323288c` – `11cbcbc` | Lazy 3D U-Net loading, CPU wheels, `.dockerignore`, localized Grad-CAM |

</details>

---

## 🗂️ Repository Structure

<details>
<summary><strong>Click to explore the cleaned directory layout</strong></summary>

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
│   │   └── REPO_HISTORY.md     # Complete interactive repository chronicle
│   └── training_pipeline_audit.md
├── reports/                    # Stage 4C audit, dataset expansion & experiment logs
├── scripts/                    # Verification & audit scripts
├── tests/                      # FastAPI integration & regression tests
├── Dockerfile                  # Render CPU-optimized container (<512MB RAM)
├── render.yaml                 # Render blueprint
└── vercel.json                 # Vercel static frontend routing
```

</details>

---

## ⚙️ Local Setup & API Endpoints

<details>
<summary><strong>🛠️ Run Locally or Test API Endpoints</strong></summary>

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

</details>

---

> **⚠️ Clinical Disclaimer:** NeuroScan AI is an investigational research prototype and educational demonstration. It is **not** a clinically certified medical device and must not be used for primary clinical diagnosis or treatment planning.
