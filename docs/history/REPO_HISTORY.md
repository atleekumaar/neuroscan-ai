# 📜 NeuroScan AI — Complete Repository History & Engineering Chronicle

[![Back to README](https://img.shields.io/badge/⬅️_Back_to-README.md-0969da?style=for-the-badge)](../../README.md)
[![Live App](https://img.shields.io/badge/Live_UI-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://neuroscan-ai.vercel.app)
[![Backend API](https://img.shields.io/badge/Backend_API-Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://neuroscan-ai-backend-nsvg.onrender.com/api/status)
[![GitHub](https://img.shields.io/badge/GitHub-neuroscan--ai-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/atleekumaar/neuroscan-ai)

> **Interactive Navigation:**
> [🎯 Why It Was Built](#-why-neuroscan-ai-was-created) ·
> [🗺️ Evolution Timeline](#-evolution-timeline) ·
> [📖 Phase-by-Phase Chronicle](#-phase-by-phase-what-happened) ·
> [🧑‍⚕️ Patient Evaluation Ledger](#%EF%B8%8F-patient-evaluation--coverage-ledger) ·
> [🧾 Full 25-Commit GitHub History](#-complete-github-commit-history-all-25-commits)

---

## 🎯 Why NeuroScan AI Was Created

NeuroScan AI was created to solve two major clinical and engineering gaps in automated brain tumor MRI analysis:

1. **Eliminating Shortcut Learning & Overconfidence in 2D MRI Classification:**
   - Early baseline 4-layer CNN models achieved only **66.69%** accuracy on multi-scanner data because they relied on **shortcut learning** — focusing on skull bone boundaries and background borders instead of internal brain pathology, causing **~33% of Meningioma cases** to be missed.
   - Furthermore, standard deep neural networks produce **overconfident softmax probabilities** even on misclassified scans, making them unsafe for clinical decision support.
   - **Goal:** Build an end-to-end **Automated Otsu Skull-Stripping + ResNet-50 (Class-Weighted Focal Loss, $\gamma = 2.0$) + Few-Shot Domain Adaptation + Post-Hoc Temperature Scaling** pipeline that achieves high multi-center accuracy (**94.67% across $N=1,914$ scans**) with **Grad-CAM** visual explainability.

2. **Bridging 2D Triage to True 3D Volumetric Tumor Segmentation:**
   - A 2D slice classification cannot measure tumor volume ($\text{cm}^3$) or separate **Whole Tumor (WT)**, **Tumor Core (TC)**, and **Enhancing Tumor (ET)** subregions needed for neuro-oncology research and surgical planning.
   - **Goal:** Integrate a **MONAI / PyTorch 3D U-Net** volumetric segmentation engine with **Multi-Planar Reconstruction (Axial, Coronal, Sagittal)**, **RGBA mask overlays**, **Marching Cubes 3D isosurface meshes**, and strict patient-level anti-leakage auditing.

---

## 🗺️ Evolution Timeline

```mermaid
flowchart LR
    P1["Phase 1: Core 2D Classifier\n(Sep 27, 2026)\nFastAPI + 4-class CNN + Grad-CAM"] --> P2["Phase 2: Clinical Workstation UI\n(Sep 27–28, 2026)\nPACS UI, Presets, Vercel Deploy"]
    P2 --> P3["Phase 3: 3D BraTS Segmentation\n(Oct 14–20, 2026)\n3D U-Net, 6 BraTS Cases, 3D Mesh"]
    P3 --> P4["Phase 4: Cleanup & Audits\n(Nov 3, 2026)\nRepo Consolidation & Stage 4C Audit"]
    P4 --> P5["Phase 5: Clinical ResNet-50 PR #1\n(Nov 10, 2026)\nOtsu Skull-Strip, Focal Loss, 1,914 Scans"]
    P5 --> P6["Phase 6: Cloud Production & OOM Fix\n(Nov 10, 2026)\nRender 512MB Optimization + Vercel Sync"]
```

---

## 📖 Phase-by-Phase: What Happened

Click any phase below to expand the detailed engineering story, technical changes, and key outcomes.

<details open>
<summary><strong>Phase 1 — Foundation: 2D MRI Classifier & Grad-CAM Explainability (Sep 27, 2026)</strong></summary>

- **Commits:** `f6df31b` $\to$ `f3121c0` $\to$ `0eb3983`
- **What Happened:**
  - Built the initial FastAPI backend (`backend/main.py`, `backend/model.py`, `backend/predict.py`) and 4-class brain tumor classifier (`glioma`, `meningioma`, `notumor`, `pituitary`).
  - Upgraded the UI into the **NEUROSCAN AI Production Clinical Radiology Workstation** (`frontend/index.html`, `frontend/script.js`, `frontend/styles.css`) with real-time **Grad-CAM** saliency heatmaps overlaid on axial MRI slices.
  - Added a research disclosure modal ensuring the tool is clearly marked as an investigational prototype rather than a certified diagnostic device.

</details>

<details>
<summary><strong>Phase 2 — PACS Workstation UX, Benchmark Presets & Vercel Launch (Sep 27–28, 2026)</strong></summary>

- **Commits:** `464a44c` $\to$ `926a1d6` $\to$ `f867e4c` $\to$ `5ad0ab5` $\to$ `b64eb77` $\to$ `2ce7132` $\to$ `668d791` $\to$ `ce04131` $\to$ `c0b06c7` $\to$ `b0a0c69`
- **What Happened:**
  - Added **5 clinical MRI preset samples** with drag-and-drop and 1-click testing so users can evaluate the system without uploading private DICOM/JPEG files.
  - Redesigned the dashboard with Dark/Light theme toggle, Diagnostic Sensitivity / Specificity / AUC-ROC cards, and zero-clipping high-resolution preview cards.
  - Added `vercel.json` for zero-config static frontend deployment on Vercel.

</details>

<details>
<summary><strong>Phase 3 — 3D Volumetric BraTS Segmentation & Marching Cubes Meshes (Oct 14–20, 2026)</strong></summary>

- **Commits:** `2567ba2` (on `feature/tumor-segmentation`)
- **What Happened:**
  - Integrated **6 genuine ASNR-MICCAI BraTS 2023 Adult Glioma** T1-CE NIfTI volumes (`BraTS-GLI-00000-000` through `00008-000`) with expert ground-truth segmentation masks in `backend/segmentation/data/`.
  - Implemented `backend/segmentation/pipeline.py` (NIfTI ingestion, Z-score normalization, `64×64×64` sliding-window inference with 50% overlap, multi-planar RGBA overlay extraction) and `backend/segmentation/surface_mesh.py` (Three.js-compatible Marching Cubes 3D isosurface generation for WT, TC, and ET).
  - Created `backend/segmentation/data/pilot/` with **5 multi-modal (T1n, T1c, T2w, T2f + seg) BraTS 2023 studies** (`3` train, `1` validation `BraTS-GLI-00481-000`, `1` quarantined test `BraTS-GLI-01012-000`) and conducted controlled experiments (`Exp1_BalancedPatches_1to2` reducing Whole Tumor false positives by 14.6% and improving Dice by +10.0%).

</details>

<details>
<summary><strong>Phase 4 — Repository Consolidation & Stage 4C Independent Audit (Nov 3, 2026)</strong></summary>

- **Commits:** `6abe1bd`
- **What Happened:**
  - Merged and consolidated branches into a clean directory structure (`backend/`, `frontend/`, `pipelines/`, `models/`, `scripts/`, `tests/`, `docs/`, `reports/`, `results/`), removing duplicate files and legacy `phase1`/`phase2` filename prefixes.
  - Completed the **Stage 4C Audit** ([`reports/audit/audit_report.md`](../../reports/audit/audit_report.md)), verifying all 11 historical 3D U-Net checkpoints bit-for-bit via SHA-256 and enforcing strict quarantine on `BraTS-GLI-01012-000`.
  - Audited dataset readiness ([`reports/dataset_expansion_readiness.md`](../../reports/dataset_expansion_readiness.md)) for scaling to 15-study / 100-study multi-modal cohorts.

</details>

<details>
<summary><strong>Phase 5 — Clinical ResNet-50 Pipeline & 1,914-Scan Multi-Center Benchmark (Nov 10, 2026)</strong></summary>

- **Commits:** `1d6aaa0` $\to$ `2906ef8` $\to$ `7c35eba` $\to$ `af818ba` (PR #1) $\to$ `9747542`
- **What Happened:**
  - Teammate **Rahul Mishra** merged PR #1 introducing `pipelines/clinical_pipeline.py`, `models/Clinical_Brain_ResNet50_Calibrated.pth` (96.4 MB), and 7 multi-center confusion matrix plots in `results/`.
  - Integrated **Automated Otsu Skull-Stripping**, **ResNet-50 with Class-Weighted Focal Loss ($\gamma=2.0$)**, **Few-Shot Domain Adaptation** (`lr=1e-5` on `layer4` + classification head), and **Post-Hoc Temperature Scaling** ($T = 1.2972$).
  - Reverse-engineered the exact two-stage FC head (`backbone.fc.1`: `2048→256`, `backbone.fc.4`: `256→4`) to achieve 100% strict `load_state_dict` compatibility, wired Grad-CAM to `backbone.layer4[-1]`, and verified all 8 tests in `tests/test_api_endpoints.py`.

</details>

<details>
<summary><strong>Phase 6 — Render Cloud Deployment, Caching & 512MB RAM Optimization (Nov 10, 2026)</strong></summary>

- **Commits:** `323288c` $\to$ `1ef20a6` $\to$ `fcfd821` $\to$ `cc9af01` $\to$ `11cbcbc`
- **What Happened:**
  - Added `PRESET_PREDICTION_CACHE` in `backend/segmentation/router.py` to serve all 6 benchmark 3D cases instantaneously without timing out.
  - Configured `Dockerfile`, `render.yaml`, and `.dockerignore` for 1-click Render deployment (`https://neuroscan-ai-backend-nsvg.onrender.com`).
  - **Solved Render 512MB OOM Crash:** Converted 3D U-Net loading to **lazy on-demand loading** (`get_seg_model()`), installed CPU-only PyTorch wheels, set `TORCH_NUM_THREADS=2` and `MALLOC_TRIM_THRESHOLD_=100000`, excluded ~600 MB of legacy experimental weights from Docker builds, and rewrote Grad-CAM (`backend/predict.py`) with localized `torch.autograd.grad` and vectorized NumPy color mapping.
  - Updated `frontend/script.js` to route Vercel production traffic to `https://neuroscan-ai-backend-nsvg.onrender.com`.

</details>

---

## 🧑‍⚕️ Patient Evaluation & Coverage Ledger

| Pipeline / Cohort | Total Patients / Scans | Executed / Tested | Not Executed / Excluded / Quarantined | Key Verified Outcome |
| :--- | :---: | :---: | :---: | :--- |
| **2D Clinical Classification** (Multi-Center) | **1,914 scans** | **1,914** (100%) | **0** excluded in final test | **94.67%** Accuracy, **97.37%** Meningioma Recall, **99.38%** Healthy Recall, **99.78%** Pituitary Recall, **82.29%** Glioma Recall |
| **3D Segmentation Demo Suite** (`backend/segmentation/data/`) | **6 patients** (BraTS 2023 T1-CE) | **6 / 6** (`4` Train, `2` Val) | **0** (missing T1/T2/FLAIR sequences) | All 6 have Ground Truth, MPR Overlays & 3D Marching Cubes Meshes |
| **3D Segmentation Multi-Modal Pilot** (`data/pilot/`) | **5 patients** (4-modality mpMRI) | **4 / 5** (`3` Train, `1` Val: `00481-000`) | **1 / 5** (`BraTS-GLI-01012-000` **Locked Test**) | `01012-000` strictly quarantined (0 bytes read) to guarantee zero leakage |
| **3D Cohort Expansion Plan** (BraTS 2023 Upstream) | **15** (pilot+) / **100** (target) of 1,251 | **0** (Not yet run) | **10** (15-study) / **95** (100-study) pending | Audited & ready in [`dataset_expansion_readiness.md`](../../reports/dataset_expansion_readiness.md); awaiting GPU compute |

---

## 🧾 Complete GitHub Commit History (All 25 Commits)

<details>
<summary><strong>Click to expand the full chronological commit log (25 commits from Sep 27, 2026 to Nov 10, 2026)</strong></summary>

| # | Hash | Date | Author | Commit Message |
| :---: | :---: | :---: | :--- | :--- |
| 25 | `11cbcbc` | 2026-11-10 | Atul Shukla | `fix(gradcam): localized autograd and vectorized colormap to prevent memory spikes on Render` |
| 24 | `cc9af01` | 2026-11-10 | Atul Shukla | `feat(frontend): configure production Render backend endpoint https://neuroscan-ai-backend-nsvg.onrender.com` |
| 23 | `fcfd821` | 2026-11-10 | Atul Shukla | `fix(render): optimize memory under 512MB limit with lazy model loading, CPU wheels, and dockerignore` |
| 22 | `1ef20a6` | 2026-11-10 | Atul Shukla | `feat(deploy): configure 1-click Render blueprint, Dockerfile, CPU-optimized wheels, and dynamic cloud routing` |
| 21 | `323288c` | 2026-11-10 | Atul Shukla | `fix(segmentation): enable preset prediction caching and resilient API_BASE dev fallback` |
| 20 | `9747542` | 2026-11-10 | Atul Shukla | `feat(clinical): wire calibrated ResNet-50 pipeline, Otsu skull-stripping, and temperature scaling into backend API` |
| 19 | `af818ba` | 2026-11-10 | Rahul Mishra | `Merge pull request #1 from atleekumaar/feature/clinical-resnet50-pipeline` |
| 18 | `7c35eba` | 2026-11-10 | Rahul Mishra | `feat(weights): upload calibrated ResNet-50 weights (92MB)` |
| 17 | `2906ef8` | 2026-11-10 | Rahul Mishra | `docs(results): add multi-center benchmark matrices and validation plots` |
| 16 | `1d6aaa0` | 2026-11-10 | Rahul Mishra | `feat(pipeline): integrate clinical skull-stripping, calibrated ResNet-50 weights, and 1,914 multi-center benchmark` |
| 15 | `6abe1bd` | 2026-11-03 | Atul Shukla | `refactor(cleanup): merge and consolidate codebase, remove obsolete files and legacy phase prefixes` |
| 14 | `2567ba2` | 2026-10-14 | Atul Shukla | `feat(segmentation): integrate 6 genuine BraTS 2023 cases, 3D surface meshes, and test suite` |
| 13 | `b0a0c69` | 2026-09-28 | Atul Shukla | `docs: Update README with live Vercel deployment URL and clinical workstation documentation` |
| 12 | `c0b06c7` | 2026-09-28 | Atul Shukla | `ci: Add vercel.json for automatic zero-config Vercel deployment` |
| 11 | `ce04131` | 2026-09-28 | Atul Shukla | `fix: Remove duplicate plus symbol from all action buttons` |
| 10 | `668d791` | 2026-09-28 | Atul Shukla | `feat: Remove research banner from Overview and move clinical metric cards to bottom` |
| 9 | `2ce7132` | 2026-09-28 | Atul Shukla | `feat: Add Diagnostic Sensitivity, Specificity, and AUC-ROC cards, remove duplicate top nav, move operational stats to Docs` |
| 8 | `b64eb77` | 2026-09-28 | Atul Shukla | `feat: Add Dark/Light theme toggle, remove model architecture card & REST API spec, optimize sidebar layout` |
| 7 | `5ad0ab5` | 2026-09-28 | Atul Shukla | `feat: Redesign 5 clinical MRI benchmark cards with large high-res previews and zero content clipping` |
| 6 | `f867e4c` | 2026-09-28 | Atul Shukla | `fix: Expand Quick Study Launcher to 50% split and prevent preset text clipping` |
| 5 | `926a1d6` | 2026-09-27 | Atul Shukla | `feat: Add authentic clinical MRI scan samples and instant drag-and-drop presets` |
| 4 | `464a44c` | 2026-09-27 | Atul Shukla | `feat(presets): add 5 clinical brain MRI preset samples with drag-and-drop and 1-click testing` |
| 3 | `0eb3983` | 2026-09-27 | Atul Shukla | `fix(modal): ensure research disclosure modal dismisses cleanly on acknowledge and backdrop click` |
| 2 | `f3121c0` | 2026-09-27 | Atul Shukla | `feat(ui): implement NEUROSCAN AI production clinical radiology workstation and Grad-CAM explainability` |
| 1 | `f6df31b` | 2026-09-27 | Atul Shukla | `feat: complete brain tumor MRI classifier web application and API` |

</details>

---

> **⚠️ Clinical Disclaimer:** NeuroScan AI is an investigational research prototype and educational demonstration. It is **not** a clinically certified medical device and must not be used for primary clinical diagnosis or treatment planning.
