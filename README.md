# FSPG-SAR

**A Frequency-Spatial Dual Prior-Guided Model for High-Fidelity SAR Ship Generation in Complex Backgrounds**

Official implementation of FSPG-SAR. The source code is publicly available in this repository. Dataset packages are being uploaded to Google Drive; download links will be added below when the upload is complete.

[Overview](#overview) | [Datasets](#datasets) | [Installation](#installation) | [Training](#training) | [Inference](#inference) | [Evaluation](#evaluation) | [UI Demonstration](#ui-demonstration)

## Overview

FSPG-SAR generates SAR ship imagery using spatially aligned scattering and frequency priors. The spatial prior represents regional backscatter, sea-land geometry, and ship placement. The six-channel frequency condition describes low-, mid-, and high-frequency energy, together with horizontal, vertical, and diagonal responses, using continuous regional roughness controls.

The framework combines:

- **Spatial-frequency prior construction** for scene structure and regional texture conditioning.
- **Dual-branch reconstruction and refinement** with hierarchical spatial encoding, a local frequency prior encoder, bounded local modulation, and image refinement.
- **Training supervision** from real-SAR local frequency descriptors and a frozen SGPMamba teacher.
- **Interactive generation** with user-defined scene layouts, regional backscatter, and separate land/sea roughness controls.

At inference, the student requires only the spatial prior and frequency condition. Real-SAR descriptor targets and teacher outputs are used during training.

## Framework

![Overall framework of FSPG-SAR](pipeline.jpg)

*Spatial-frequency prior construction, dual-branch reconstruction, and image refinement.*

## Qualitative Results on HRSID

![Qualitative comparison on HRSID](HRSID-SOTA.jpg)

*Columns: (a) RealSAR; (b) Improved cGAN; (c) Improved Pix2Pix; (d) SARGAN; (e) LocSAR; (f) LayoutDiffusion; (g) CondFusionSAR; (h) SGPMamba (Teacher); (i) FSPG-SAR (Ours).*

## Datasets

Experiments use HRSID, SSDD, and RSDD-SAR. We supplement these benchmarks with manually annotated oriented bounding boxes for small ships and horizontal bounding boxes for land regions. HRSID and SSDD include both inshore and offshore scenes; the RSDD-SAR collection used here consists entirely of inshore scenes.

| Dataset | Train | Validation | Test | Total | Google Drive |
| --- | ---: | ---: | ---: | ---: | --- |
| HRSID | 1,472 | 184 | 185 | 1,841 | Upload in progress |
| SSDD | 912 | 114 | 114 | 1,140 | Upload in progress |
| RSDD-SAR | 500 | 100 | 100 | 700 | Upload in progress |

The RSDD-SAR counts include geometric augmentation of the training partition. Image intensity is preserved without brightness augmentation. Use the released partitions consistently across training, validation, and testing.

Original benchmark imagery is credited to the HRSID, SSDD, and RSDD-SAR providers. This project supplies additional annotations and the experimental preparation used by FSPG-SAR.

### Dataset Layout

Place each prepared dataset under `datasets/`:

```text
datasets/
├── HRSID-OBB/
├── SSDD/
└── RSDD-SAR_aug700/
```

Each prepared dataset uses the following layout:

```text
DATASET_ROOT/
├── realSAR/                  # Reference SAR images
│   ├── train/
│   ├── val/
│   └── test/
├── Annotations/              # XML annotations; preserve the released layout
├── scattering/               # Spatial PriorSAR; train/val/test
├── frequency_input/          # Analytic frequency conditions; train/val/test
├── frequency_prior/          # RealSAR descriptor targets; train/val/test
├── frequency_input_stats_train.json
├── frequency_stats_train.json
└── glcm_stats_train.json     # Evaluation asset, when provided or fitted
```

Files in the image and frequency directories are paired by filename stem. Some configurations use `priorSAR/` instead of `scattering/`; the training launchers support either name.

The two frequency products have different roles: `frequency_input` is the generation condition, whereas `frequency_prior` contains RealSAR-derived supervision targets. Inference uses `frequency_input`. Input and target normalization statistics are fitted separately on their respective training partitions.

## Installation

```bash
git clone https://github.com/Pluto-cc/FSPG-SAR.git
cd FSPG-SAR

conda create -n fspg-sar python=3.9 -y
conda activate fspg-sar
```

Install a matching PyTorch and torchvision build for your CUDA environment, then install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Teacher-guided training additionally requires the SGPMamba source, its dataset-matched checkpoint, and a compatible selective-scan backend. Configure these dependencies according to the teacher implementation. The interactive interface uses PyQt5 and requires a graphical desktop session.

## Data Preparation

The dataset must contain the spatial priors, analytic frequency inputs, RealSAR descriptor targets, and their training statistics before training. Keep the released train/validation/test membership unchanged when generating derived products.

For the augmented RSDD-SAR dataset, the preparation entry point is:

```bash
bash prepare_rsdd_aug700.sh datasets/RSDD-SAR_aug700
```

This regenerates derived priors and statistics for the existing split. For the detailed RSDD-SAR preparation workflow, see [README_RSDD_SCRATCH.md](README_RSDD_SCRATCH.md).

## Training

The dataset-specific launchers train a randomly initialized student with a frozen SGPMamba teacher. The current scratch-training recipe uses 200 epochs, batch size 2, and an initial learning rate of `2e-4`.

Check the prepared HRSID data:

```bash
python train_hrsid_scratch_200.py \
  --dataset_root datasets/HRSID-OBB \
  --preflight_only
```

Start HRSID training after placing the matching teacher checkpoint at the path below:

```bash
CUDA_VISIBLE_DEVICES=0 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -X faulthandler train_hrsid_scratch_200.py \
  --dataset_root datasets/HRSID-OBB \
  --teacher_checkpoint teacherweight/HRSID/sgpmamba_teacher_256_best.pth \
  --output_dir studentweight/HRSID_scratch_restart_v1
```

Use `train_ssdd_scratch_200.py` and `train_rsdd_scratch_200.py` for the other datasets, supplying the corresponding dataset and teacher paths. Use a new output directory for each training run.

Detailed instructions:

- [HRSID](README_HRSID_SCRATCH_RESTART.md)
- [SSDD](README_SSDD_SCRATCH.md)
- [RSDD-SAR](README_RSDD_SCRATCH.md)

## Inference

Use the trained student's `best.pth` with the matching spatial priors and standardized frequency inputs:

```bash
CUDA_VISIBLE_DEVICES=0 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python inference.py \
  --prior_dir datasets/HRSID-OBB/scattering/test \
  --frequency_dir datasets/HRSID-OBB/frequency_input/test \
  --checkpoint studentweight/HRSID_scratch_restart_v1/best.pth \
  --output_dir inference/HRSID_test \
  --tile_size 0 \
  --context_pad 32 \
  --disable_cudnn \
  --no_amp \
  --deterministic
```

Generated images are saved directly in `inference/HRSID_test/`. For SSDD or RSDD-SAR, replace the dataset, checkpoint, and output paths with their matching counterparts.

## Evaluation

`evaluate_zhibiao.py` computes PSNR, SSIM, FID, SAR-FID, and LPIPS. SAR-FID requires the fixed SAR-domain encoder checkpoint used by the evaluation protocol:

```bash
python evaluate_zhibiao.py \
  --real_dir datasets/HRSID-OBB/realSAR/test \
  --generated_dir inference/HRSID_test \
  --sar_fid_checkpoint /path/to/sar_fid_encoder.pth \
  --output_dir estimate/HRSID_test/standard \
  --batch_size 1 \
  --workers 0 \
  --lpips_net alex
```

`stdzhibiao.py` computes the local GLCM distance, radial PSD distance, and small-ship detection probability. Use the same training-fitted GLCM statistics and evaluation settings for every compared method; see [README_STDZHIBIAO.md](README_STDZHIBIAO.md) for calibration and evaluation commands.

Additional texture metrics are available in `tebiezhibiao.py`; see [README_TEBIEZHIBIAO.md](README_TEBIEZHIBIAO.md).

## UI Demonstration

The interface supports hand-drawn scene layouts, regional backscatter settings, and continuous land/sea roughness controls. It displays the scene mask, PriorSAR, frequency conditions, and generated SAR image.

![FSPG-SAR UI demonstration](sar_ui_demo.gif)

[Watch the demonstration video](https://youtu.be/N1bYdlhbzDU)

Launch the interface with a trained checkpoint and its matching frequency-input statistics:

```bash
python ui.py \
  --checkpoint studentweight/HRSID_scratch_restart_v1/best.pth \
  --input_stats datasets/HRSID-OBB/frequency_input_stats_train.json
```

For interface controls and export options, see [README_UI.md](README_UI.md).

## Acknowledgments

We thank the authors of HRSID, SSDD, RSDD-SAR, ResT, and SGPMamba for their contributions to the datasets and methods used in this project.

## Citation

The manuscript title is provided above. Bibliographic information will be added when available.
