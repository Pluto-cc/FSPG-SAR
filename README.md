# FSPG-SAR

**A Frequency-Spatial Dual Prior-Guided Model for High-Fidelity SAR Ship Generation in Complex Backgrounds**

Official implementation of FSPG-SAR. The source code and dataset packages are publicly available. The dataset packages contain the real SAR images with predefined training, validation, and test splits, together with the corresponding annotations. Spatial priors, frequency conditions, and training supervision targets can be generated using the provided preprocessing code.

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

| Dataset | Train | Validation | Test | Total | Download |
| --- | ---: | ---: | ---: | ---: | --- |
| HRSID | 1,472 | 184 | 185 | 1,841 | [Google Drive](https://drive.google.com/file/d/1n9Kj0s_4DJE04nBxYYgWTLwzoRNEwHvc/view?usp=sharing)|
| SSDD | 912 | 114 | 114 | 1,140 | [Google Drive] (https://drive.google.com/file/d/1n9Kj0s_4DJE04nBxYYgWTLwzoRNEwHvc/view?usp=sharing). |
| RSDD-SAR | 500 | 100 | 100 | 700 | [Google Drive](https://drive.google.com/file/d/1n9Kj0s_4DJE04nBxYYgWTLwzoRNEwHvc/view?usp=sharing) |

The teacher weights can be found at this url: https://drive.google.com/file/d/1HrG2nIy0o1U6XuhesfZyrupf02rK8ZmY/view?usp=sharing

Each package contains the corresponding annotations and real SAR images organized into predefined training, validation, and test partitions. Small ships are annotated with oriented bounding boxes, while land regions are annotated with horizontal bounding boxes.

The RSDD-SAR package contains 700 images, including geometrically augmented samples. No brightness augmentation is applied. Please retain the released data partitions when preparing inputs and conducting experiments.

Spatial PriorSAR images, frequency conditions, RealSAR-derived frequency supervision targets, and normalization statistics are not included in the download packages. These derived products are generated locally using the preprocessing workflow below.

Original benchmark imagery is credited to the HRSID, SSDD, and RSDD-SAR providers. This release provides the additional annotations and data partitions used in our experiments.

### Dataset Layout

Extract the downloaded packages under `datasets/`:

```text
datasets/
├── HRSID-OBB/
├── SSDD/
└── RSDD-Aug700/
```

Before preprocessing, each dataset contains:

```text
DATASET_ROOT/
├── Annotations/              # XML annotations
└── realSAR/                  # Real SAR images
    ├── train/
    ├── val/
    └── test/
```

Keep the annotation layout supplied in the archive. Images and annotations are matched by filename stem.

Preprocessing creates the following additional products:

```text
DATASET_ROOT/
├── scattering/               # Spatial PriorSAR images
│   ├── train/
│   ├── val/
│   └── test/
├── frequency_input/          # Analytic six-channel frequency conditions
│   ├── train/
│   ├── val/
│   └── test/
├── frequency_prior/          # RealSAR-derived frequency supervision targets
│   ├── train/
│   ├── val/
│   └── test/
├── frequency_input_stats_train.json
└── frequency_stats_train.json
```

`frequency_input` provides the frequency condition supplied to the student network. `frequency_prior` contains RealSAR-derived descriptors used only for training supervision and is not an inference input. The two frequency products use separate normalization statistics fitted exclusively on their respective training partitions.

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

Run preprocessing after installing the required dependencies. The following example prepares HRSID. For SSDD or RSDD-SAR, change `DATASET_ROOT` to `datasets/SSDD` or `datasets/RSDD-SAR_aug700`, respectively.

### Generate Spatial and Frequency Products

```bash
DATASET_ROOT="datasets/HRSID-OBB"

python prior.py \
  --img_dir "$DATASET_ROOT/realSAR" \
  --xml_dir "$DATASET_ROOT/Annotations" \
  --output_dir "$DATASET_ROOT" \
  --preserve_split_layout \
  --prior_model physics_spectral \
  --frequency_source real \
  --frequency_normalization none \
  --roughness_assignment fixed \
  --land_roughness_q 50 \
  --sea_roughness_q 50 \
  --fft_window 64 \
  --fft_stride 16 \
  --seed 2026
```

This command generates spatial PriorSAR images, analytic frequency conditions, and RealSAR-derived frequency supervision targets while preserving the released train/validation/test directory structure.

### Fit and Apply Frequency Normalization

Fit the input and supervision statistics separately using training data, then apply the corresponding statistics to all three partitions:

```bash
for PRODUCT in frequency_input frequency_prior; do
  if [ "$PRODUCT" = "frequency_input" ]; then
    STATS="$DATASET_ROOT/frequency_input_stats_train.json"
  else
    STATS="$DATASET_ROOT/frequency_stats_train.json"
  fi

  python prior.py \
    --fit_frequency_stats "$DATASET_ROOT/$PRODUCT/train" \
    --stats_output "$STATS"

  python prior.py \
    --apply_frequency_stats "$STATS" \
    --frequency_prior_dirs \
      "$DATASET_ROOT/$PRODUCT/train" \
      "$DATASET_ROOT/$PRODUCT/val" \
      "$DATASET_ROOT/$PRODUCT/test"
done
```

Validation and test data do not contribute to fitting the normalization statistics. Keep the released partitions unchanged throughout preprocessing.

For the released 700-image RSDD-SAR dataset, the same preparation workflow is also available through:

```bash
bash prepare_rsdd_aug700.sh datasets/RSDD-SAR_aug700
```

The RSDD-SAR package already includes the augmented samples; no additional augmentation is required.

## Training

The dataset-specific launchers train a randomly initialized student with a frozen SGPMamba teacher. The current scratch-training recipe uses 200 epochs, batch size 2, and an initial learning rate of `2e-4`.

Check the prepared HRSID data:

```bash
python train_hrsid_scratch_200.py \
  --dataset_root datasets/HRSID-OBB \
  --preflight_only
```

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

The weights for calculating the SAR-FID metric can be obtained from this url: https://drive.google.com/file/d/1HrG2nIy0o1U6XuhesfZyrupf02rK8ZmY/view?usp=sharing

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

`stdzhibiao.py` computes the local GLCM distance, radial PSD distance, and small-ship detection probability. Use the same training-fitted GLCM statistics and evaluation settings for every compared method.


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
