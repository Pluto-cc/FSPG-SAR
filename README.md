# FSPG-SAR

**A Frequency-Spatial Dual Prior-Guided Model for High-Fidelity SAR Ship Generation in Complex Backgrounds**

> **Release status:** This repository currently provides a project preview. The source code and project-specific dataset resources will be made publicly available after the paper is accepted. Training code, model weights, and dataset downloads are not included in this preview.

## Overview

FSPG-SAR investigates SAR ship image generation with an emphasis on regional texture fidelity, coastline continuity, and local scattering details in complex sea–land backgrounds. It combines a spatial scattering prior with a spatially aligned, roughness-controlled frequency condition to coordinate scene structure and local appearance.

The framework includes:

- **Spatial–frequency prior construction:** regional geometry and relative backscatter determine the spatial prior, while continuous land/sea texture-roughness controls define six frequency-conditioning channels.
- **Dual-domain reconstruction and refinement:** hierarchical spatial and frequency encoding, local frequency modulation, and residual refinement integrate structural and textural information.
- **Training supervision:** local descriptors extracted from real SAR images and teacher-guided distillation support reconstruction. Real-image frequency descriptors serve as training targets rather than inference inputs.
- **Interactive generation:** a graphical interface supports user-drawn coastlines and ship layouts, regional backscatter settings, and separate land/sea roughness controls.

## Framework

![Overall framework of FSPG-SAR](pipeline.jpg)

*Overall framework: spatial–frequency prior construction, dual-domain reconstruction, and residual refinement.*

## Qualitative Results on HRSID

![Qualitative comparison on HRSID](HRSID-SOTA.jpg)

*Each row presents the same scene across methods. Columns: (a) RealSAR; (b) Improved cGAN; (c) Improved Pix2Pix; (d) SARGAN; (e) LocSAR; (f) LayoutDiffusion; (g) CondFusionSAR; (h) SGPMamba (Teacher); (i) FSPG-SAR (Ours).*

## UI Demonstration

The following GIF shows the user-controlled SAR image generation process:

![FSPG-SAR UI demonstration](sar_ui_demo.gif)



## Datasets

Experiments use HRSID, SSDD, and RSDD-SAR. We supplement these
benchmarks with manually annotated oriented bounding boxes for
small ships and horizontal bounding boxes for land regions.
HRSID and SSDD include both inshore and offshore scenes;
the RSDD-SAR collection used here consists entirely of inshore scenes.

| Dataset | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: | 
| HRSID | 1,472 | 184 | 185 | 1,841 |
| SSDD | 912 | 114 | 114 | 1,140 | 
| RSDD-SAR | 500 | 100 | 100 | 700 | 

The RSDD-SAR counts include geometric augmentation of the
training partition, without brightness augmentation.

## Environment Preview

The accompanying [`requirements.txt`](requirements.txt) lists preliminary Python dependencies for the planned implementation. It is an environment preview, not an executable release: installing these packages does not provide the unreleased code, weights, or data. Tested package versions and any teacher-model-specific installation steps will be documented with the full release.

