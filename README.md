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



## Code and Data Availability

Experiments use HRSID, SSDD, and RSDD-SAR. The planned release will document the experimental partitions, project-specific annotations, prior construction, training, inference, evaluation, and interactive generation workflow.

**The code and project-specific dataset resources will be released after acceptance of the paper.** Original benchmark imagery remains subject to the respective dataset providers' terms; the release will identify the appropriate original sources and provide project-generated resources where redistribution is permitted.

| Resource | Availability |
| --- | --- |
| Framework and qualitative figures | Available in this preview |
| Source code and execution instructions | After paper acceptance |
| Trained model checkpoints | After paper acceptance |
| Project-specific annotations, split definitions, and prior resources | After paper acceptance |

## Environment Preview

The accompanying [`requirements.txt`](requirements.txt) lists preliminary Python dependencies for the planned implementation. It is an environment preview, not an executable release: installing these packages does not provide the unreleased code, weights, or data. Tested package versions and any teacher-model-specific installation steps will be documented with the full release.

## Publication

Publication details and citation information will be added after acceptance.
