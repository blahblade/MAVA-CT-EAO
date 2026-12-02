# MAVA: Multi-View Adaptive Aggregation of Frozen Merlin Representations for General 3D CT Diagnosis

Official implementation of **MAVA** (Team: `medical_image_insights_vl_eao`), **2nd Place** in **Task 2: Embedding Aggregation Optimization (EAO), Vision-Language (VL) track** of the [CVPR 2026 Foundation Models for General CT Image Diagnosis Challenge](https://www.codabench.org/competitions/12650/).

**Authors:** Yangyang Xie¹, Shangkun Li¹, Pengcheng Shi², Jiaqi Liu², Yun Gu\*¹, and Xinglin Zhang\*²  
¹ Shanghai Jiao Tong University, Shanghai, China  
² Medical Image Insights Co. Ltd., Shanghai, China  
\*Corresponding authors: `yungu@ieee.org`, `xinglinzh@gmail.com`

---

## Overview

**MAVA** adapts a single fully frozen vision-language CT foundation model (**Merlin**, inflated 3D ResNet-152) to heterogeneous 3D CT diagnosis targets without updating any backbone parameters:

- **Multi-view Frozen Interfaces:** Preserves five complementary Merlin outputs — global spatial map ($2048 \times 10 \times 7 \times 7$), mask-guided ROI spatial map (when foreground masks are provided), 512-D vision-language embedding, 2048-D global-average-pooled descriptor, and 1692-D phenotype logits.
- **Geometry-Matched Aggregation Heads:** Applies content-adaptive cross-attention pooling (`AttnPool`) on spatial tokens, and semantic/classical heads (optimized text anchor, normalized $k$NN, MLP, Logistic Regression, ExtraTrees) on vector interfaces, with probability-level ROI/global fusion and rank averaging.
- **Target-Wise Selection & Calibration:** Selects the optimal candidate route and prior-aware operating threshold independently for each target under a unified validation criterion ($0.7\,\text{BA} + 0.3\,\text{AUROC}$).

---

## Results

| Evaluation Split | Macro Balanced Accuracy (BA) | Macro AUROC | Official Rank |
| :--- | :---: | :---: | :---: |
| **Validation (17 targets)** | **0.7708** | **0.8060** | — |
| **Hidden Test Set (Task 2 EAO VL)** | **0.6347** | **0.6794** | **2nd Place** |

---

## Docker Image (Feature Extraction)

The self-contained feature-extraction Docker image (`medical_image_insights_vl_eao:latest`) is publicly hosted at:
- **Model / Docker Link:** https://huggingface.co/loliiipop/MAVA-medical-image-insights-vl-eao

Load the Docker image (if downloaded as `.tar.gz`):
```bash
docker load -i medical_image_insights_vl_eao.tar.gz
