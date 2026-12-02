# CVPR 2026 3D CT Foundation Model Competition — Submission Requirements

## 1. Competition Overview

**Task:** Binary classification on 3D CT scans (17 known targets + possible unknown targets)
**Primary Metric:** Balanced Accuracy (macro-averaged)
**Secondary Metric:** AUROC (used alongside BA for final ranking)
**Time Constraint:** Only feature extraction time is measured (not training/inference)

## 2. Submission Structure

### 2.1 Docker Image: `teamname_vl_eao.tar.gz` (<= 15GB)

**Purpose:** Extract features from raw CT volumes. **NO labels available.**

**Requirements:**
- Self-contained Docker image
- Input: `/workspace/inputs/` — raw CT volumes (.npz)
- Output: `/workspace/outputs/` — H5 feature files
- **MUST NOT** use any classification labels
- **MUST NOT** perform training or inference
- Only feature extraction is allowed

**Entry Point:** `extract_feat_EAO.sh` (invoked as `sh extract_feat_EAO.sh`)

**Allowed Components:**
- Foundation model weights (Merlin, CT-NEXUS)
- Pre-computed text embeddings for 17 known targets
- Feature extraction scripts
- Required dependencies

**NOT Allowed:**
- Classification labels
- Pre-trained task-specific checkpoints
- Training/inference scripts

### 2.2 Host Scripts (Training + Inference)

**Purpose:** Train task heads on extracted features and produce predictions.

**Required Scripts:**
1. `run_EAO.py` — Training script (target-independent)
2. `cvpr26_inference_EAO.py` — Inference script (target-independent)

**Critical Requirement: TARGET-INDEPENDENT**
- Scripts must work for ANY target name
- Test phase may include targets NOT in the 17 known diseases
- No disease-specific hardcoded logic
- No pre-trained checkpoints (all training happens at test time)

**Interface (matching official example):**
```bash
# Training
python run_EAO.py \
    --embeds_root /path/to/embeddings \
    --labels_root /path/to/labels \
    --target <any_target_name> \
    --out_dir /path/to/output

# Inference
python cvpr26_inference_EAO.py \
    --embeds_root /path/to/embeddings \
    --labels_root /path/to/labels \
    --target <any_target_name> \
    --split test \
    --ckpt_dir /path/to/output
```

## 3. Target-Independence Design

### 3.1 How Unknown Targets Are Handled

For targets NOT in the 17 known diseases:

1. **Text Embedding:** Generated on-the-fly via Clinical-Longformer (12-prompt ensemble)
   - If model unavailable: deterministic random embedding (seed from target name hash)
   - Text embedding is only used for zero-shot branch; other branches don't need it

2. **Feature Loading:** Generic — tries all available H5 keys
   - Spatial: `y_hat`, `spatial_2048x8x4x4`, `y_hat_global`, etc.
   - Contrastive: `contrastive_512`, `image_embedding`, etc.
   - Tabular: `pooled_2048`, `ehr_1692`, etc. (optional — skipped if absent)

3. **Directory Resolution:** Automatic — searches multiple paths
   - `{embeds_root}/{target}/embeddings/`
   - `{embeds_root}/{target}_roi/embeddings/` (if exists)
   - `{embeds_root}/embeddings/`
   - `{embeds_root}/`

4. **Training:** All branches train from scratch on provided labels
   - No pre-trained task-specific weights
   - Early stopping on validation split

### 3.2 Pre-computed Text Embeddings (17 Known Targets)

For efficiency, pre-computed text embeddings are included in `components/text_ensemble.pt`:
- Contains 512-dim embeddings for all 17 known targets
- Generated via Clinical-Longformer + linear projection + L2 normalization
- 12-prompt ensemble per target
- Loaded automatically if file exists; otherwise generated on-the-fly

### 3.3 Branches (All Target-Independent)

| Branch | Description | Needs Text? | Needs Spatial? | Needs Tabular? |
|--------|-------------|:-----------:|:--------------:|:--------------:|
| Zero-shot | `sigmoid(contrastive @ text_emb * 4.605)` | Yes | No | No |
| kNN | k-nearest neighbors on contrastive embeddings | No | No | No |
| MLP | MLP on contrastive embeddings | No | No | No |
| Tabular | LogisticRegression/ExtraTrees on pooled+EHR features | No | No | Yes |
| AttnPool | Cross-attention pooling on spatial features | No | Yes | No |
| Rank Avg | Ensemble of top candidates | — | — | — |

## 4. H5 Feature Format

Each case produces an H5 file with keys:

| Key | Shape | Description |
|-----|-------|-------------|
| `y_hat` | `[2048, 10, 7, 7]` | Spatial features (primary) |
| `y_hat_global` | `[2048, 10, 7, 7]` | Global spatial features |
| `y_hat_roi` | `[2048, 10, 7, 7]` | ROI-cropped spatial features |
| `contrastive_512` | `[512]` | CLIP contrastive embedding |
| `pooled_2048` | `[2048]` | Global pooled features |
| `ehr_1692` | `[1692]` | EHR embedding |

## 5. Evaluation Flow

```
Docker (No Labels)                    Host (Labels Available)
─────────────────────                 ──────────────────────────
extract_feat_EAO.sh              →    run_EAO.py
  - Load raw CT volume                   - Load H5 features
  - Extract Merlin features              - Load train/val labels
  - Save H5 to /workspace/outputs        - Train all branches from scratch
                                         - Select best on val split
                                         - Save checkpoint

                                     cvpr26_inference_EAO.py
                                         - Load checkpoint
                                         - Predict on test split
                                         - Output predictions CSV
```

## 6. Output Format

### Predictions CSV
```csv
filename,label,prediction,logit_class_0,logit_class_1,prob_class_0,prob_class_1,disease_name
```

## 7. Our Submission

### Docker Image
- **Tag:** `medical_image_insights_vl_eao:latest`
- **Contents:** Merlin weights, extraction scripts, Clinical-Longformer cache
- **Does NOT contain:** Labels, checkpoints, training scripts

### Host Scripts
- `run_EAO.py` — Target-independent training
- `cvpr26_inference_EAO.py` — Target-independent inference
- `components/text_ensemble.pt` — Pre-computed text embeddings (17 targets)
- `requirements.txt` — Dependencies

## 8. Performance (17-Disease Validation, v4 with All Improvements)

| Disease | Best Candidate | BA |
|---------|---------------|---:|
| splenomegaly | rank_avg | 0.9429 |
| fatty_liver | tabular | 0.8974 |
| atherosclerosis | rank_avg | 0.8971 |
| ascites | rank_avg | 0.8235 |
| lymphadenopathy | rank_avg | 0.8194 |
| adrenal_hyperplasia | rank_avg | 0.8143 |
| covid | tabular | 0.7812 |
| gallstone | rank_avg | 0.7759 |
| colorectal_cancer | rank_avg | 0.7692 |
| hydronephrosis | tabular | 0.7500 |
| liver_calcifications | rank_avg | 0.7222 |
| liver_lesion | rank_avg | 0.7164 |
| kidney_stone | rank_avg | 0.6772 |
| liver_cyst | rank_avg | 0.6680 |
| cholecystitis | rank_avg | 0.6667 |
| renal_cyst | tabular | 0.6654 |
| lung_nodule_malignancy | tabular | 0.6100 |
| **Mean** | | **0.7645** |

## 9. Key Innovations

1. **AttnPool Hyperparameter Search:** Tests multiple configurations (query_num, num_heads, num_layers, focal loss)
2. **Focal Loss:** Handles class imbalance better than standard cross-entropy
3. **BA/AUROC Combined Early Stopping:** `0.7*BA + 0.3*AUROC` for better model selection
4. **Feature Concatenation Combinations:** Tests `all`, `pooled_only`, `ehr_only`, `pooled_ehr` for tabular branch
5. **Rank Averaging Ensemble:** Converts candidate probabilities to ranks, averages top-k by variance
6. **Prior-Aware Threshold:** Blends grid search threshold with class prior: `(1-0.3)*threshold + 0.3*prior`
7. **Multi-Directory Feature Selection:** Automatically selects best features (global vs ROI)
8. **Text Anchor Optimization:** Fine-tunes text embedding on training split for better zero-shot

## 10. Compliance Checklist

- [x] Docker only performs feature extraction (no labels)
- [x] Host scripts are target-independent (work for ANY target)
- [x] Pre-computed text embeddings only for 17 known targets
- [x] No disease-specific pre-trained checkpoints
- [x] Training uses train split, early stopping on val split
- [x] Inference produces correct output format
- [x] Interface matches official example (`run_EAO.py`, `cvpr26_inference_EAO.py`)
- [x] ROI and global features from same model (counted as 1 model)
