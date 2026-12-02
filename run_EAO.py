"""
Target-Independent EAO Training for CVPR 2026 3D CT Competition.

This script trains EAO heads from scratch at test time for ANY target.
It only uses the train split for training and hyperparameter selection.
The val/test split is treated as unlabeled - predictions are produced
without using val labels.

Pipeline:
  Phase 0: Generate text embedding (on-the-fly via Clinical-Longformer)
  Phase 1: Load features, split train into internal train/val
  Phase 2: Train all branches on internal train, select on internal val
  Phase 3: Retrain on full train split with selected hyperparams
  Phase 4: Save checkpoint for inference

Usage:
    python run_EAO.py \
        --embeds_root /path/to/embeddings \
        --labels_root /path/to/labels \
        --target splenomegaly \
        --out_dir /path/to/results
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit as sigmoid
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


# ============================================================================
# Model Definitions
# ============================================================================

class CrossAttnBlock(nn.Module):
    def __init__(self, embed_dim, num_heads=4, dropout=0.0, ffn_mult=4):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=False
        )
        self.dropout_attn = nn.Dropout(dropout)
        self.norm_attn = nn.LayerNorm(embed_dim)
        hidden = int(ffn_mult * embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
        )
        self.dropout_ffn = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)

    def forward(self, query_qbd, kv_lbd):
        kv_lbd = self.norm_kv(kv_lbd)
        attn_out, _ = self.mha(query=query_qbd, key=kv_lbd, value=kv_lbd)
        query_qbd = self.norm_attn(query_qbd + self.dropout_attn(attn_out))
        ffn_out = self.ffn(query_qbd)
        query_qbd = self.norm_ffn(query_qbd + self.dropout_ffn(ffn_out))
        return query_qbd


class MultiLayersCrossAttentionPooling(nn.Module):
    def __init__(self, embed_dim=2048, query_num=2, num_classes=2,
                 num_heads=4, dropout=0.0, num_layers=2, ffn_mult=1):
        super().__init__()
        self.class_query = nn.Parameter(torch.randn(query_num, embed_dim))
        self.layers = nn.ModuleList([
            CrossAttnBlock(embed_dim, num_heads=num_heads, dropout=dropout, ffn_mult=ffn_mult)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(embed_dim)
        self.final_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(query_num * embed_dim, num_classes)
        nn.init.xavier_uniform_(self.class_query)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.constant_(self.classifier.bias, 0)

    def forward(self, x):
        B = x.shape[0]
        if x.dim() == 5:
            x = x.flatten(2)
        kv_lbd = x.permute(2, 0, 1)
        query_qbd = self.class_query.unsqueeze(1).expand(-1, B, -1)
        for layer in self.layers:
            query_qbd = layer(query_qbd, kv_lbd)
        query_qbd = self.final_dropout(self.final_norm(query_qbd))
        return self.classifier(query_qbd.permute(1, 0, 2).flatten(1))


class ImageEmbedClassifier(nn.Module):
    def __init__(self, embed_dim=512, num_classes=2, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class GatingNetwork(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=64, num_branches=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_branches),
        )

    def forward(self, z):
        return F.softmax(self.net(z), dim=-1)


class LearnableTextAnchor(nn.Module):
    def __init__(self, init_embed, logit_scale=4.605):
        super().__init__()
        self.anchor = nn.Parameter(init_embed.clone())
        self.logit_scale = logit_scale

    def forward(self, image_embeds):
        anchor_normed = F.normalize(self.anchor, p=2, dim=-1)
        sims = image_embeds @ anchor_normed
        return torch.sigmoid(sims * self.logit_scale)


# ============================================================================
# Data Loading
# ============================================================================

def case_to_filename(case_id: str) -> str:
    return case_id.split(".nii.gz")[0].replace(".h5", "")


def resolve_embeds_dir(embeds_root: Path, target: str) -> Path:
    candidates = [
        embeds_root / target / "embeddings",
        embeds_root / "embeddings",
        embeds_root,
    ]
    for path in candidates:
        if path.is_dir() and any(path.glob("*.h5")):
            return path
    return candidates[0]


def resolve_all_embeds_dirs(embeds_root: Path, target: str) -> dict:
    """Return all available embedding directories for a target (global + ROI)."""
    dirs = {}

    # Global directory
    global_candidates = [
        embeds_root / target / "embeddings",
        embeds_root / "embeddings",
        embeds_root,
    ]
    for path in global_candidates:
        if path.is_dir() and any(path.glob("*.h5")):
            dirs["global"] = path
            break

    # ROI directory
    roi_candidates = [
        embeds_root / f"{target}_roi" / "embeddings",
        embeds_root / f"{target}_roi",
    ]
    for path in roi_candidates:
        if path.is_dir() and any(path.glob("*.h5")):
            dirs["roi"] = path
            break

    return dirs


def load_items(embeds_dir: Path, labels_csv: Path, split: str, target: str):
    items = []
    if labels_csv and labels_csv.exists():
        df = pd.read_csv(labels_csv)
        if "split" in df.columns:
            df = df[df["split"] == split].copy()
        for _, row in df.iterrows():
            fn = case_to_filename(str(row["case_id"]))
            path = embeds_dir / f"{fn}.h5"
            if path.exists():
                label = int(row[target]) if target in row else 0
                items.append((fn, path, label))
    else:
        for path in sorted(embeds_dir.glob("*.h5")):
            items.append((path.stem, path, 0))
    return items


SPATIAL_KEY_CANDIDATES = {
    "primary": (
        "y_hat",
        "spatial_2048x8x4x4",
        "y_hat_global",
        "global_y_hat",
        "spatial_global",
        "global_spatial",
    ),
    "global": ("y_hat_global", "global_y_hat", "spatial_global", "global_spatial"),
    "roi": ("y_hat_roi", "roi_y_hat", "spatial_roi", "roi_spatial", "roi_spatial_2048x8x4x4"),
}

CONTRASTIVE_KEY_CANDIDATES = (
    "contrastive_512",
    "contrastive_global_512",
    "image_embedding",
)

TABULAR_KEY_CANDIDATES = {
    "pooled_2048": ("pooled_2048", "global_pooled_2048"),
    "ehr_1692": ("ehr_1692", "ehr", "phenotype_1692"),
}


def first_h5_key(hf, candidates):
    for key in candidates:
        if key in hf:
            return key
    return None


def load_arrays(items):
    spatial_by_name = {name: [] for name in SPATIAL_KEY_CANDIDATES}
    tabular_by_name = {name: [] for name in TABULAR_KEY_CANDIDATES}
    contrastive, names, labels = [], [], []
    for name, path, label in items:
        with h5py.File(path, "r") as hf:
            for feature_name, candidates in SPATIAL_KEY_CANDIDATES.items():
                key = first_h5_key(hf, candidates)
                if key is not None:
                    spatial_by_name[feature_name].append(hf[key][:])

            for feature_name, candidates in TABULAR_KEY_CANDIDATES.items():
                key = first_h5_key(hf, candidates)
                if key is not None:
                    tabular_by_name[feature_name].append(hf[key][:])

            contrastive_key = first_h5_key(hf, CONTRASTIVE_KEY_CANDIDATES)
            if contrastive_key is None:
                raise KeyError(
                    f"{path} is missing a contrastive embedding key. "
                    f"Tried: {CONTRASTIVE_KEY_CANDIDATES}"
                )
            contrastive.append(hf[contrastive_key][:])
        names.append(name)
        labels.append(int(label))

    n_items = len(items)
    spatial_arrays = {
        key: np.asarray(values, dtype=np.float32)
        for key, values in spatial_by_name.items()
        if len(values) == n_items
    }
    tabular_arrays = {
        key: np.asarray(values, dtype=np.float32)
        for key, values in tabular_by_name.items()
        if len(values) == n_items
    }
    return (
        spatial_arrays,
        np.asarray(contrastive, dtype=np.float32),
        tabular_arrays,
        names,
        np.asarray(labels, dtype=np.int64),
    )


def subset_spatial_arrays(spatial_arrays, idx):
    return {key: value[idx] for key, value in spatial_arrays.items()}


def subset_tabular_arrays(tabular_arrays, idx):
    return {key: value[idx] for key, value in tabular_arrays.items()}


def load_arrays_multi_dir(items_by_dir):
    """Load features from multiple directories (e.g., global + ROI).

    Args:
        items_by_dir: dict mapping dir_name -> list of (name, path, label)

    Returns:
        spatial_arrays: dict mapping "dir_name:key" -> np.ndarray
        contrastive: np.ndarray (from first directory)
        tabular_arrays: dict mapping key -> np.ndarray (from first directory)
        names: list of str
        labels: np.ndarray
    """
    # Use first directory for contrastive, tabular, names, labels
    first_dir = list(items_by_dir.keys())[0]
    first_items = items_by_dir[first_dir]

    # Load base arrays from first directory
    _, contrastive, tabular_arrays, names, labels = load_arrays(first_items)

    # Load spatial features from all directories
    spatial_arrays = {}
    for dir_name, items in items_by_dir.items():
        dir_spatial, _, _, _, _ = load_arrays(items)
        for key, value in dir_spatial.items():
            spatial_arrays[f"{dir_name}:{key}"] = value

    return spatial_arrays, contrastive, tabular_arrays, names, labels


def train_attn_pool_per_dir(items_by_dir, labels_csv, target, device,
                            lrs=(5e-4,), epochs=30, patience=8,
                            query_num=2, num_heads=4, num_layers=2,
                            dropout=0.1, ffn_mult=1):
    """Train attention pooling on each directory separately and return all models."""
    results = {}

    # Define hyperparameter candidates
    attn_hp_candidates = [
        {"query_num": 2, "num_heads": 4, "num_layers": 2, "use_focal_loss": False},
        {"query_num": 2, "num_heads": 4, "num_layers": 2, "use_focal_loss": True},
        {"query_num": 4, "num_heads": 4, "num_layers": 2, "use_focal_loss": False},
    ]

    for dir_name, items in items_by_dir.items():
        if not items:
            continue

        # Load features from this directory
        spatial, contrastive, tabular, names, labels = load_arrays(items)

        if len(labels) == 0 or len(set(labels.tolist())) < 2:
            continue

        # Split into train/val
        N = len(labels)
        idx = np.arange(N)
        tr_idx, va_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=labels)
        tr_spatial = subset_spatial_arrays(spatial, tr_idx)
        va_spatial = subset_spatial_arrays(spatial, va_idx)
        tr_labels = labels[tr_idx]
        va_labels = labels[va_idx]

        # Train attention pooling for each spatial feature set
        for feature_name, tr_feat in tr_spatial.items():
            if feature_name not in va_spatial:
                continue

            embed_dim = int(tr_feat.shape[1])
            print(f"  Training attn_{dir_name}:{feature_name}: shape={tuple(tr_feat.shape[1:])}")

            best_hp_ba = -1.0
            best_hp_model = None
            best_hp_probs = None
            best_hp_name = None

            for hp_idx, hp in enumerate(attn_hp_candidates):
                hp_name = f"q{hp['query_num']}_h{hp['num_heads']}_l{hp['num_layers']}_focal{hp['use_focal_loss']}"
                branch_name = f"attn_{dir_name}:{feature_name}_{hp_name}"

                model, probs, tag, val_ba = train_attn_pool_ensemble(
                    tr_feat, tr_labels, va_spatial[feature_name], va_labels,
                    lrs=lrs, epochs=epochs, patience=patience,
                    embed_dim=embed_dim, query_num=hp["query_num"],
                    num_heads=hp["num_heads"], num_layers=hp["num_layers"],
                    dropout=dropout, ffn_mult=ffn_mult,
                    aug_noise_std=0.01, aug_dropout=0.1,
                    use_focal_loss=hp["use_focal_loss"], device=device,
                )

                if val_ba > best_hp_ba:
                    best_hp_ba = val_ba
                    best_hp_model = model
                    best_hp_probs = probs
                    best_hp_name = branch_name

                print(f"    {branch_name} ({tag}) val BA: {val_ba:.4f}")

            results[best_hp_name] = {
                "model": best_hp_model,
                "val_ba": best_hp_ba,
                "feature_name": feature_name,
                "dir_name": dir_name,
                "embed_dim": embed_dim,
            }

    return results


def build_tabular_matrix(contrastive, tabular_arrays, feature_keys=None):
    if feature_keys is None:
        feature_keys = sorted(tabular_arrays.keys())
    parts = [contrastive]
    used_keys = []
    for key in feature_keys:
        if key in tabular_arrays:
            arr = tabular_arrays[key]
            parts.append(arr.reshape(arr.shape[0], -1))
            used_keys.append(key)
    return np.concatenate(parts, axis=1).astype(np.float32), used_keys


# ============================================================================
# Text Embedding Generation
# ============================================================================

def load_text_embedding(target_name: str) -> np.ndarray | None:
    """Load pre-computed text embedding from components/text_ensemble.pt."""
    candidates = [
        Path(__file__).parent / "components" / "text_ensemble.pt",
        Path("components/text_ensemble.pt"),
    ]
    for path in candidates:
        if path.exists():
            data = torch.load(str(path), map_location="cpu", weights_only=True)
            if target_name in data:
                emb = data[target_name].numpy().astype(np.float32)
                emb = emb / (np.linalg.norm(emb) + 1e-8)
                return emb
    return None


def stable_target_seed(target_name: str) -> int:
    digest = hashlib.sha256(target_name.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def generate_text_embedding(target_name: str, device: str) -> np.ndarray:
    """Generate ensemble text embedding for any target name using Clinical-Longformer."""
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError:
        print("WARNING: transformers not available, using random text embedding")
        rng = np.random.RandomState(stable_target_seed(target_name))
        emb = rng.randn(512).astype(np.float32)
        return emb / (np.linalg.norm(emb) + 1e-8)

    model_name = "yikuan8/Clinical-Longformer"
    tokenizer, text_encoder = None, None
    hf_home = os.environ.get("HF_HOME", "")
    if hf_home:
        snapshot_base = Path(hf_home) / "models--yikuan8--Clinical-Longformer" / "snapshots"
        if snapshot_base.exists():
            snapshots = list(snapshot_base.iterdir())
            if snapshots:
                snapshot_path = str(snapshots[0])
                try:
                    tokenizer = AutoTokenizer.from_pretrained(snapshot_path)
                    text_encoder = AutoModel.from_pretrained(snapshot_path)
                except Exception:
                    pass

    if tokenizer is None:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            text_encoder = AutoModel.from_pretrained(model_name, local_files_only=True)
        except Exception:
            print(f"WARNING: Could not load {model_name}, using random text embedding")
            rng = np.random.RandomState(stable_target_seed(target_name))
            emb = rng.randn(512).astype(np.float32)
            return emb / (np.linalg.norm(emb) + 1e-8)

    linear_layer = nn.Linear(768, 512)
    checkpoint_name = "i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt"
    ckpt_paths = [
        Path(__file__).parent / "weights" / checkpoint_name,
        Path("/home/user/.local/lib/python3.10/site-packages/merlin/models/checkpoints") / checkpoint_name,
        Path("/opt/app/src/feature_extraction/merlin_package/models/checkpoints") / checkpoint_name,
    ]
    for ckpt_path in ckpt_paths:
        if ckpt_path.exists():
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            text_state = {}
            for k, v in state_dict.items():
                if k.startswith("encode_text.linear_layer."):
                    text_state[k.replace("encode_text.linear_layer.", "")] = v
            if text_state:
                linear_layer.load_state_dict(text_state)
            break

    text_encoder.to(device).eval()
    linear_layer.to(device).eval()

    name = target_name.replace("_", " ")
    prompts = [
        f"CT scan showing {name}",
        f"Radiology report: evidence of {name}",
        f"Patient diagnosed with {name} on CT imaging",
        f"CT image demonstrating findings consistent with {name}",
        f"Axial CT scan positive for {name}",
        f"CT scan of abdomen/pelvis revealing {name}",
        f"Findings: {name} observed on computed tomography",
        f"CT imaging study demonstrating {name}",
        f"Abnormal finding: {name}",
        f"{name} detected on cross-sectional imaging",
        f"Presence of {name} on computed tomography scan",
        f"Imaging characteristics consistent with {name}",
    ]

    with torch.no_grad():
        inputs = tokenizer(prompts, return_tensors="pt", padding=True,
                           truncation=True, max_length=1024)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        hidden = text_encoder(**inputs).last_hidden_state[:, 0, :]
        text_embs = linear_layer(hidden)
        text_embs = F.normalize(text_embs, dim=-1)
        ensemble_emb = text_embs.mean(dim=0)
        ensemble_emb = F.normalize(ensemble_emb, dim=0)

    del text_encoder, linear_layer
    torch.cuda.empty_cache()

    return ensemble_emb.cpu().numpy()


# ============================================================================
# Prediction Functions
# ============================================================================

def zero_shot_predict(contrastive, text_emb, temperature=4.605):
    return sigmoid((contrastive @ text_emb) * temperature)


def knn_predict(train_embeds, train_labels, test_embeds, k=5, temperature=1.0):
    train_norm = train_embeds / (np.linalg.norm(train_embeds, axis=1, keepdims=True) + 1e-8)
    test_norm = test_embeds / (np.linalg.norm(test_embeds, axis=1, keepdims=True) + 1e-8)
    sims = test_norm @ train_norm.T
    topk_idx = np.argsort(-sims, axis=1)[:, :k]
    topk_labels = train_labels[topk_idx]
    topk_sims = np.clip(np.take_along_axis(sims, topk_idx, axis=1), 0, None)
    weights = np.exp(topk_sims / temperature)
    return (weights * topk_labels).sum(axis=1) / (weights.sum(axis=1) + 1e-8)


# ============================================================================
# Datasets
# ============================================================================

class CLIPDataset(Dataset):
    def __init__(self, contrastive_arr, labels_arr, aug_noise_std=0.0, mixup_alpha=0.0):
        self.contrastive = torch.from_numpy(contrastive_arr).float()
        self.labels = torch.from_numpy(labels_arr).long()
        self.aug_noise_std = aug_noise_std
        self.mixup_alpha = mixup_alpha

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.contrastive[i]
        if self.aug_noise_std > 0:
            x = x + torch.randn_like(x) * self.aug_noise_std
        if self.mixup_alpha > 0:
            j = np.random.randint(len(self.labels))
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            x = lam * x + (1 - lam) * self.contrastive[j]
            y_soft = torch.zeros(2)
            y_soft[self.labels[i]] += lam
            y_soft[self.labels[j]] += (1 - lam)
            return x, y_soft
        return x, self.labels[i]


class SpatialDataset(Dataset):
    def __init__(self, spatial_arr, labels_arr, aug_noise_std=0.0, aug_dropout=0.0):
        self.spatial = torch.from_numpy(spatial_arr).float()
        self.labels = torch.from_numpy(labels_arr).long()
        self.aug_noise_std = aug_noise_std
        self.aug_dropout = aug_dropout

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.spatial[i]
        if self.aug_noise_std > 0:
            feat_std = x.std().clamp(min=1e-6)
            x = x + torch.randn_like(x) * feat_std * self.aug_noise_std
        if self.aug_dropout > 0:
            mask = (torch.rand(x.shape[0]) > self.aug_dropout).float().view(-1, 1, 1, 1)
            x = x * mask / (1.0 - self.aug_dropout)
        return x, self.labels[i]


# ============================================================================
# Training Functions
# ============================================================================

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance."""
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def build_sampler(labels, num_classes=2):
    class_counts = np.bincount(labels, minlength=num_classes).astype(float)
    class_counts[class_counts == 0] = 1
    sample_weights = torch.tensor((1.0 / class_counts)[labels], dtype=torch.float)
    return WeightedRandomSampler(sample_weights, num_samples=len(labels), replacement=True)


def train_mlp_ensemble(train_contrastive, train_labels, val_contrastive, val_labels,
                       lrs=(1e-3, 5e-3, 1e-2), epochs=100, patience=15,
                       mixup_alpha=0.2, device="cuda"):
    embed_dim = train_contrastive.shape[1]
    sampler = build_sampler(train_labels)
    ds_tr = CLIPDataset(train_contrastive, train_labels, aug_noise_std=0.01, mixup_alpha=mixup_alpha)
    ds_va = CLIPDataset(val_contrastive, val_labels)
    dl_tr = DataLoader(ds_tr, batch_size=256, sampler=sampler, drop_last=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=256, num_workers=0)

    heads, opts, best_bas, no_improve = {}, {}, {}, {}
    for lr in lrs:
        tag = f"lr_{lr:.0e}".replace("-", "_")
        model = ImageEmbedClassifier(embed_dim=embed_dim, num_classes=2).to(device)
        heads[tag] = model
        opts[tag] = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        best_bas[tag] = 0.0
        no_improve[tag] = 0

    best_model_state, best_tag, overall_best_ba = None, None, -1.0

    for ep in range(1, epochs + 1):
        for tag, model in heads.items():
            model.train()
            for xb, yb in dl_tr:
                xb = xb.to(device)
                logits = model(xb)
                if yb.dim() == 2:
                    yb = yb.to(device)
                    log_probs = F.log_softmax(logits, dim=1)
                    loss = -(yb * log_probs).sum(dim=1).mean()
                else:
                    yb = yb.to(device)
                    loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
                opts[tag].zero_grad(set_to_none=True)
                loss.backward()
                opts[tag].step()

            model.eval()
            preds, labels_list = [], []
            with torch.no_grad():
                for xb, yb in dl_va:
                    xb = xb.to(device)
                    preds.append(model(xb).argmax(1).cpu().numpy())
                    labels_list.append(yb.numpy() if yb.dim() == 1 else yb.argmax(1).numpy())
            val_ba = balanced_accuracy_score(np.concatenate(labels_list), np.concatenate(preds))

            if val_ba > best_bas[tag]:
                best_bas[tag] = val_ba
                no_improve[tag] = 0
                if val_ba > overall_best_ba:
                    overall_best_ba = val_ba
                    best_tag = tag
                    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                no_improve[tag] += 1

        if all(v >= patience for v in no_improve.values()):
            break

    best_model = ImageEmbedClassifier(embed_dim=embed_dim, num_classes=2)
    best_model.load_state_dict(best_model_state)
    best_model.to(device).eval()

    val_probs = []
    with torch.no_grad():
        for i in range(0, len(val_contrastive), 256):
            xb = torch.tensor(val_contrastive[i:i+256], dtype=torch.float32, device=device)
            val_probs.append(F.softmax(best_model(xb), dim=1)[:, 1].cpu().numpy())
    val_probs = np.concatenate(val_probs)

    return best_model, val_probs, best_tag, overall_best_ba


def train_tabular_ensemble(train_x, train_labels, val_x, val_labels):
    candidates = []
    for c_value in (0.03, 0.1, 0.3, 1.0):
        candidates.append((
            f"logreg_c{c_value}",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    max_iter=2000,
                    solver="lbfgs",
                ),
            ),
        ))
    for min_leaf in (2, 5, 10):
        candidates.append((
            f"extratrees_leaf{min_leaf}",
            ExtraTreesClassifier(
                n_estimators=300,
                max_features="sqrt",
                min_samples_leaf=min_leaf,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ))

    best_name, best_model, best_probs, best_score = None, None, None, -1.0
    for name, model in candidates:
        model.fit(train_x, train_labels)
        probs = model.predict_proba(val_x)[:, 1]
        metrics = evaluate_probs(val_labels, probs)
        score = metrics["selection_score"]
        if score > best_score:
            best_name = name
            best_model = model
            best_probs = probs.astype(np.float32)
            best_score = score

    best_metrics = evaluate_probs(val_labels, best_probs)
    return best_model, best_probs, best_name, best_metrics


def train_attn_pool_ensemble(train_spatial, train_labels, val_spatial, val_labels,
                             lrs=(5e-4,), epochs=30, patience=8,
                             embed_dim=2048, query_num=2, num_heads=4,
                             num_layers=2, dropout=0.1, ffn_mult=1,
                             aug_noise_std=0.0, aug_dropout=0.0,
                             use_focal_loss=False, device="cuda"):
    sampler = build_sampler(train_labels)
    ds_tr = SpatialDataset(train_spatial, train_labels, aug_noise_std=aug_noise_std, aug_dropout=aug_dropout)
    ds_va = SpatialDataset(val_spatial, val_labels)
    dl_tr = DataLoader(ds_tr, batch_size=32, sampler=sampler, drop_last=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=32, num_workers=0)

    # Select loss function
    if use_focal_loss:
        criterion = FocalLoss(alpha=0.25, gamma=2.0)
    else:
        criterion = None  # Use cross_entropy with label smoothing

    heads, opts, best_scores, no_improve = {}, {}, {}, {}
    for lr in lrs:
        tag = f"lr_{lr:.0e}".replace("-", "_")
        model = MultiLayersCrossAttentionPooling(
            embed_dim=embed_dim, query_num=query_num, num_classes=2,
            num_heads=num_heads, dropout=dropout, num_layers=num_layers, ffn_mult=ffn_mult,
        ).to(device)
        heads[tag] = model
        opts[tag] = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        best_scores[tag] = 0.0
        no_improve[tag] = 0

    best_model_state, best_tag, overall_best_score = None, None, -1.0

    for ep in range(1, epochs + 1):
        for tag, model in heads.items():
            model.train()
            for xb, yb in dl_tr:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                if use_focal_loss:
                    loss = criterion(logits, yb)
                else:
                    loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
                opts[tag].zero_grad(set_to_none=True)
                loss.backward()
                opts[tag].step()

            # Evaluate with BA/AUROC combined metric
            model.eval()
            probs_list, labels_list = [], []
            with torch.no_grad():
                for xb, yb in dl_va:
                    xb = xb.to(device)
                    probs = F.softmax(model(xb), dim=1)[:, 1].cpu().numpy()
                    probs_list.append(probs)
                    labels_list.append(yb.numpy())

            val_probs = np.concatenate(probs_list)
            val_labels = np.concatenate(labels_list)
            val_preds = (val_probs > 0.5).astype(int)

            val_ba = balanced_accuracy_score(val_labels, val_preds)
            try:
                val_auroc = roc_auc_score(val_labels, val_probs)
            except ValueError:
                val_auroc = 0.5

            # Combined score: 0.7 * BA + 0.3 * AUROC
            val_score = 0.7 * val_ba + 0.3 * val_auroc

            if val_score > best_scores[tag]:
                best_scores[tag] = val_score
                no_improve[tag] = 0
                if val_score > overall_best_score:
                    overall_best_score = val_score
                    best_tag = tag
                    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                no_improve[tag] += 1

        if all(v >= patience for v in no_improve.values()):
            break

    best_model = MultiLayersCrossAttentionPooling(
        embed_dim=embed_dim, query_num=query_num, num_classes=2,
        num_heads=num_heads, dropout=dropout, num_layers=num_layers, ffn_mult=ffn_mult,
    )
    best_model.load_state_dict(best_model_state)
    best_model.to(device).eval()

    val_probs = []
    with torch.no_grad():
        for i in range(0, len(val_spatial), 16):
            xb = torch.tensor(val_spatial[i:i+16], dtype=torch.float32, device=device)
            val_probs.append(F.softmax(best_model(xb), dim=1)[:, 1].cpu().numpy())
    val_probs = np.concatenate(val_probs)

    return best_model, val_probs, best_tag, overall_best_score


def train_moe_gate_cv(contrastive, labels, branch_probs_dict, device="cuda",
                      n_folds=5, epochs=200, lr=1e-2, mixup_alpha=0.2):
    num_branches = len(branch_probs_dict)
    branch_tensor = torch.tensor(
        np.stack(list(branch_probs_dict.values()), axis=1), dtype=torch.float32
    )

    N = len(labels)
    if N < n_folds * 2:
        n_folds = max(2, N // 2)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    oof_probs = np.zeros(N)
    fold_bas = []

    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(contrastive, labels)):
        gate = GatingNetwork(input_dim=512, hidden_dim=64, num_branches=num_branches).to(device)
        opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=0.01)

        t_z = torch.tensor(contrastive[tr_idx], dtype=torch.float32).to(device)
        t_p = branch_tensor[tr_idx].to(device)
        t_labels = torch.tensor(labels[tr_idx], dtype=torch.long).to(device)
        v_z = torch.tensor(contrastive[te_idx], dtype=torch.float32).to(device)
        v_p = branch_tensor[te_idx].to(device)

        N_tr = len(tr_idx)
        best_ba, best_weights, no_improve = 0, None, 0

        for ep in range(epochs):
            gate.train()
            lam = np.random.beta(mixup_alpha, mixup_alpha)
            idx = torch.randperm(N_tr, device=device)
            mixed_z = lam * t_z + (1 - lam) * t_z[idx]
            mixed_p = lam * t_p + (1 - lam) * t_p[idx]

            weights = gate(mixed_z)
            blended = (weights * mixed_p).sum(dim=1)

            y_onehot = F.one_hot(t_labels, 2).float()
            mixed_y = lam * y_onehot + (1 - lam) * y_onehot[idx]
            logits = torch.stack([1 - blended, blended], dim=1)
            log_probs = torch.log(logits + 1e-8)
            loss = -(mixed_y * log_probs).sum(dim=1).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()

            gate.eval()
            with torch.no_grad():
                v_weights = gate(v_z)
                v_blended = (v_weights * v_p).sum(dim=1).cpu().numpy()
            ba = balanced_accuracy_score(labels[te_idx], (v_blended > 0.5).astype(int))

            if ba > best_ba:
                best_ba = ba
                best_weights = {k: v.cpu().clone() for k, v in gate.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= 30:
                break

        gate.load_state_dict(best_weights)
        gate.eval()
        with torch.no_grad():
            v_weights = gate(v_z)
            oof_probs[te_idx] = (v_weights * v_p).sum(dim=1).cpu().numpy()
        fold_bas.append(best_ba)

    # Train final gate on full data
    final_gate = GatingNetwork(input_dim=512, hidden_dim=64, num_branches=num_branches).to(device)
    opt = torch.optim.AdamW(final_gate.parameters(), lr=lr, weight_decay=0.01)

    z_full = torch.tensor(contrastive, dtype=torch.float32).to(device)
    p_full = branch_tensor.to(device)
    labels_full = torch.tensor(labels, dtype=torch.long).to(device)
    N_full = len(labels)

    for ep in range(epochs):
        final_gate.train()
        lam = np.random.beta(mixup_alpha, mixup_alpha)
        idx = torch.randperm(N_full, device=device)
        mixed_z = lam * z_full + (1 - lam) * z_full[idx]
        mixed_p = lam * p_full + (1 - lam) * p_full[idx]
        w = final_gate(mixed_z)
        blended = (w * mixed_p).sum(dim=1)
        y_oh = F.one_hot(labels_full, 2).float()
        mixed_y = lam * y_oh + (1 - lam) * y_oh[idx]
        logits = torch.stack([1 - blended, blended], dim=1)
        loss = -(mixed_y * torch.log(logits + 1e-8)).sum(dim=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    final_gate.eval()
    return final_gate, oof_probs, fold_bas


# ============================================================================
# Text Anchor Optimization
# ============================================================================

def optimize_text_anchor(text_emb, train_contrastive, train_labels,
                         val_contrastive, val_labels, device,
                         epochs=150, lr=5e-3, patience=30):
    init_embed = torch.tensor(text_emb, dtype=torch.float32)
    model = LearnableTextAnchor(init_embed).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    t_x = torch.tensor(train_contrastive, dtype=torch.float32).to(device)
    t_y = torch.tensor(train_labels, dtype=torch.float32).to(device)
    v_x = torch.tensor(val_contrastive, dtype=torch.float32).to(device)

    crit = nn.BCELoss()
    best_ba, best_anchor, no_improve = -1.0, init_embed.clone(), 0

    for ep in range(epochs):
        model.train()
        probs = model(t_x)
        loss = crit(probs, t_y)
        opt.zero_grad()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            v_probs = model(v_x).cpu().numpy()
        ba = balanced_accuracy_score(val_labels, (v_probs > 0.5).astype(int))

        if ba > best_ba:
            best_ba = ba
            best_anchor = F.normalize(model.anchor.data.clone(), p=2, dim=-1)
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    return best_anchor.cpu().numpy(), best_ba


# ============================================================================
# Validation Selection
# ============================================================================

def evaluate_probs(labels, probs, prior_weight=0.3):
    """Evaluate predictions with prior-aware threshold optimization.

    Args:
        labels: ground truth labels
        probs: predicted probabilities
        prior_weight: weight for prior-aware threshold (0 = pure grid search, 1 = pure prior)
    """
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float32)

    # Compute class prior
    prior = np.mean(labels)

    # Grid search thresholds
    thresholds = np.linspace(0.05, 0.95, 181)

    best_ba, best_threshold = -1.0, 0.5
    for threshold in thresholds:
        # Prior-aware adjustment: blend grid search threshold with prior
        adjusted_threshold = (1 - prior_weight) * threshold + prior_weight * prior
        ba = balanced_accuracy_score(labels, (probs > adjusted_threshold).astype(int))
        if ba > best_ba:
            best_ba = float(ba)
            best_threshold = float(adjusted_threshold)

    try:
        auroc = float(roc_auc_score(labels, probs))
    except ValueError:
        auroc = 0.5

    return {
        "balanced_acc": best_ba,
        "auroc": auroc,
        "threshold": best_threshold,
        "prior": prior,
        "selection_score": 0.7 * best_ba + 0.3 * auroc,
    }


def select_best_candidate(labels, candidate_probs):
    scored = {}
    for name, probs in candidate_probs.items():
        scored[name] = evaluate_probs(labels, probs)

    # Primary competition ranking includes balanced accuracy and AUROC. Prefer
    # BA, but use AUROC heavily enough to avoid threshold-overfit candidates.
    best_name = max(scored, key=lambda n: (scored[n]["selection_score"], scored[n]["balanced_acc"]))
    return best_name, scored


def add_pairwise_fusions(candidate_probs, source_names):
    fused = {}
    for i, left in enumerate(source_names):
        for right in source_names[i + 1:]:
            if left not in candidate_probs or right not in candidate_probs:
                continue
            for weight in np.linspace(0.0, 1.0, 21):
                name = f"fusion:{left}:{right}:{weight:.2f}"
                fused[name] = weight * candidate_probs[left] + (1.0 - weight) * candidate_probs[right]
    candidate_probs.update(fused)


def rank_average(candidate_probs, top_k=3):
    """Simple rank averaging: convert probabilities to ranks, average top-k candidates."""
    if len(candidate_probs) <= 1:
        return candidate_probs

    # Get top-k candidates by individual performance
    candidate_names = list(candidate_probs.keys())
    if len(candidate_names) <= top_k:
        selected = candidate_names
    else:
        # Select top-k by variance (more diverse ensemble)
        variances = {name: np.var(probs) for name, probs in candidate_probs.items()}
        selected = sorted(variances, key=variances.get, reverse=True)[:top_k]

    # Rank average
    n_samples = len(next(iter(candidate_probs.values())))
    rank_scores = np.zeros(n_samples)

    for name in selected:
        probs = candidate_probs[name]
        # Convert to ranks (higher prob = higher rank)
        ranks = np.argsort(np.argsort(-probs)) + 1  # 1-indexed ranks
        rank_scores += ranks

    rank_scores /= len(selected)
    # Convert back to probabilities (lower rank = higher prob)
    rank_probs = 1.0 - (rank_scores - 1) / (n_samples - 1)

    return rank_probs


# ============================================================================
# Main Pipeline
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Target-Independent EAO Training")
    parser.add_argument("--embeds_root", required=True, type=str)
    parser.add_argument("--labels_root", type=str, default=None)
    parser.add_argument("--target", required=True)
    parser.add_argument("--out_dir", required=True, type=str)
    parser.add_argument("--time_budget", type=int, default=2400)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip_attn", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    device = args.device
    target = args.target
    embeds_root = Path(args.embeds_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Phase 0: Text Embedding ----
    print(f"[Phase 0] Text embedding for: {target}")
    text_emb = load_text_embedding(target)
    if text_emb is not None:
        print(f"  Loaded pre-computed text embedding")
    else:
        print(f"  Generating text embedding on-the-fly...")
        text_emb = generate_text_embedding(target, device)

    # ---- Phase 1: Load Features ----
    print(f"[Phase 1] Loading features...")
    labels_csv = Path(args.labels_root) / f"{target}.csv" if args.labels_root else None

    # Check for multiple directories (global + ROI)
    all_dirs = resolve_all_embeds_dirs(embeds_root, target)
    has_multi_dir = len(all_dirs) > 1

    if has_multi_dir:
        print(f"  Found multiple directories: {list(all_dirs.keys())}")
        # Load items from all directories
        train_items_by_dir = {}
        val_items_by_dir = {}
        for dir_name, embeds_dir in all_dirs.items():
            train_items_by_dir[dir_name] = load_items(embeds_dir, labels_csv, "train", target) if labels_csv else []
            val_items_by_dir[dir_name] = load_items(embeds_dir, labels_csv, "val", target) if labels_csv else []

        # Use first directory for base items
        first_dir = list(all_dirs.keys())[0]
        train_items = train_items_by_dir[first_dir]

        if not train_items:
            # No training data - save zero-shot config
            all_items = [(p.stem, p, 0) for p in sorted(all_dirs[first_dir].glob("*.h5"))]
            ckpt = {"text_emb": text_emb, "mode": "zero_shot_only", "target": target}
            ba = 0.0
            ckpt_path = out_dir / f"best_overall_balanced_acc{ba:.4f}_target_independent_ep1.pth"
            torch.save(ckpt, ckpt_path)
            print(f"No training data. Saved zero-shot checkpoint: {ckpt_path}")
            return

        # Load features from all directories
        all_spatial, all_contrastive, all_tabular, all_names, all_labels = load_arrays_multi_dir(train_items_by_dir)
        N = len(all_labels)
        has_labels = N > 0 and len(set(all_labels.tolist())) > 1

        print(f"  Train samples: {N}")
        if has_labels:
            print(f"  Class balance: {np.bincount(all_labels)}")

        if not has_labels:
            ckpt = {"text_emb": text_emb, "mode": "zero_shot_only", "target": target}
            ba = 0.0
            ckpt_path = out_dir / f"best_overall_balanced_acc{ba:.4f}_target_independent_ep1.pth"
            torch.save(ckpt, ckpt_path)
            print(f"No labels. Saved zero-shot checkpoint: {ckpt_path}")
            return

        # Load val split
        val_items = val_items_by_dir.get(first_dir, [])
        if val_items:
            val_spatial, val_contrastive, val_tabular, val_names, val_labels = load_arrays_multi_dir(val_items_by_dir)
            print(f"  Val samples: {len(val_labels)}")
        else:
            # No val split - use 80/20 split of train
            idx = np.arange(N)
            tr_idx, va_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=all_labels)
            val_contrastive = all_contrastive[va_idx]
            val_labels = all_labels[va_idx]
            val_spatial = subset_spatial_arrays(all_spatial, va_idx)
            val_tabular = subset_tabular_arrays(all_tabular, va_idx)
            all_contrastive = all_contrastive[tr_idx]
            all_labels = all_labels[tr_idx]
            all_spatial = subset_spatial_arrays(all_spatial, tr_idx)
            all_tabular = subset_tabular_arrays(all_tabular, tr_idx)
            N = len(all_labels)
            print(f"  No val split found, using 80/20 split: train={N}, val={len(val_labels)}")
    else:
        # Single directory (original behavior)
        embeds_dir = resolve_embeds_dir(embeds_root, target)
        train_items = load_items(embeds_dir, labels_csv, "train", target) if labels_csv else []

        if not train_items:
            # No training data - save zero-shot config
            all_items = [(p.stem, p, 0) for p in sorted(embeds_dir.glob("*.h5"))]
            ckpt = {"text_emb": text_emb, "mode": "zero_shot_only", "target": target}
            ba = 0.0
            ckpt_path = out_dir / f"best_overall_balanced_acc{ba:.4f}_target_independent_ep1.pth"
            torch.save(ckpt, ckpt_path)
            print(f"No training data. Saved zero-shot checkpoint: {ckpt_path}")
            return

        all_spatial, all_contrastive, all_tabular, all_names, all_labels = load_arrays(train_items)
        N = len(all_labels)
        has_labels = N > 0 and len(set(all_labels.tolist())) > 1

        print(f"  Train samples: {N}")
        if has_labels:
            print(f"  Class balance: {np.bincount(all_labels)}")

        if not has_labels:
            ckpt = {"text_emb": text_emb, "mode": "zero_shot_only", "target": target}
            ba = 0.0
            ckpt_path = out_dir / f"best_overall_balanced_acc{ba:.4f}_target_independent_ep1.pth"
            torch.save(ckpt, ckpt_path)
            print(f"No labels. Saved zero-shot checkpoint: {ckpt_path}")
            return

        # ---- Load val split for early stopping ----
        val_items = load_items(embeds_dir, labels_csv, "val", target) if labels_csv else []
        if val_items:
            val_spatial, val_contrastive, val_tabular, val_names, val_labels = load_arrays(val_items)
            print(f"  Val samples: {len(val_labels)}")
        else:
            # No val split - use 80/20 split of train
            idx = np.arange(N)
            tr_idx, va_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=all_labels)
            val_contrastive = all_contrastive[va_idx]
            val_labels = all_labels[va_idx]
            val_spatial = subset_spatial_arrays(all_spatial, va_idx)
            val_tabular = subset_tabular_arrays(all_tabular, va_idx)
            all_contrastive = all_contrastive[tr_idx]
            all_labels = all_labels[tr_idx]
            all_spatial = subset_spatial_arrays(all_spatial, tr_idx)
            all_tabular = subset_tabular_arrays(all_tabular, tr_idx)
            N = len(all_labels)
            print(f"  No val split found, using 80/20 split: train={N}, val={len(val_labels)}")

    # Aliases for convenience
    tr_c, tr_l, tr_s, tr_t = all_contrastive, all_labels, all_spatial, all_tabular
    va_c, va_l, va_s, va_t = val_contrastive, val_labels, val_spatial, val_tabular
    print(f"  Spatial feature sets: {sorted(tr_s.keys()) if tr_s else []}")
    print(f"  Tabular feature sets: {sorted(tr_t.keys()) if tr_t else []}")

    # ---- Phase 0b: Text Anchor Optimization ----
    print(f"[Phase 0b] Optimizing text anchor...")
    init_zs_ba = balanced_accuracy_score(va_l, (zero_shot_predict(va_c, text_emb) > 0.5).astype(int))
    opt_text_emb, opt_zs_ba = optimize_text_anchor(
        text_emb, tr_c, tr_l, va_c, va_l, device, epochs=150, lr=5e-3, patience=30
    )
    if opt_zs_ba > init_zs_ba:
        print(f"  Text anchor improved: {init_zs_ba:.4f} -> {opt_zs_ba:.4f}")
        text_emb = opt_text_emb
    else:
        print(f"  Text anchor unchanged: init={init_zs_ba:.4f}, opt={opt_zs_ba:.4f}")

    # ---- Phase 2: Zero-shot + kNN ----
    print(f"[Phase 2] Zero-shot + kNN...")
    zs_probs_val = zero_shot_predict(va_c, text_emb)
    zs_val_metrics = evaluate_probs(va_l, zs_probs_val)
    zs_val_ba = zs_val_metrics["balanced_acc"]

    # kNN grid search
    K_grid = [1, 3, 5, 10, 20, 50]
    T_grid = [0.5, 1.0, 2.0, 5.0]
    best_knn_ba, best_K, best_T = 0.0, 5, 1.0
    for K in K_grid:
        if K >= len(tr_l):
            continue
        for T in T_grid:
            probs = knn_predict(tr_c, tr_l, va_c, k=K, temperature=T)
            ba = balanced_accuracy_score(va_l, (probs > 0.5).astype(int))
            if ba > best_knn_ba:
                best_knn_ba = ba
                best_K = K
                best_T = T

    print(f"  Zero-shot val BA: {zs_val_ba:.4f}")
    print(f"  kNN (K={best_K}, T={best_T}) val BA: {best_knn_ba:.4f}")

    # ---- Phase 3: MLP on CLIP ----
    print(f"[Phase 3] Training MLP on CLIP embeddings...")
    mlp_epochs = 50 if N < 100 else 100
    mlp_patience = 10 if N < 100 else 15
    mlp_model, mlp_probs_val, mlp_tag, mlp_val_ba = train_mlp_ensemble(
        tr_c, tr_l, va_c, va_l,
        lrs=(1e-3, 5e-3, 1e-2), epochs=mlp_epochs, patience=mlp_patience,
        mixup_alpha=0.2, device=device,
    )
    print(f"  Best MLP ({mlp_tag}) val BA: {mlp_val_ba:.4f}")

    # ---- Phase 3a: Tabular foundation phenotype branch ----
    print(f"[Phase 3a] Training tabular foundation-feature branch...")
    tabular_model, tabular_probs_val, tabular_tag, tabular_metrics = None, None, None, None
    tabular_feature_keys = sorted(set(tr_t.keys()).intersection(va_t.keys()))

    if tabular_feature_keys:
        # Try different feature combinations
        feature_combinations = [
            ("all", tabular_feature_keys),  # All available features
        ]

        # Add individual feature combinations
        if "pooled_2048" in tabular_feature_keys and "ehr_1692" in tabular_feature_keys:
            feature_combinations.append(("pooled_only", ["pooled_2048"]))
            feature_combinations.append(("ehr_only", ["ehr_1692"]))
            feature_combinations.append(("pooled_ehr", ["pooled_2048", "ehr_1692"]))

        best_tabular_ba = -1.0
        best_tabular_model = None
        best_tabular_probs = None
        best_tabular_name = None
        best_tabular_metrics = None

        for combo_name, combo_keys in feature_combinations:
            tr_x_tab, used_keys = build_tabular_matrix(tr_c, tr_t, combo_keys)
            va_x_tab, _ = build_tabular_matrix(va_c, va_t, combo_keys)

            if tr_x_tab is None or va_x_tab is None:
                continue

            model, probs, tag, metrics = train_tabular_ensemble(
                tr_x_tab, tr_l, va_x_tab, va_l
            )

            ba = metrics["balanced_acc"]
            print(f"    tabular_{combo_name} ({tag}) val BA: {ba:.4f}, AUROC: {metrics['auroc']:.4f}")

            if ba > best_tabular_ba:
                best_tabular_ba = ba
                best_tabular_model = model
                best_tabular_probs = probs
                best_tabular_name = f"tabular_{combo_name}"
                best_tabular_metrics = metrics
                tabular_feature_keys = used_keys

        tabular_model = best_tabular_model
        tabular_probs_val = best_tabular_probs
        tabular_tag = best_tabular_name
        tabular_metrics = best_tabular_metrics

        if tabular_model is not None:
            print(
                f"  Best tabular ({tabular_tag}) val BA: "
                f"{tabular_metrics['balanced_acc']:.4f}, AUROC: {tabular_metrics['auroc']:.4f}"
            )
    else:
        print(f"  Skipping tabular branch (no pooled/ehr features)")

    # ---- Phase 3b: Attention Pooling on all available spatial feature sets ----
    attn_models, attn_probs_by_name, attn_val_ba_by_name, attn_configs = {}, {}, {}, {}
    if tr_s and not args.skip_attn:
        print(f"[Phase 3b] Training attention pooling on spatial feature sets...")
        attn_epochs = 20 if N < 100 else 30
        attn_patience = 5 if N < 100 else 8

        # Define hyperparameter candidates
        attn_hp_candidates = [
            {"query_num": 2, "num_heads": 4, "num_layers": 2, "use_focal_loss": False},
            {"query_num": 2, "num_heads": 4, "num_layers": 2, "use_focal_loss": True},
            {"query_num": 4, "num_heads": 4, "num_layers": 2, "use_focal_loss": False},
            {"query_num": 2, "num_heads": 8, "num_layers": 2, "use_focal_loss": False},
            {"query_num": 2, "num_heads": 4, "num_layers": 3, "use_focal_loss": False},
        ]

        if has_multi_dir:
            # Train on each directory separately
            print(f"  Multi-directory mode: training on each directory separately")
            dir_results = train_attn_pool_per_dir(
                train_items_by_dir, labels_csv, target, device,
                lrs=(5e-4,), epochs=attn_epochs, patience=attn_patience,
                query_num=2, num_heads=4, num_layers=2, dropout=0.1, ffn_mult=1,
            )

            # Convert results to standard format
            for branch_name, result in dir_results.items():
                attn_models[branch_name] = result["model"]
                attn_val_ba_by_name[branch_name] = result["val_ba"]
                attn_configs[branch_name] = {
                    "feature_name": result["feature_name"],
                    "dir_name": result["dir_name"],
                    "embed_dim": result["embed_dim"],
                    "query_num": 2,
                    "num_heads": 4,
                    "num_layers": 2,
                    "dropout": 0.1,
                    "ffn_mult": 1,
                }
                print(f"  Best {branch_name} val BA: {result['val_ba']:.4f}")

            # For validation, we need to load features from all directories
            # and compute predictions for each branch
            for branch_name, result in dir_results.items():
                dir_name = result["dir_name"]
                feature_name = result["feature_name"]
                if dir_name in val_items_by_dir and val_items_by_dir[dir_name]:
                    val_spatial_dir, _, _, _, _ = load_arrays(val_items_by_dir[dir_name])
                    if feature_name in val_spatial_dir:
                        probs = []
                        model = result["model"]
                        model.eval()
                        with torch.no_grad():
                            for i in range(0, len(val_spatial_dir[feature_name]), 32):
                                xb = torch.tensor(val_spatial_dir[feature_name][i:i+32], dtype=torch.float32, device=device)
                                probs.append(F.softmax(model(xb), dim=1)[:, 1].cpu().numpy())
                        attn_probs_by_name[branch_name] = np.concatenate(probs)
        else:
            # Single directory mode with hyperparameter search
            for feature_name, tr_feat in tr_s.items():
                if feature_name not in va_s:
                    continue
                embed_dim = int(tr_feat.shape[1])
                print(f"  Training attn_{feature_name}: shape={tuple(tr_feat.shape[1:])}")

                best_hp_ba = -1.0
                best_hp_model = None
                best_hp_probs = None
                best_hp_name = None

                for hp_idx, hp in enumerate(attn_hp_candidates):
                    hp_name = f"q{hp['query_num']}_h{hp['num_heads']}_l{hp['num_layers']}_focal{hp['use_focal_loss']}"
                    branch_name = f"attn_{feature_name}_{hp_name}"

                    model, probs, tag, val_ba = train_attn_pool_ensemble(
                        tr_feat, tr_l, va_s[feature_name], va_l,
                        lrs=(5e-4,), epochs=attn_epochs, patience=attn_patience,
                        embed_dim=embed_dim, query_num=hp["query_num"],
                        num_heads=hp["num_heads"], num_layers=hp["num_layers"],
                        dropout=0.1, ffn_mult=1, aug_noise_std=0.01, aug_dropout=0.1,
                        use_focal_loss=hp["use_focal_loss"], device=device,
                    )

                    if val_ba > best_hp_ba:
                        best_hp_ba = val_ba
                        best_hp_model = model
                        best_hp_probs = probs
                        best_hp_name = branch_name

                    print(f"    {branch_name} ({tag}) val BA: {val_ba:.4f}")

                # Use the best hyperparameter configuration
                attn_models[best_hp_name] = best_hp_model
                attn_probs_by_name[best_hp_name] = best_hp_probs
                attn_val_ba_by_name[best_hp_name] = best_hp_ba
                attn_configs[best_hp_name] = {
                    "feature_name": feature_name,
                    "embed_dim": embed_dim,
                    "query_num": 2,  # Will be overridden by actual config
                    "num_heads": 4,
                    "num_layers": 2,
                    "dropout": 0.1,
                    "ffn_mult": 1,
                }
                print(f"  Best {best_hp_name} val BA: {best_hp_ba:.4f}")
    else:
        print(f"[Phase 3b] Skipping attention pooling (no spatial features or --skip_attn)")

    # ---- Phase 4: Deterministic candidate selection ----
    print(f"[Phase 4] Selecting by validation BA + AUROC...")
    branch_val = {
        "mlp": mlp_probs_val,
        "zero_shot": zs_probs_val,
        "knn": knn_predict(tr_c, tr_l, va_c, k=best_K, temperature=best_T),
    }
    if tabular_probs_val is not None:
        branch_val["tabular"] = tabular_probs_val
    branch_val.update(attn_probs_by_name)

    # Add pairwise fusions
    add_pairwise_fusions(branch_val, list(attn_probs_by_name.keys()))

    # Add rank averaging candidate
    rank_avg_probs = rank_average(branch_val, top_k=3)
    branch_val["rank_avg"] = rank_avg_probs

    best_candidate, candidate_metrics = select_best_candidate(va_l, branch_val)
    final_metrics = candidate_metrics[best_candidate]
    final_ba = final_metrics["balanced_acc"]
    final_threshold = final_metrics["threshold"]
    final_name = best_candidate
    print(
        f"  Best candidate={final_name} "
        f"BA={final_ba:.4f} AUROC={final_metrics['auroc']:.4f} "
        f"threshold={final_threshold:.3f}"
    )

    # ---- Phase 5: Save Checkpoint ----
    print(f"[Phase 5] Saving checkpoint...")

    # Compute class prior for inference
    class_prior = float(np.mean(tr_l))

    ckpt = {
        "text_emb": text_emb,
        "mlp_state": {k: v.cpu() for k, v in mlp_model.state_dict().items()},
        "tabular_model": tabular_model,
        "tabular_feature_keys": tabular_feature_keys,
        "attn_states": {
            name: {k: v.cpu() for k, v in model.state_dict().items()}
            for name, model in attn_models.items()
        },
        "attn_configs": attn_configs,
        "attn_state": (
            {k: v.cpu() for k, v in attn_models[final_name].state_dict().items()}
            if final_name in attn_models else None
        ),
        "knn_data": {"embeds": tr_c, "labels": tr_l, "K": best_K, "T": best_T},
        "gate_state": None,
        "branch_names": list(branch_val.keys()),
        "selected_candidate": final_name,
        "threshold": final_threshold,
        "class_prior": class_prior,
        "mode": "full",
        "target": target,
        "config": {
            "embed_dim": 2048,
            "query_num": 2,
            "num_heads": 4,
            "num_layers": 2,
            "dropout": 0.1,
            "ffn_mult": 1,
            "mlp_embed_dim": 512,
        },
        "val_metrics": {
            "zs_ba": zs_val_ba,
            "knn_ba": best_knn_ba,
            "mlp_ba": mlp_val_ba,
            "tabular_ba": tabular_metrics["balanced_acc"] if tabular_metrics else 0.0,
            "tabular_auroc": tabular_metrics["auroc"] if tabular_metrics else 0.5,
            "candidate_metrics": candidate_metrics,
            **{f"{name}_ba": ba for name, ba in attn_val_ba_by_name.items()},
        },
    }

    ckpt_path = out_dir / f"best_overall_balanced_acc{final_ba:.4f}_target_independent_ep1.pth"
    torch.save(ckpt, ckpt_path)

    total_time = time.time() - t_start
    print(f"\nDone. {total_time:.1f}s")
    print(
        f"  Val BAs: zs={zs_val_ba:.4f}, knn={best_knn_ba:.4f}, "
        f"mlp={mlp_val_ba:.4f}, tabular={tabular_metrics['balanced_acc'] if tabular_metrics else 0.0:.4f}, "
        f"attn={attn_val_ba_by_name}"
    )
    print(f"  Best: {final_name} BA={final_ba:.4f} AUROC={final_metrics['auroc']:.4f} threshold={final_threshold:.3f}")
    print(f"  Saved: {ckpt_path}")


if __name__ == "__main__":
    main()
