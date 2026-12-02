"""
Target-Independent EAO Inference for CVPR 2026 3D CT Competition.

This script loads a checkpoint saved by run_EAO.py and runs inference
on test features. It produces predictions in the official format.

Usage:
    python cvpr26_inference_EAO.py \
        --embeds_root /path/to/embeddings \
        --labels_root /path/to/labels \
        --target splenomegaly \
        --split val \
        --ckpt_dir /path/to/results
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit as sigmoid
from sklearn.metrics import balanced_accuracy_score


# ============================================================================
# Model Definitions (must match run_EAO.py exactly)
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


def build_tabular_matrix(contrastive, tabular_arrays, feature_keys):
    parts = [contrastive]
    for key in feature_keys:
        if key not in tabular_arrays:
            return None
        arr = tabular_arrays[key]
        parts.append(arr.reshape(arr.shape[0], -1))
    return np.concatenate(parts, axis=1).astype(np.float32)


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


def load_arrays_multi_dir(items_by_dir):
    """Load features from multiple directories (e.g., global + ROI)."""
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


def predict_mlp(mlp_state, config, test_contrastive, device):
    mlp_model = ImageEmbedClassifier(
        embed_dim=config.get("mlp_embed_dim", 512), num_classes=2
    )
    mlp_model.load_state_dict(mlp_state)
    mlp_model.to(device).eval()
    probs_list = []
    with torch.no_grad():
        for i in range(0, len(test_contrastive), 256):
            xb = torch.tensor(test_contrastive[i:i+256], dtype=torch.float32, device=device)
            probs_list.append(F.softmax(mlp_model(xb), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs_list)


def predict_attn(attn_state, config, spatial, device):
    attn_head = MultiLayersCrossAttentionPooling(
        embed_dim=config.get("embed_dim", 2048),
        query_num=config.get("query_num", 2),
        num_classes=2,
        num_heads=config.get("num_heads", 4),
        dropout=config.get("dropout", 0.1),
        num_layers=config.get("num_layers", 2),
        ffn_mult=config.get("ffn_mult", 1),
    )
    attn_head.load_state_dict(attn_state)
    attn_head.to(device).eval()
    probs_list = []
    with torch.no_grad():
        for i in range(0, len(spatial), 32):
            xb = torch.tensor(spatial[i:i+32], dtype=torch.float32, device=device)
            probs_list.append(F.softmax(attn_head(xb), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs_list)


def resolve_selected_probs(selected_candidate, branch_probs):
    if selected_candidate in branch_probs:
        return branch_probs[selected_candidate]
    if isinstance(selected_candidate, str) and selected_candidate.startswith("fusion:"):
        _, left, right, weight = selected_candidate.split(":")
        weight = float(weight)
        if left in branch_probs and right in branch_probs:
            return weight * branch_probs[left] + (1.0 - weight) * branch_probs[right]
    return None


# ============================================================================
# Select Best Checkpoint
# ============================================================================

def select_best_ckpt(ckpt_dir):
    ckpt_files = [f for f in os.listdir(ckpt_dir) if f.endswith(".pth")]
    if not ckpt_files:
        raise ValueError(f"No checkpoint files found in {ckpt_dir}")

    ckpt_files_acc = []
    for x in ckpt_files:
        try:
            if 'balanced_acc' in x:
                score_str = x.split('balanced_acc')[-1].split('_')[0]
            else:
                score_str = x.split('best_overall_')[-1].split('_')[0]
            ckpt_files_acc.append(float(score_str))
        except (ValueError, IndexError):
            ckpt_files_acc.append(-1.0)

    max_idx = np.argmax(ckpt_files_acc)
    best_ckpt = ckpt_files[max_idx]
    print(f"Selected best checkpoint: {best_ckpt} with score {ckpt_files_acc[max_idx]:.4f}")
    return best_ckpt


# ============================================================================
# Main Inference Pipeline
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description="Target-Independent EAO Inference")
    ap.add_argument("--embeds_root", required=True, type=str)
    ap.add_argument("--labels_root", type=str, default=None)
    ap.add_argument("--target", required=True)
    ap.add_argument("--split", type=str, default="val")
    ap.add_argument("--ckpt_dir", required=True, type=str)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = args.device
    target = args.target
    embeds_root = Path(args.embeds_root)
    ckpt_dir = Path(args.ckpt_dir)

    # Load checkpoint
    ckpt_name = select_best_ckpt(str(ckpt_dir))
    ckpt_path = ckpt_dir / ckpt_name
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    mode = ckpt.get("mode", "full")

    # Load test features
    labels_csv = Path(args.labels_root) / f"{target}.csv" if args.labels_root else None

    # Check for multiple directories (global + ROI)
    all_dirs = resolve_all_embeds_dirs(embeds_root, target)
    has_multi_dir = len(all_dirs) > 1

    if has_multi_dir:
        print(f"  Found multiple directories: {list(all_dirs.keys())}")
        # Load items from all directories
        test_items_by_dir = {}
        for dir_name, embeds_dir in all_dirs.items():
            test_items_by_dir[dir_name] = load_items(embeds_dir, labels_csv, args.split, target)

        # Use first directory for base items
        first_dir = list(all_dirs.keys())[0]
        test_items = test_items_by_dir[first_dir]

        if not test_items:
            print(f"No test items found for {target} in {args.split} split")
            return

        test_spatial, test_contrastive, test_tabular, test_names, test_labels = load_arrays_multi_dir(test_items_by_dir)
    else:
        # Single directory (original behavior)
        embeds_dir = resolve_embeds_dir(embeds_root, target)
        test_items = load_items(embeds_dir, labels_csv, args.split, target)

        if not test_items:
            print(f"No test items found for {target} in {args.split} split")
            return

        test_spatial, test_contrastive, test_tabular, test_names, test_labels = load_arrays(test_items)

    print(f"  Test: {len(test_names)} samples")
    print(f"  Spatial feature sets: {sorted(test_spatial.keys()) if test_spatial else []}")
    print(f"  Tabular feature sets: {sorted(test_tabular.keys()) if test_tabular else []}")

    # ---- Zero-shot predictions (always available) ----
    text_emb = ckpt["text_emb"]
    zs_probs = zero_shot_predict(test_contrastive, text_emb)

    if mode == "zero_shot_only":
        # No training was done - use zero-shot only
        print("  Mode: zero-shot only (no training data)")
        final_probs = zs_probs
        final_ba = 0.0
        if len(set(test_labels.tolist())) > 1:
            final_ba = balanced_accuracy_score(test_labels, (final_probs > 0.5).astype(int))
            print(f"  Zero-shot test BA: {final_ba:.4f}")
    else:
        # Full pipeline - reconstruct all branches
        text_emb = ckpt.get("text_emb", text_emb)
        text_anchor = ckpt.get("text_anchor", text_emb)
        config = ckpt.get("config", {})
        branch_names = ckpt.get("branch_names", [])
        threshold = ckpt.get("threshold", 0.5)
        selected_candidate = ckpt.get("selected_candidate", None)
        branch_probs = {}

        # Branch 1: Zero-shot (with optimized anchor)
        zs_probs = zero_shot_predict(test_contrastive, text_anchor)
        branch_probs["zero_shot"] = zs_probs

        # Branch 2: kNN
        knn_data = ckpt.get("knn_data", None)
        if knn_data and "knn" in branch_names:
            knn_probs = knn_predict(
                knn_data["embeds"], knn_data["labels"],
                test_contrastive, k=knn_data["K"], temperature=knn_data["T"]
            )
        else:
            knn_probs = zs_probs
        branch_probs["knn"] = knn_probs

        # Branch 3: MLP
        mlp_state = ckpt.get("mlp_state", None)
        if mlp_state and "mlp" in branch_names:
            mlp_probs = predict_mlp(mlp_state, config, test_contrastive, device)
        else:
            mlp_probs = zs_probs
        branch_probs["mlp"] = mlp_probs

        # Branch 3b: tabular foundation phenotype model
        tabular_model = ckpt.get("tabular_model", None)
        tabular_feature_keys = ckpt.get("tabular_feature_keys", [])
        if tabular_model is not None:
            tabular_x = build_tabular_matrix(test_contrastive, test_tabular, tabular_feature_keys)
            if tabular_x is not None:
                branch_probs["tabular"] = tabular_model.predict_proba(tabular_x)[:, 1]

        # Branch 4: Attention Pooling, new multi-feature checkpoint format
        attn_states = ckpt.get("attn_states", None)
        attn_configs = ckpt.get("attn_configs", {})
        if attn_states:
            for name, state in attn_states.items():
                attn_config = attn_configs.get(name, config)
                feature_name = attn_config.get("feature_name", "primary")
                if feature_name in test_spatial:
                    branch_probs[name] = predict_attn(
                        state, attn_config, test_spatial[feature_name], device
                    )

        # Backward-compatible single AttnPool checkpoint format
        attn_state = ckpt.get("attn_state", None)
        if attn_state and "attn" in branch_names and "primary" in test_spatial:
            branch_probs["attn"] = predict_attn(attn_state, config, test_spatial["primary"], device)

        final_probs = resolve_selected_probs(selected_candidate, branch_probs)
        if final_probs is None:
            attn_keys = [name for name in branch_probs if name.startswith("attn_") or name == "attn"]
            final_probs = branch_probs[attn_keys[0]] if attn_keys else mlp_probs

        # Compute metrics
        final_ba = 0.0
        if len(set(test_labels.tolist())) > 1:
            final_ba = balanced_accuracy_score(test_labels, (final_probs > threshold).astype(int))
            print(f"  Test BA (thresh={threshold:.2f}): {final_ba:.4f}")

    # ---- Output predictions CSV ----
    preds = (final_probs > ckpt.get("threshold", 0.5)).astype(int)

    rows = []
    for name, pred, p1, label in zip(test_names, preds, final_probs, test_labels):
        logit_1 = float(np.log(np.clip(p1, 1e-7, 1 - 1e-7)))
        logit_0 = float(np.log(np.clip(1 - p1, 1e-7, 1 - 1e-7)))
        rows.append({
            "filename": name,
            "label": int(label),
            "prediction": int(pred),
            "logit_class_0": logit_0,
            "logit_class_1": logit_1,
            "prob_class_0": float(1.0 - p1),
            "prob_class_1": float(p1),
            "disease_name": target,
        })

    df = pd.DataFrame(rows)
    out_path = ckpt_dir / f"{args.split}_per_sample_predictions.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved predictions: {out_path}")

    # Save metrics CSV
    if len(set(test_labels.tolist())) > 1:
        from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
        metrics = {
            "balanced_acc": final_ba,
            "acc": accuracy_score(test_labels, preds),
            "f1": f1_score(test_labels, preds, average="macro", zero_division=0),
        }
        try:
            metrics["auroc"] = roc_auc_score(test_labels, final_probs)
        except ValueError:
            metrics["auroc"] = 0.0

        df_metrics = pd.DataFrame([metrics]).round(4)
        metrics_path = ckpt_dir / f"{args.split}_metrics.csv"
        df_metrics.to_csv(metrics_path, index=False)
        print(f"  Saved metrics: {metrics_path}")

    print(f"\nDone. Final test BA: {final_ba:.4f}")


if __name__ == "__main__":
    main()
