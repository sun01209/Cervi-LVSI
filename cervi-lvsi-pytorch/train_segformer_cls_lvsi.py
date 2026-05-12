import argparse
import csv
import math
import os
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from nets.segformer_cls import SegFormerClassifier, load_segformer_classifier_checkpoint

try:
    import xlrd
except ImportError:
    xlrd = None


@dataclass
class SliceSample:
    image_path: str
    mask_path: str
    label: int
    image_id: str
    patient_id: str


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_lvsi_slice_samples(
    image_dir: str,
    mask_dir: str,
    xls_path: str,
    sheet_name: str,
    id_col: int,
    lvsi_col: int,
    filename_regex: str,
    sequence: str,
) -> Tuple[List[SliceSample], List[str]]:
    if xlrd is None:
        raise ImportError("xlrd is required. Install it via `pip install xlrd`.")
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not os.path.isdir(mask_dir):
        raise FileNotFoundError(f"Mask directory not found: {mask_dir}")
    if not os.path.exists(xls_path):
        raise FileNotFoundError(f"XLS file not found: {xls_path}")

    book = xlrd.open_workbook(xls_path)
    if sheet_name not in book.sheet_names():
        raise ValueError(f"Sheet '{sheet_name}' not found in {xls_path}. Available: {book.sheet_names()}")

    sh = book.sheet_by_name(sheet_name)
    pid_to_label: Dict[int, int] = {}
    duplicate_same = 0
    duplicate_conflict = 0
    for row_idx in range(1, sh.nrows):
        row = sh.row_values(row_idx)
        if len(row) <= max(id_col, lvsi_col):
            continue
        try:
            pid = int(float(row[id_col]))
            label = int(float(row[lvsi_col]))
        except Exception:
            continue
        if label not in (0, 1):
            continue
        if pid in pid_to_label:
            if pid_to_label[pid] == label:
                duplicate_same += 1
            else:
                duplicate_conflict += 1
            continue
        pid_to_label[pid] = label

    valid_seq = {"all", "sag_c", "sagt2", "axdwi"}
    seq = sequence.strip().lower()
    if seq not in valid_seq:
        raise ValueError(f"Unsupported sequence '{sequence}'. Choose from {sorted(valid_seq)}")

    pattern = re.compile(filename_regex)
    samples: List[SliceSample] = []
    missing_label = 0
    missing_mask = 0
    unmatched_name = 0
    skipped_by_sequence = 0
    for fn in sorted(os.listdir(image_dir)):
        image_path = os.path.join(image_dir, fn)
        if not os.path.isfile(image_path) or not fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")):
            continue
        fn_lower = fn.lower()
        if seq != "all" and f"_{seq}_" not in fn_lower:
            skipped_by_sequence += 1
            continue
        match = pattern.match(fn)
        if not match:
            unmatched_name += 1
            continue
        try:
            pid = int(match.group(1))
        except Exception:
            unmatched_name += 1
            continue
        if pid not in pid_to_label:
            missing_label += 1
            continue
        image_id = os.path.splitext(fn)[0]
        mask_path = os.path.join(mask_dir, image_id + ".png")
        if not os.path.exists(mask_path):
            missing_mask += 1
            continue
        samples.append(
            SliceSample(
                image_path=image_path,
                mask_path=mask_path,
                label=pid_to_label[pid],
                image_id=image_id,
                patient_id=str(pid),
            )
        )

    if not samples:
        raise ValueError("No matched LVSI slice samples were found.")

    print(f"Unique patient labels in sheet: {len(pid_to_label)}")
    print(f"Duplicate rows with same label: {duplicate_same}, conflicting label: {duplicate_conflict}")
    print(f"Images skipped (sequence filter): {skipped_by_sequence}")
    print(f"Images skipped (filename mismatch): {unmatched_name}")
    print(f"Images skipped (missing label): {missing_label}")
    print(f"Images skipped (missing mask): {missing_mask}")

    return samples, ["no_lvsi", "lvsi"]


def stratified_split(samples: Sequence[SliceSample], val_ratio: float, seed: int) -> Tuple[List[SliceSample], List[SliceSample]]:
    rng = np.random.RandomState(seed)
    by_class: Dict[int, List[int]] = {}
    for idx, sample in enumerate(samples):
        by_class.setdefault(sample.label, []).append(idx)

    train_idx: List[int] = []
    val_idx: List[int] = []
    for _, idxs in by_class.items():
        idxs = list(idxs)
        rng.shuffle(idxs)
        n_val = int(round(len(idxs) * val_ratio))
        if len(idxs) >= 2:
            n_val = min(max(n_val, 1), len(idxs) - 1)
        else:
            n_val = 0
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return [samples[i] for i in train_idx], [samples[i] for i in val_idx]


def stratified_split_by_group(
    samples: Sequence[SliceSample], val_ratio: float, seed: int
) -> Tuple[List[SliceSample], List[SliceSample]]:
    rng = np.random.RandomState(seed)
    group_to_label: Dict[str, int] = {}
    group_to_indices: Dict[str, List[int]] = {}

    for idx, sample in enumerate(samples):
        if sample.patient_id in group_to_label and group_to_label[sample.patient_id] != sample.label:
            raise ValueError(f"Conflicting labels for patient {sample.patient_id}")
        group_to_label[sample.patient_id] = sample.label
        group_to_indices.setdefault(sample.patient_id, []).append(idx)

    by_class_groups: Dict[int, List[str]] = {}
    for group_id, label in group_to_label.items():
        by_class_groups.setdefault(label, []).append(group_id)

    train_groups: List[str] = []
    val_groups: List[str] = []
    for _, group_ids in by_class_groups.items():
        group_ids = list(group_ids)
        rng.shuffle(group_ids)
        n_val = int(round(len(group_ids) * val_ratio))
        if len(group_ids) >= 2:
            n_val = min(max(n_val, 1), len(group_ids) - 1)
        else:
            n_val = 0
        val_groups.extend(group_ids[:n_val])
        train_groups.extend(group_ids[n_val:])

    train_idx: List[int] = []
    val_idx: List[int] = []
    for group_id in train_groups:
        train_idx.extend(group_to_indices[group_id])
    for group_id in val_groups:
        val_idx.extend(group_to_indices[group_id])
    return [samples[i] for i in train_idx], [samples[i] for i in val_idx]


def count_labels(samples: Sequence[SliceSample]) -> Dict[int, int]:
    counts: Dict[int, int] = {}
    for sample in samples:
        counts[sample.label] = counts.get(sample.label, 0) + 1
    return counts


def unique_patient_count(samples: Sequence[SliceSample]) -> int:
    return len({sample.patient_id for sample in samples})


class LVSISliceDataset(Dataset):
    def __init__(self, samples: Sequence[SliceSample], transform=None, input_mode: str = "image"):
        self.samples = list(samples)
        self.transform = transform
        self.input_mode = input_mode

    def __len__(self) -> int:
        return len(self.samples)

    def _compose_image(self, image_path: str, mask_path: str) -> Image.Image:
        image = Image.open(image_path).convert("L")
        mask = Image.open(mask_path).convert("L")
        if mask.size != image.size:
            mask = mask.resize(image.size, Image.NEAREST)

        image_np = np.array(image, dtype=np.uint8)
        mask_np = (np.array(mask, dtype=np.uint8) > 0).astype(np.uint8)
        masked_np = (image_np * mask_np).astype(np.uint8)
        highlighted_np = np.clip(image_np.astype(np.float32) * (0.65 + 0.35 * mask_np), 0, 255).astype(np.uint8)

        if self.input_mode == "image":
            rgb = np.stack([image_np, image_np, image_np], axis=-1)
        elif self.input_mode == "masked":
            rgb = np.stack([masked_np, masked_np, masked_np], axis=-1)
        elif self.input_mode == "soft_roi":
            rgb = np.stack([image_np, highlighted_np, masked_np], axis=-1)
        else:
            raise ValueError(f"Unsupported input_mode '{self.input_mode}'")

        return Image.fromarray(rgb)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = self._compose_image(sample.image_path, sample.mask_path)
        if self.transform is not None:
            image = self.transform(image)
        return image, sample.label, sample.patient_id, sample.image_id


def build_transforms(input_size: int):
    train_tf = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, val_tf


def compute_class_weights(samples: Sequence[SliceSample], num_classes: int) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float32)
    for sample in samples:
        counts[sample.label] += 1
    counts = np.maximum(counts, 1.0)
    inv = counts.sum() / counts
    weights = inv / inv.mean()
    return torch.tensor(weights, dtype=torch.float32)


def build_criterion(label_smoothing: float, class_weights: Optional[torch.Tensor]) -> nn.Module:
    kwargs = {}
    if class_weights is not None:
        kwargs["weight"] = class_weights
    try:
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing, **kwargs)
    except TypeError:
        return nn.CrossEntropyLoss(**kwargs)


def binary_auc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    pos = labels == 1
    neg = labels == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.zeros(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start
        while end + 1 < len(scores) and sorted_scores[end + 1] == sorted_scores[start]:
            end += 1
        avg_rank = 0.5 * (start + end) + 1.0
        ranks[order[start : end + 1]] = avg_rank
        start = end + 1

    sum_pos = ranks[pos].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def confusion_matrix_binary(labels: np.ndarray, preds: np.ndarray) -> np.ndarray:
    cm = np.zeros((2, 2), dtype=np.int64)
    for label, pred in zip(labels, preds):
        cm[int(label), int(pred)] += 1
    return cm


def metrics_from_probs(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    preds = (probs >= threshold).astype(np.int64)
    cm = confusion_matrix_binary(labels, preds)
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    acc = float((tp + tn) / max(cm.sum(), 1))
    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    specificity = float(tn / max(tn + fp, 1))
    f1 = float((2 * precision * recall) / max(precision + recall, 1e-12))
    auc = binary_auc_score(labels, probs)
    return {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "auc": auc,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def aggregate_patient_probs(
    patient_ids: Sequence[str], labels: Sequence[int], probs: Sequence[float], pool_mode: str, topk: int
) -> Tuple[np.ndarray, np.ndarray]:
    grouped: Dict[str, Dict[str, List[float]]] = {}
    for patient_id, label, prob in zip(patient_ids, labels, probs):
        entry = grouped.setdefault(patient_id, {"label": int(label), "probs": []})
        entry["probs"].append(float(prob))

    out_labels = []
    out_probs = []
    for patient_id in sorted(grouped.keys()):
        patient_probs = sorted(grouped[patient_id]["probs"], reverse=True)
        if pool_mode == "mean":
            pooled = float(np.mean(patient_probs))
        elif pool_mode == "max":
            pooled = float(patient_probs[0])
        elif pool_mode == "topk_mean":
            pooled = float(np.mean(patient_probs[: min(topk, len(patient_probs))]))
        else:
            raise ValueError(f"Unsupported patient pool mode '{pool_mode}'")
        out_labels.append(grouped[patient_id]["label"])
        out_probs.append(pooled)

    return np.asarray(out_labels, dtype=np.int64), np.asarray(out_probs, dtype=np.float64)


def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    running_loss = 0.0
    all_probs = []
    all_labels = []

    for images, labels, _, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if scaler is None:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
        else:
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.detach().cpu().numpy())
        running_loss += loss.item() * labels.size(0)

    probs_np = np.concatenate(all_probs) if all_probs else np.array([], dtype=np.float64)
    labels_np = np.concatenate(all_labels) if all_labels else np.array([], dtype=np.int64)
    metrics = metrics_from_probs(labels_np, probs_np) if len(labels_np) else {"acc": 0.0, "f1": 0.0, "auc": float("nan")}
    metrics["loss"] = running_loss / max(len(loader.dataset), 1)
    return metrics


def evaluate(model, loader, criterion, device, patient_pool: str, topk: int):
    model.eval()
    running_loss = 0.0
    all_probs = []
    all_labels = []
    all_patient_ids: List[str] = []

    with torch.no_grad():
        for images, labels, patient_ids, _ in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)

            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.cpu().numpy())
            all_patient_ids.extend(list(patient_ids))
            running_loss += loss.item() * labels.size(0)

    probs_np = np.concatenate(all_probs) if all_probs else np.array([], dtype=np.float64)
    labels_np = np.concatenate(all_labels) if all_labels else np.array([], dtype=np.int64)
    slice_metrics = metrics_from_probs(labels_np, probs_np) if len(labels_np) else {}
    slice_metrics["loss"] = running_loss / max(len(loader.dataset), 1)

    patient_labels, patient_probs = aggregate_patient_probs(all_patient_ids, labels_np, probs_np, patient_pool, topk)
    patient_metrics = metrics_from_probs(patient_labels, patient_probs) if len(patient_labels) else {}
    patient_metrics["n_patients"] = int(len(patient_labels))

    return slice_metrics, patient_metrics


def set_backbone_trainable(model: SegFormerClassifier, trainable: bool) -> None:
    for param in model.backbone.parameters():
        param.requires_grad = trainable


def monitor_value(metrics: Dict[str, float]) -> float:
    auc = metrics.get("auc", float("nan"))
    if not math.isnan(auc):
        return auc
    return metrics.get("f1", 0.0)


def format_metric_block(name: str, metrics: Dict[str, float]) -> str:
    return (
        f"{name}: "
        f"loss={metrics.get('loss', float('nan')):.4f} "
        f"acc={metrics.get('acc', float('nan')):.4f} "
        f"f1={metrics.get('f1', float('nan')):.4f} "
        f"auc={metrics.get('auc', float('nan')):.4f} "
        f"recall={metrics.get('recall', float('nan')):.4f} "
        f"spec={metrics.get('specificity', float('nan')):.4f}"
    )


def flatten_metrics(prefix: str, metrics: Optional[Dict[str, float]]) -> Dict[str, float]:
    if not metrics:
        return {}
    flat = {}
    for key, value in metrics.items():
        flat[f"{prefix}_{key}"] = value
    return flat


def append_metrics_csv(csv_path: str, row: Dict[str, float]) -> None:
    fieldnames = list(row.keys())
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def write_metrics_summary(summary_path: str, title: str, epoch: int, blocks: Sequence[Tuple[str, Optional[Dict[str, float]]]]) -> None:
    lines = [title, f"epoch={epoch}"]
    for name, metrics in blocks:
        if metrics:
            lines.append(format_metric_block(name, metrics))
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Train SegFormer classifier for LVSI on custom slice data")
    parser.add_argument("--image-dir", type=str, default="path/to/dataset/VOCdevkit/VOC2007/JPEGImages")
    parser.add_argument("--mask-dir", type=str, default="path/to/dataset/VOCdevkit/VOC2007/SegmentationClass")
    parser.add_argument("--xls-path", type=str, default="path/to/dataset/VOCdevkit/labels.xls")
    parser.add_argument("--sheet-name", type=str, default="Sheet1")
    parser.add_argument("--id-col", type=int, default=0)
    parser.add_argument("--lvsi-col", type=int, default=8)
    parser.add_argument("--filename-regex", type=str, default=r"^(\d+)_")
    parser.add_argument("--sequence", type=str, default="sag_c", choices=["all", "sag_c", "sagt2", "axdwi"])
    parser.add_argument("--input-mode", type=str, default="image", choices=["image", "masked", "soft_roi"])

    parser.add_argument("--phi", type=str, default="b2", choices=["b0", "b1", "b2", "b3", "b4", "b5"])
    parser.add_argument("--segformer-ckpt", type=str, default="")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=3)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--patient-pool", type=str, default="mean", choices=["mean", "max", "topk_mean"])
    parser.add_argument("--patient-topk", type=int, default=3)
    parser.add_argument("--input-size", type=int, default=384)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--amp", action="store_true")

    parser.add_argument("--save-dir", type=str, default="cls_checkpoints")
    parser.add_argument("--save-name", type=str, default="auto")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    samples, class_names = load_lvsi_slice_samples(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        xls_path=args.xls_path,
        sheet_name=args.sheet_name,
        id_col=args.id_col,
        lvsi_col=args.lvsi_col,
        filename_regex=args.filename_regex,
        sequence=args.sequence,
    )

    train_samples, val_samples = stratified_split_by_group(samples, args.val_ratio, args.seed)

    print(f"Sequence: {args.sequence}")
    print(f"Input mode: {args.input_mode}")
    print(f"Total slices: {len(samples)} | Total patients: {unique_patient_count(samples)}")
    print(
        f"Train slices/patients: {len(train_samples)}/{unique_patient_count(train_samples)} | "
        f"Val slices/patients: {len(val_samples)}/{unique_patient_count(val_samples)}"
    )
    print(f"Train label counts: {count_labels(train_samples)}")
    print(f"Val label counts: {count_labels(val_samples)}")

    train_tf, val_tf = build_transforms(args.input_size)
    train_ds = LVSISliceDataset(train_samples, transform=train_tf, input_mode=args.input_mode)
    val_ds = LVSISliceDataset(val_samples, transform=val_tf, input_mode=args.input_mode)
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    num_classes = len(class_names)
    model = SegFormerClassifier(
        num_classes=num_classes,
        phi=args.phi,
        pretrained_backbone=False,
        dropout=args.dropout,
    ).to(device)

    if args.segformer_ckpt:
        ckpt_info = load_segformer_classifier_checkpoint(model, args.segformer_ckpt, map_location="cpu")
        print(
            f"Loaded checkpoint {args.segformer_ckpt}: "
            f"loaded={ckpt_info['loaded']} skipped_shape={ckpt_info['skipped_shape']} "
            f"missing_after_load={ckpt_info['missing_after_load']} unexpected_after_load={ckpt_info['unexpected_after_load']}"
        )

    class_weights = None
    if args.use_class_weights:
        class_weights = compute_class_weights(train_samples, num_classes=num_classes).to(device)
        print(f"Class weights: {class_weights.detach().cpu().numpy().tolist()}")

    criterion = build_criterion(args.label_smoothing, class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler() if args.amp and device.type == "cuda" else None

    if args.save_name == "auto":
        args.save_name = f"segformer_{args.phi}_{args.sequence}_{args.input_mode}"
    best_path = os.path.join(args.save_dir, f"{args.save_name}_best.pth")
    best_val_path = os.path.join(args.save_dir, f"{args.save_name}_best_val_slice.pth")
    last_path = os.path.join(args.save_dir, f"{args.save_name}_last.pth")
    history_csv_path = os.path.join(args.save_dir, f"{args.save_name}_metrics.csv")
    best_txt_path = os.path.join(args.save_dir, f"{args.save_name}_best_metrics.txt")
    best_val_txt_path = os.path.join(args.save_dir, f"{args.save_name}_best_val_slice_metrics.txt")
    last_txt_path = os.path.join(args.save_dir, f"{args.save_name}_last_metrics.txt")

    best_val_score = -float("inf")
    backbone_frozen = False

    for epoch in range(1, args.epochs + 1):
        should_freeze = epoch <= args.freeze_backbone_epochs
        if should_freeze != backbone_frozen:
            set_backbone_trainable(model, not should_freeze)
            backbone_frozen = should_freeze
            state = "frozen" if should_freeze else "unfrozen"
            print(f"Backbone is now {state} at epoch {epoch}.")

        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler=scaler)
        val_slice_metrics, val_patient_metrics = evaluate(
            model, val_loader, criterion, device, patient_pool=args.patient_pool, topk=args.patient_topk
        )
        scheduler.step()

        print(f"Epoch [{epoch}/{args.epochs}] lr={optimizer.param_groups[0]['lr']:.6e}")
        print(format_metric_block("train_slice", train_metrics))
        print(format_metric_block("val_slice", val_slice_metrics))
        print(format_metric_block("val_patient", val_patient_metrics))

        current_val_score = monitor_value(val_slice_metrics)
        checkpoint = {
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "phi": args.phi,
            "num_classes": num_classes,
            "class_names": class_names,
            "sequence": args.sequence,
            "input_mode": args.input_mode,
            "val_slice_metrics": val_slice_metrics,
            "val_patient_metrics": val_patient_metrics,
            "args": vars(args),
        }

        history_row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "backbone_frozen": int(backbone_frozen),
        }
        history_row.update(flatten_metrics("train_slice", train_metrics))
        history_row.update(flatten_metrics("val_slice", val_slice_metrics))
        history_row.update(flatten_metrics("val_patient", val_patient_metrics))
        append_metrics_csv(history_csv_path, history_row)

        if current_val_score > best_val_score:
            best_val_score = current_val_score
            torch.save(checkpoint, best_path)
            torch.save(checkpoint, best_val_path)
            write_metrics_summary(
                best_txt_path,
                title="best checkpoint metrics (selected by val_slice)",
                epoch=epoch,
                blocks=[
                    ("train_slice", train_metrics),
                    ("val_slice", val_slice_metrics),
                    ("val_patient", val_patient_metrics),
                ],
            )
            write_metrics_summary(
                best_val_txt_path,
                title="best checkpoint metrics (selected by val_slice)",
                epoch=epoch,
                blocks=[
                    ("train_slice", train_metrics),
                    ("val_slice", val_slice_metrics),
                    ("val_patient", val_patient_metrics),
                ],
            )
            print(f"Saved best-by-val_slice checkpoint to {best_val_path}")

        torch.save(checkpoint, last_path)
        write_metrics_summary(
            last_txt_path,
            title="last checkpoint metrics",
            epoch=epoch,
            blocks=[
                ("train_slice", train_metrics),
                ("val_slice", val_slice_metrics),
                ("val_patient", val_patient_metrics),
            ],
        )


if __name__ == "__main__":
    main()
