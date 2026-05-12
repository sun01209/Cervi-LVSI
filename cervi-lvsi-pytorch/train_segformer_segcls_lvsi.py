import argparse
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

from nets.segformer_segcls import (
    SegFormerSegGuidedClassifier,
    inspect_segmentation_checkpoint,
    load_fixed_segmentation_teacher_checkpoint,
    load_partial_state_dict,
    warm_start_seg_guided_classifier_from_cls_checkpoint,
)
from train_segformer_cls_lvsi import (
    SliceSample,
    aggregate_patient_probs,
    append_metrics_csv,
    build_criterion,
    compute_class_weights,
    count_labels,
    flatten_metrics,
    format_metric_block,
    load_lvsi_slice_samples,
    metrics_from_probs,
    monitor_value,
    set_seed,
    stratified_split,
    stratified_split_by_group,
    unique_patient_count,
    write_metrics_summary,
)


class LVSISegClsDataset(Dataset):
    def __init__(self, samples: Sequence[SliceSample], input_size: int, train: bool, input_mode: str = "soft_roi"):
        self.samples = list(samples)
        self.input_size = input_size
        self.train = train
        self.input_mode = input_mode

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _load_pair(image_path: str, mask_path: str) -> Tuple[Image.Image, Image.Image]:
        image = Image.open(image_path).convert("L")
        mask = Image.open(mask_path).convert("L")
        if mask.size != image.size:
            mask = mask.resize(image.size, Image.NEAREST)
        return image, mask

    def _compose_rgb(self, image_np: np.ndarray, mask_np: np.ndarray) -> Image.Image:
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
        image, mask = self._load_pair(sample.image_path, sample.mask_path)
        mask_np = (np.array(mask, dtype=np.uint8) > 0).astype(np.uint8)
        image_np = np.array(image, dtype=np.uint8)
        rgb = self._compose_rgb(image_np, mask_np)
        mask_img = Image.fromarray((mask_np * 255).astype(np.uint8))

        if self.train:
            if torch.rand(1).item() < 0.5:
                rgb = TF.hflip(rgb)
                mask_img = TF.hflip(mask_img)
            angle = float(torch.empty(1).uniform_(-10, 10).item())
            rgb = TF.rotate(rgb, angle, interpolation=InterpolationMode.BILINEAR)
            mask_img = TF.rotate(mask_img, angle, interpolation=InterpolationMode.NEAREST)

        rgb = TF.resize(rgb, [self.input_size, self.input_size], interpolation=InterpolationMode.BILINEAR)
        mask_img = TF.resize(mask_img, [self.input_size, self.input_size], interpolation=InterpolationMode.NEAREST)

        image_tensor = TF.to_tensor(rgb)
        image_tensor = TF.normalize(image_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        mask_tensor = (TF.to_tensor(mask_img) > 0.5).float()
        return image_tensor, sample.label, mask_tensor, sample.patient_id, sample.image_id


def build_dataloaders(
    train_samples: Sequence[SliceSample],
    val_samples: Sequence[SliceSample],
    input_size: int,
    input_mode: str,
    batch_size: int,
    num_workers: int,
    device_type: str,
):
    train_ds = LVSISegClsDataset(train_samples, input_size=input_size, train=True, input_mode=input_mode)
    val_ds = LVSISegClsDataset(val_samples, input_size=input_size, train=False, input_mode=input_mode)

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=(device_type == "cuda"),
        drop_last=False,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    return train_loader, val_loader


def segmentation_metrics(seg_prob: torch.Tensor, seg_target: torch.Tensor) -> Dict[str, float]:
    with torch.no_grad():
        pred = (seg_prob >= 0.5).float()
        target = seg_target.float()
        intersection = (pred * target).sum(dim=(1, 2, 3))
        denom = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = ((2.0 * intersection + 1e-5) / (denom + 1e-5)).mean().item()
        union = ((pred + target) > 0).float().sum(dim=(1, 2, 3)).clamp(min=1.0)
        iou = (intersection / union).mean().item()
    return {"dice": float(dice), "iou": float(iou)}


def train_one_epoch_multitask(
    model,
    loader,
    optimizer,
    cls_criterion,
    device,
    aux_cls_loss_weight: float,
    grad_clip_norm: float,
    freeze_backbone: bool,
    scaler=None,
):
    model.train()
    if freeze_backbone:
        model.backbone.eval()
    running_total_loss = 0.0
    running_cls_loss = 0.0
    running_main_cls_loss = 0.0
    running_aux_cls_loss = 0.0
    all_probs = []
    all_labels = []
    all_seg_dice = []
    all_seg_iou = []

    for images, labels, seg_masks, _, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        seg_masks = seg_masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if scaler is None:
            cls_logits, seg_prob, aux_outputs = model(images, return_aux=True)
            main_cls_loss = cls_criterion(cls_logits, labels)
            aux_cls_loss = 0.5 * (
                cls_criterion(aux_outputs["global_logits"], labels) + cls_criterion(aux_outputs["roi_logits"], labels)
            )
            cls_loss = main_cls_loss + aux_cls_loss_weight * aux_cls_loss
            loss = cls_loss
            loss.backward()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
        else:
            with torch.cuda.amp.autocast():
                cls_logits, seg_prob, aux_outputs = model(images, return_aux=True)
                main_cls_loss = cls_criterion(cls_logits, labels)
                aux_cls_loss = 0.5 * (
                    cls_criterion(aux_outputs["global_logits"], labels) + cls_criterion(aux_outputs["roi_logits"], labels)
                )
                cls_loss = main_cls_loss + aux_cls_loss_weight * aux_cls_loss
                loss = cls_loss
            scaler.scale(loss).backward()
            if grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

        probs = torch.softmax(cls_logits, dim=1)[:, 1].detach().cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.detach().cpu().numpy())
        seg_stats = segmentation_metrics(seg_prob.detach(), seg_masks)
        all_seg_dice.append(seg_stats["dice"])
        all_seg_iou.append(seg_stats["iou"])
        running_total_loss += loss.item() * labels.size(0)
        running_cls_loss += cls_loss.item() * labels.size(0)
        running_main_cls_loss += main_cls_loss.item() * labels.size(0)
        running_aux_cls_loss += aux_cls_loss.item() * labels.size(0)

    probs_np = np.concatenate(all_probs) if all_probs else np.array([], dtype=np.float64)
    labels_np = np.concatenate(all_labels) if all_labels else np.array([], dtype=np.int64)
    cls_metrics = metrics_from_probs(labels_np, probs_np) if len(labels_np) else {"acc": 0.0, "f1": 0.0, "auc": float("nan")}
    cls_metrics["loss"] = running_total_loss / max(len(loader.dataset), 1)
    cls_metrics["cls_loss"] = running_cls_loss / max(len(loader.dataset), 1)
    cls_metrics["main_cls_loss"] = running_main_cls_loss / max(len(loader.dataset), 1)
    cls_metrics["aux_cls_loss"] = running_aux_cls_loss / max(len(loader.dataset), 1)
    cls_metrics["seg_loss"] = 0.0
    cls_metrics["seg_dice"] = float(np.mean(all_seg_dice)) if all_seg_dice else 0.0
    cls_metrics["seg_iou"] = float(np.mean(all_seg_iou)) if all_seg_iou else 0.0
    return cls_metrics


def evaluate_multitask(
    model,
    loader,
    cls_criterion,
    device,
    patient_pool: str,
    topk: int,
    aux_cls_loss_weight: float,
):
    model.eval()
    running_total_loss = 0.0
    running_cls_loss = 0.0
    running_main_cls_loss = 0.0
    running_aux_cls_loss = 0.0
    all_probs = []
    all_labels = []
    all_patient_ids: List[str] = []
    all_seg_dice = []
    all_seg_iou = []

    with torch.no_grad():
        for images, labels, seg_masks, patient_ids, _ in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            seg_masks = seg_masks.to(device, non_blocking=True)

            cls_logits, seg_prob, aux_outputs = model(images, return_aux=True)
            main_cls_loss = cls_criterion(cls_logits, labels)
            aux_cls_loss = 0.5 * (
                cls_criterion(aux_outputs["global_logits"], labels) + cls_criterion(aux_outputs["roi_logits"], labels)
            )
            cls_loss = main_cls_loss + aux_cls_loss_weight * aux_cls_loss
            loss = cls_loss

            probs = torch.softmax(cls_logits, dim=1)[:, 1].cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.cpu().numpy())
            all_patient_ids.extend(list(patient_ids))
            seg_stats = segmentation_metrics(seg_prob, seg_masks)
            all_seg_dice.append(seg_stats["dice"])
            all_seg_iou.append(seg_stats["iou"])
            running_total_loss += loss.item() * labels.size(0)
            running_cls_loss += cls_loss.item() * labels.size(0)
            running_main_cls_loss += main_cls_loss.item() * labels.size(0)
            running_aux_cls_loss += aux_cls_loss.item() * labels.size(0)

    probs_np = np.concatenate(all_probs) if all_probs else np.array([], dtype=np.float64)
    labels_np = np.concatenate(all_labels) if all_labels else np.array([], dtype=np.int64)
    slice_metrics = metrics_from_probs(labels_np, probs_np) if len(labels_np) else {}
    slice_metrics["loss"] = running_total_loss / max(len(loader.dataset), 1)
    slice_metrics["cls_loss"] = running_cls_loss / max(len(loader.dataset), 1)
    slice_metrics["main_cls_loss"] = running_main_cls_loss / max(len(loader.dataset), 1)
    slice_metrics["aux_cls_loss"] = running_aux_cls_loss / max(len(loader.dataset), 1)
    slice_metrics["seg_loss"] = 0.0
    slice_metrics["seg_dice"] = float(np.mean(all_seg_dice)) if all_seg_dice else 0.0
    slice_metrics["seg_iou"] = float(np.mean(all_seg_iou)) if all_seg_iou else 0.0

    patient_labels, patient_probs = aggregate_patient_probs(all_patient_ids, labels_np, probs_np, patient_pool, topk)
    patient_metrics = metrics_from_probs(patient_labels, patient_probs) if len(patient_labels) else {}
    patient_metrics["n_patients"] = int(len(patient_labels))
    return slice_metrics, patient_metrics


def set_backbone_trainable(model: SegFormerSegGuidedClassifier, trainable: bool) -> None:
    for param in model.backbone.parameters():
        param.requires_grad = trainable


def main():
    parser = argparse.ArgumentParser(description="Train segmentation-guided SegFormer classifier for LVSI on custom slice data")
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
    parser.add_argument("--teacher-phi", type=str, default="b2", choices=["b0", "b1", "b2", "b3", "b4", "b5"])
    parser.add_argument("--teacher-num-classes", type=int, default=2)
    parser.add_argument("--teacher-ckpt", type=str, default="")
    parser.add_argument("--classifier-init-ckpt", type=str, default="")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=3)
    parser.add_argument("--aux-cls-loss-weight", type=float, default=0.3)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)

    parser.add_argument("--epochs", type=int, default=100)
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

    train_loader, val_loader = build_dataloaders(
        train_samples=train_samples,
        val_samples=val_samples,
        input_size=args.input_size,
        input_mode=args.input_mode,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_type=device.type,
    )

    num_classes = len(class_names)
    teacher_num_classes = args.teacher_num_classes
    teacher_uncertainty_constraint = False
    if args.teacher_ckpt:
        teacher_meta = inspect_segmentation_checkpoint(
            args.teacher_ckpt,
            default_num_classes=args.teacher_num_classes,
            map_location="cpu",
        )
        teacher_num_classes = int(teacher_meta["num_classes"])
        teacher_uncertainty_constraint = bool(teacher_meta["uncertainty_constraint"])
        print(
            f"Teacher checkpoint meta: num_classes={teacher_num_classes} "
            f"uncertainty_constraint={int(teacher_uncertainty_constraint)}"
        )

    model = SegFormerSegGuidedClassifier(
        cls_num_classes=num_classes,
        phi=args.phi,
        teacher_phi=args.teacher_phi,
        teacher_num_classes=teacher_num_classes,
        teacher_uncertainty_constraint=teacher_uncertainty_constraint,
        pretrained_backbone=False,
        dropout=args.dropout,
    ).to(device)

    if args.segformer_ckpt:
        ckpt_info = load_partial_state_dict(model, args.segformer_ckpt, map_location="cpu")
        print(
            f"Loaded student init checkpoint {args.segformer_ckpt}: "
            f"loaded={ckpt_info['loaded']} skipped_shape={ckpt_info['skipped_shape']} "
            f"missing_after_load={ckpt_info['missing_after_load']} unexpected_after_load={ckpt_info['unexpected_after_load']}"
        )
    if args.teacher_ckpt:
        teacher_info = load_fixed_segmentation_teacher_checkpoint(model, args.teacher_ckpt, map_location="cpu")
        print(
            f"Loaded fixed teacher checkpoint {args.teacher_ckpt}: "
            f"loaded={teacher_info['loaded']} skipped_shape={teacher_info['skipped_shape']} "
            f"missing_after_load={teacher_info['missing_after_load']} unexpected_after_load={teacher_info['unexpected_after_load']}"
        )
    if args.classifier_init_ckpt:
        cls_init_info = warm_start_seg_guided_classifier_from_cls_checkpoint(
            model, args.classifier_init_ckpt, map_location="cpu"
        )
        print(
            f"Warm-started classifier from {args.classifier_init_ckpt}: "
            f"loaded={cls_init_info['loaded']} skipped_shape={cls_init_info['skipped_shape']} "
            f"missing_after_load={cls_init_info['missing_after_load']} unexpected_after_load={cls_init_info['unexpected_after_load']}"
        )

    class_weights = None
    if args.use_class_weights:
        class_weights = compute_class_weights(train_samples, num_classes=num_classes).to(device)
        print(f"Class weights: {class_weights.detach().cpu().numpy().tolist()}")

    cls_criterion = build_criterion(args.label_smoothing, class_weights)
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler() if args.amp and device.type == "cuda" else None

    if args.save_name == "auto":
        args.save_name = f"segcls_{args.phi}_{args.sequence}_{args.input_mode}"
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
        should_freeze_backbone = epoch <= args.freeze_backbone_epochs

        if should_freeze_backbone != backbone_frozen:
            set_backbone_trainable(model, not should_freeze_backbone)
            backbone_frozen = should_freeze_backbone
            state = "frozen" if should_freeze_backbone else "unfrozen"
            print(f"Backbone is now {state} at epoch {epoch}.")

        train_metrics = train_one_epoch_multitask(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            cls_criterion=cls_criterion,
            device=device,
            aux_cls_loss_weight=args.aux_cls_loss_weight,
            grad_clip_norm=args.grad_clip_norm,
            freeze_backbone=backbone_frozen,
            scaler=scaler,
        )
        val_slice_metrics, val_patient_metrics = evaluate_multitask(
            model=model,
            loader=val_loader,
            cls_criterion=cls_criterion,
            device=device,
            patient_pool=args.patient_pool,
            topk=args.patient_topk,
            aux_cls_loss_weight=args.aux_cls_loss_weight,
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
            "teacher_ckpt": args.teacher_ckpt,
            "classifier_init_ckpt": args.classifier_init_ckpt,
            "val_slice_metrics": val_slice_metrics,
            "val_patient_metrics": val_patient_metrics,
            "args": vars(args),
        }

        history_row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "backbone_frozen": int(backbone_frozen),
            "teacher_fixed": 1,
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
