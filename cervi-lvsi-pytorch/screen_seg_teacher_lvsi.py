import argparse
import csv
import glob
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from nets.segformer import SegFormer
from train_segformer_cls_lvsi import (
    SliceSample,
    count_labels,
    load_lvsi_slice_samples,
    set_seed,
    stratified_split_by_group,
    unique_patient_count,
)
from utils.utils import preprocess_input


def extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            return ckpt["state_dict"]
        if "model" in ckpt and isinstance(ckpt["model"], dict):
            return ckpt["model"]
    return ckpt


def infer_uncertainty_constraint(state_dict: Dict[str, torch.Tensor]) -> bool:
    for key in state_dict.keys():
        if key.startswith("var_heads.") or ".refine_" in key:
            return True
    return False


def infer_num_classes(state_dict: Dict[str, torch.Tensor], default_num_classes: int) -> int:
    for key in ("decode_head.linear_pred.weight", "module.decode_head.linear_pred.weight"):
        value = state_dict.get(key)
        if value is not None and hasattr(value, "shape") and len(value.shape) >= 1:
            return int(value.shape[0])
    return default_num_classes


def load_state_dict_flexible(model: torch.nn.Module, ckpt_path: str, map_location: str = "cpu") -> Dict[str, int]:
    ckpt = torch.load(ckpt_path, map_location=map_location)
    state_dict = extract_state_dict(ckpt)
    model_state = model.state_dict()
    loadable = {}
    skipped_shape = 0
    for key, value in state_dict.items():
        clean_key = key[7:] if key.startswith("module.") else key
        if clean_key not in model_state:
            continue
        if tuple(model_state[clean_key].shape) != tuple(value.shape):
            skipped_shape += 1
            continue
        loadable[clean_key] = value
    missing, unexpected = model.load_state_dict(loadable, strict=False)
    return {
        "loaded": len(loadable),
        "skipped_shape": skipped_shape,
        "missing_after_load": len(missing),
        "unexpected_after_load": len(unexpected),
    }


class SegTeacherScreenDataset(Dataset):
    def __init__(self, samples: Sequence[SliceSample], input_size: int):
        self.samples = list(samples)
        self.input_size = input_size

    def __len__(self) -> int:
        return len(self.samples)

    def _resize_with_padding(self, image: Image.Image, mask: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        iw, ih = image.size
        target = self.input_size
        scale = min(target / iw, target / ih)
        nw = max(int(iw * scale), 1)
        nh = max(int(ih * scale), 1)

        image = image.resize((nw, nh), Image.BICUBIC)
        mask = mask.resize((nw, nh), Image.NEAREST)

        canvas_img = Image.new("RGB", (target, target), (128, 128, 128))
        canvas_mask = Image.new("L", (target, target), 0)
        dx = (target - nw) // 2
        dy = (target - nh) // 2
        canvas_img.paste(image, (dx, dy))
        canvas_mask.paste(mask, (dx, dy))
        return np.array(canvas_img, dtype=np.float32), np.array(canvas_mask, dtype=np.uint8)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("L").convert("RGB")
        mask = Image.open(sample.mask_path).convert("L")
        image_np, mask_np = self._resize_with_padding(image, mask)
        image_np = preprocess_input(image_np)
        image_np = np.transpose(image_np, (2, 0, 1))
        mask_np = (mask_np > 0).astype(np.float32)[None, ...]
        return (
            torch.from_numpy(image_np).float(),
            torch.from_numpy(mask_np).float(),
            sample.patient_id,
            sample.image_id,
        )


def build_loader(samples: Sequence[SliceSample], input_size: int, batch_size: int, num_workers: int, pin_memory: bool):
    dataset = SegTeacherScreenDataset(samples, input_size=input_size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def foreground_prob(seg_logits: torch.Tensor, foreground_index: int) -> torch.Tensor:
    if seg_logits.shape[1] == 1:
        return torch.sigmoid(seg_logits)
    return torch.softmax(seg_logits, dim=1)[:, foreground_index : foreground_index + 1]


def mean_segmentation_metrics(seg_prob: torch.Tensor, seg_target: torch.Tensor) -> Dict[str, float]:
    pred = (seg_prob >= 0.5).float()
    target = seg_target.float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    pred_sum = pred.sum(dim=(1, 2, 3))
    target_sum = target.sum(dim=(1, 2, 3))
    dice = ((2.0 * intersection + 1e-5) / (pred_sum + target_sum + 1e-5)).mean().item()
    union = ((pred + target) > 0).float().sum(dim=(1, 2, 3)).clamp(min=1.0)
    iou = ((intersection + 1e-5) / (union + 1e-5)).mean().item()
    fg_ratio = pred.mean().item()
    return {"dice": float(dice), "iou": float(iou), "pred_fg_ratio": float(fg_ratio)}


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: str,
    loader: DataLoader,
    device: torch.device,
    phi: str,
    default_num_classes: int,
    foreground_index: int,
) -> Dict[str, float]:
    raw_ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = extract_state_dict(raw_ckpt)
    uncertainty_constraint = infer_uncertainty_constraint(state_dict)
    num_classes = infer_num_classes(state_dict, default_num_classes)

    model = SegFormer(
        num_classes=num_classes,
        phi=phi,
        pretrained=False,
        uncertainty_constraint=uncertainty_constraint,
    ).to(device)
    load_info = load_state_dict_flexible(model, ckpt_path, map_location="cpu")
    model.eval()

    all_dice = []
    all_iou = []
    all_fg_ratio = []
    for images, masks, _, _ in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        seg_logits, _ = model(images)
        seg_prob = foreground_prob(seg_logits, foreground_index=foreground_index)
        batch_metrics = mean_segmentation_metrics(seg_prob, masks)
        all_dice.append(batch_metrics["dice"])
        all_iou.append(batch_metrics["iou"])
        all_fg_ratio.append(batch_metrics["pred_fg_ratio"])

    return {
        "dice": float(np.mean(all_dice)) if all_dice else 0.0,
        "iou": float(np.mean(all_iou)) if all_iou else 0.0,
        "pred_fg_ratio": float(np.mean(all_fg_ratio)) if all_fg_ratio else 0.0,
        "uncertainty_constraint": int(uncertainty_constraint),
        "num_classes": int(num_classes),
        "loaded": int(load_info["loaded"]),
        "skipped_shape": int(load_info["skipped_shape"]),
        "missing_after_load": int(load_info["missing_after_load"]),
        "unexpected_after_load": int(load_info["unexpected_after_load"]),
    }


def write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Screen segmentation teacher checkpoints on LVSI sanity slices.")
    parser.add_argument("--image-dir", type=str, default="path/to/dataset/VOCdevkit/VOC2007/JPEGImages")
    parser.add_argument("--mask-dir", type=str, default="path/to/dataset/VOCdevkit/VOC2007/SegmentationClass")
    parser.add_argument("--xls-path", type=str, default="path/to/dataset/VOCdevkit/labels.xls")
    parser.add_argument("--sheet-name", type=str, default="Sheet1")
    parser.add_argument("--id-col", type=int, default=0)
    parser.add_argument("--lvsi-col", type=int, default=8)
    parser.add_argument("--filename-regex", type=str, default=r"^(\d+)_")
    parser.add_argument("--sequence", type=str, default="sag_c", choices=["all", "sag_c", "sagt2", "axdwi"])
    parser.add_argument("--patient-sanity-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--phi", type=str, default="b2", choices=["b0", "b1", "b2", "b3", "b4", "b5"])
    parser.add_argument("--default-num-classes", type=int, default=2)
    parser.add_argument("--foreground-index", type=int, default=1)
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])

    parser.add_argument("--checkpoint-glob", type=str, nargs="+", default=["logs/*.pth"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save-csv", type=str, default="cls_checkpoints/teacher_screen_sagc.csv")
    parser.add_argument("--save-txt", type=str, default="cls_checkpoints/teacher_screen_sagc.txt")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    samples, _ = load_lvsi_slice_samples(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        xls_path=args.xls_path,
        sheet_name=args.sheet_name,
        id_col=args.id_col,
        lvsi_col=args.lvsi_col,
        filename_regex=args.filename_regex,
        sequence=args.sequence,
    )
    if args.patient_sanity_ratio > 0:
        _, sanity_samples = stratified_split_by_group(samples, args.patient_sanity_ratio, args.seed)
    else:
        sanity_samples = list(samples)

    print(f"Sequence: {args.sequence}")
    print(f"Sanity slices/patients: {len(sanity_samples)}/{unique_patient_count(sanity_samples)}")
    print(f"Sanity label counts: {count_labels(sanity_samples)}")

    loader = build_loader(
        samples=sanity_samples,
        input_size=args.input_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    checkpoint_paths = []
    for pattern in args.checkpoint_glob:
        checkpoint_paths.extend(glob.glob(pattern))
    checkpoint_paths = sorted(set(checkpoint_paths))
    if args.limit > 0:
        checkpoint_paths = checkpoint_paths[: args.limit]
    if not checkpoint_paths:
        raise ValueError(f"No checkpoints matched: {args.checkpoint_glob}")

    results: List[Dict[str, object]] = []
    for idx, ckpt_path in enumerate(checkpoint_paths, start=1):
        print(f"[{idx}/{len(checkpoint_paths)}] evaluating {ckpt_path}")
        try:
            metrics = evaluate_checkpoint(
                ckpt_path=ckpt_path,
                loader=loader,
                device=device,
                phi=args.phi,
                default_num_classes=args.default_num_classes,
                foreground_index=args.foreground_index,
            )
            row = {"checkpoint": ckpt_path}
            row.update(metrics)
            results.append(row)
            print(
                f"  dice={metrics['dice']:.4f} iou={metrics['iou']:.4f} "
                f"fg={metrics['pred_fg_ratio']:.4f} uncertainty={metrics['uncertainty_constraint']}"
            )
        except Exception as exc:
            results.append({"checkpoint": ckpt_path, "error": str(exc)})
            print(f"  failed: {exc}")

    ok_rows = [r for r in results if "dice" in r]
    ok_rows.sort(key=lambda x: (x["dice"], x["iou"]), reverse=True)
    error_rows = [r for r in results if "error" in r]
    final_rows = ok_rows + error_rows
    write_csv(args.save_csv, final_rows)

    with open(args.save_txt, "w") as f:
        f.write(f"sequence={args.sequence}\n")
        f.write(f"sanity_slices={len(sanity_samples)} sanity_patients={unique_patient_count(sanity_samples)}\n")
        f.write(f"checkpoint_glob={args.checkpoint_glob}\n\n")
        for rank, row in enumerate(ok_rows[:20], start=1):
            f.write(
                f"{rank}. {row['checkpoint']} | dice={row['dice']:.4f} iou={row['iou']:.4f} "
                f"fg={row['pred_fg_ratio']:.4f} uncertainty={row['uncertainty_constraint']} "
                f"loaded={row['loaded']} skipped_shape={row['skipped_shape']}\n"
            )
        if error_rows:
            f.write("\nfailed checkpoints:\n")
            for row in error_rows[:20]:
                f.write(f"{row['checkpoint']} | error={row['error']}\n")

    if ok_rows:
        best = ok_rows[0]
        print("\nBest checkpoint:")
        print(
            f"{best['checkpoint']} | dice={best['dice']:.4f} iou={best['iou']:.4f} "
            f"fg={best['pred_fg_ratio']:.4f} uncertainty={best['uncertainty_constraint']}"
        )
    print(f"Saved ranking CSV to {args.save_csv}")
    print(f"Saved summary TXT to {args.save_txt}")


if __name__ == "__main__":
    main()
