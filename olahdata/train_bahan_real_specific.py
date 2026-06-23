import argparse
import json
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collate_fn(batch):
    return tuple(zip(*batch))


def normalize_label(text: str) -> str:
    text = (text or "").strip().lower()
    text = text.replace("&", "and")
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def parse_xml(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    filename = (root.findtext("filename") or xml_path.stem).strip()
    objects = []
    for obj in root.findall("object"):
        name = normalize_label(obj.findtext("name") or "")
        bnd = obj.find("bndbox")
        if not name or bnd is None:
            continue
        xmin = float(bnd.findtext("xmin", "0"))
        ymin = float(bnd.findtext("ymin", "0"))
        xmax = float(bnd.findtext("xmax", "0"))
        ymax = float(bnd.findtext("ymax", "0"))
        if xmax <= xmin or ymax <= ymin:
            continue
        objects.append((name, [xmin, ymin, xmax, ymax]))
    return filename, objects


def load_dataset(image_dir: Path, ann_dir: Path):
    pairs = []
    class_names = set()
    for xml_path in sorted(ann_dir.glob("*.xml")):
        try:
            filename, objects = parse_xml(xml_path)
        except Exception:
            continue
        if not objects:
            continue
        img_path = image_dir / filename
        if not img_path.exists():
            for ext in IMG_EXTS:
                alt = image_dir / f"{xml_path.stem}{ext}"
                if alt.exists():
                    img_path = alt
                    break
        if not img_path.exists():
            continue
        class_names.update(name for name, _ in objects)
        pairs.append((img_path, xml_path, objects))
    if not pairs:
        raise RuntimeError("Tidak ada pasangan gambar+XML valid di BAHAN_REAL.")
    return pairs, sorted(class_names)


class VocDataset(Dataset):
    def __init__(self, pairs, class_to_idx, augment=False):
        self.pairs = pairs
        self.class_to_idx = class_to_idx
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, _, objects = self.pairs[idx]
        image = Image.open(img_path).convert("RGB")
        boxes = []
        labels = []
        for name, box in objects:
            if name not in self.class_to_idx:
                continue
            boxes.append(box)
            labels.append(self.class_to_idx[name])

        if not boxes:
            boxes = [[0, 0, 1, 1]]
            labels = [0]

        if self.augment:
            if torch.rand(1).item() < 0.5:
                image = TF.hflip(image)
                w = image.size[0]
                boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]
            if torch.rand(1).item() < 0.5:
                color_jitter = torchvision.transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
                )
                image = color_jitter(image)

        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64)
        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
            "iscrowd": torch.zeros(len(labels), dtype=torch.int64),
        }
        return TF.to_tensor(image), target


def build_model(num_classes: int):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights="DEFAULT", 
        box_score_thresh=0.05,
        trainable_backbone_layers=2
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def train_one_epoch(model, optimizer, loader, device):
    model.train()
    total = 0.0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        optimizer.zero_grad()
        losses.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total += float(losses.item())
    return total / max(len(loader), 1)


@torch.inference_mode()
def evaluate_loss(model, loader, device):
    model.train()
    total = 0.0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        total += float(losses.item())
    return total / max(len(loader), 1)


def main():
    parser = argparse.ArgumentParser(description="Train Faster R-CNN spesifik dari BAHAN_REAL.")
    parser.add_argument("--images_dir", default="BAHAN_REAL/images")
    parser.add_argument("--ann_dir", default="BAHAN_REAL/annotations")
    parser.add_argument("--output_dir", default="model_bahan_real_specific")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--val_ratio", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    image_dir = Path(args.images_dir)
    ann_dir = Path(args.ann_dir)
    out_dir = Path(args.output_dir)
    if not image_dir.exists():
        raise RuntimeError(f"Folder images tidak ditemukan: {image_dir}")
    if not ann_dir.exists():
        raise RuntimeError(f"Folder annotations tidak ditemukan: {ann_dir}")

    pairs, classes = load_dataset(image_dir, ann_dir)
    print(f"Valid pairs: {len(pairs)}")
    print(f"Classes ({len(classes)}): {classes}")

    random.shuffle(pairs)
    if args.val_ratio <= 0.0:
        train_pairs = pairs
        val_pairs = pairs
        print(f"Training on 100% of data (val_ratio={args.val_ratio:.2f}). Validation set is identical to training set.")
    else:
        split_i = int(len(pairs) * (1 - args.val_ratio))
        if split_i < 1:
            split_i = 1
        if split_i >= len(pairs):
            split_i = len(pairs) - 1
        train_pairs = pairs[:split_i]
        val_pairs = pairs[split_i:]
        print(f"Train: {len(train_pairs)} | Val: {len(val_pairs)}")

    class_to_idx = {name: i + 1 for i, name in enumerate(classes)}
    idx_to_class = {0: "__background__", **{i + 1: name for i, name in enumerate(classes)}}

    train_ds = VocDataset(train_pairs, class_to_idx, augment=True)
    val_ds = VocDataset(val_pairs, class_to_idx, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = build_model(len(classes) + 1).to(device)
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        momentum=0.9,
        weight_decay=0.0005,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_fasterrcnn.pth"
    last_path = out_dir / "last_fasterrcnn.pth"
    classes_path = out_dir / "classes.json"

    best_val = float("inf")
    bad_epochs = 0
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, optimizer, train_loader, device)
        if args.val_ratio <= 0.0:
            val_loss = train_loss
        else:
            val_loss = evaluate_loss(model, val_loader, device)
        scheduler.step()
        print(f"Epoch {epoch:03d}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        ckpt = {
            "model_state_dict": model.state_dict(),
            "classes": idx_to_class,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        torch.save(ckpt, last_path)
        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, best_path)
            bad_epochs = 0
            print(f"  saved best -> {best_path}")
        else:
            bad_epochs += 1
            if args.val_ratio > 0.0 and bad_epochs >= args.patience:
                print("Early stopping.")
                break

    classes_path.write_text(json.dumps(idx_to_class, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Selesai. Best: {best_path}")
    print(f"Classes: {classes_path}")


if __name__ == "__main__":
    main()
