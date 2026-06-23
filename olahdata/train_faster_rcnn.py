import argparse
import json
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF


def collate_fn(batch):
    return tuple(zip(*batch))


def load_coco(ann_file: Path):
    data = json.loads(ann_file.read_text(encoding="utf-8"))
    img_to_ann = {}
    for ann in data["annotations"]:
        img_to_ann.setdefault(ann["image_id"], []).append(ann)
    id_to_cat = {c["id"]: c["name"] for c in data["categories"]}
    return data["images"], img_to_ann, id_to_cat


class CocoVocDataset(Dataset):
    def __init__(self, images_dir: Path, ann_file: Path, augment: bool = False):
        self.images_dir = images_dir
        self.images, self.img_to_ann, self.id_to_cat = load_coco(ann_file)
        self.augment = augment
        self.cat_names = [self.id_to_cat[k] for k in sorted(self.id_to_cat)]
        self.class_to_idx = {name: i + 1 for i, name in enumerate(self.cat_names)}

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_info = self.images[idx]
        image = Image.open(self.images_dir / img_info["file_name"]).convert("RGB")
        boxes = []
        labels = []
        for ann in self.img_to_ann.get(img_info["id"], []):
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])
        if not boxes:
            boxes = [[0, 0, 1, 1]]
            labels = [1]
        if self.augment and torch.rand(1).item() < 0.5:
            image = TF.hflip(image)
            w = image.size[0]
            boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]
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
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT", box_score_thresh=0.05)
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
    parser = argparse.ArgumentParser(description="Train Faster R-CNN dari dataset VOC/COCO hasil LabelImg.")
    parser.add_argument("--data_dir", default="dataset_split/images/train")
    parser.add_argument("--ann_file", default="dataset_split/annotations/instances_train.json")
    parser.add_argument("--val_data_dir", default="dataset_split/images/val")
    parser.add_argument("--val_ann_file", default="dataset_split/annotations/instances_val.json")
    parser.add_argument("--output_dir", default="model_fasterrcnn")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=7)
    args = parser.parse_args()

    train_ds = CocoVocDataset(Path(args.data_dir), Path(args.ann_file), augment=True)
    val_ds = CocoVocDataset(Path(args.val_data_dir), Path(args.val_ann_file), augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(train_ds.cat_names) + 1
    model = build_model(num_classes).to(device)

    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=args.lr, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_fasterrcnn.pth"
    last_path = out_dir / "last_fasterrcnn.pth"

    best_val = float("inf")
    bad_epochs = 0
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, optimizer, train_loader, device)
        val_loss = evaluate_loss(model, val_loader, device)
        scheduler.step()

        print(f"Epoch {epoch:03d}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")
        ckpt = {
            "model_state_dict": model.state_dict(),
            "classes": {0: "__background__", **{i + 1: name for i, name in enumerate(train_ds.cat_names)}},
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
            if bad_epochs >= args.patience:
                print("Early stopping.")
                break

    (out_dir / "classes.json").write_text(
        json.dumps({0: "__background__", **{i + 1: name for i, name in enumerate(train_ds.cat_names)}}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Selesai. Best: {best_path}")


if __name__ == "__main__":
    main()
