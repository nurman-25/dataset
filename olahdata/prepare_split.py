import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Split dataset VOC menjadi train/val dan buat anotasi JSON sederhana.")
    parser.add_argument("--images_dir", default="dataset_voc/images")
    parser.add_argument("--ann_dir", default="dataset_voc/annotations")
    parser.add_argument("--output_dir", default="dataset_split")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    ann_dir = Path(args.ann_dir)
    output_dir = Path(args.output_dir)
    if not images_dir.exists():
        raise RuntimeError(f"Folder images tidak ditemukan: {images_dir}")
    if not ann_dir.exists():
        raise RuntimeError(f"Folder annotations tidak ditemukan: {ann_dir}")

    image_paths = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in IMG_EXTS and (ann_dir / f"{p.stem}.xml").exists()])
    if len(image_paths) < 2:
        raise RuntimeError("Dataset terlalu sedikit untuk di-split.")

    # Bangun peta kategori global supaya id class konsisten di train dan val.
    all_names = []
    for xml_path in sorted(ann_dir.glob("*.xml")):
        try:
            root = ET.parse(xml_path).getroot()
        except Exception:
            continue
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip()
            if name:
                all_names.append(name)
    if not all_names:
        raise RuntimeError("Tidak ada label class ditemukan di XML.")
    global_categories = {name: idx + 1 for idx, name in enumerate(sorted(set(all_names)))}

    random.seed(args.seed)
    random.shuffle(image_paths)
    split_i = max(1, int(len(image_paths) * (1 - args.val_ratio)))
    train_paths = image_paths[:split_i]
    val_paths = image_paths[split_i:]
    if not val_paths:
        val_paths = train_paths[-1:]
        train_paths = train_paths[:-1]

    for split in ["train", "val"]:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "annotations" / split).mkdir(parents=True, exist_ok=True)

    def copy_and_build(paths, split_name):
        images = []
        annotations = []
        img_id = 1
        ann_id = 1
        for p in paths:
            xml_path = ann_dir / f"{p.stem}.xml"
            shutil.copy2(p, output_dir / "images" / split_name / p.name)
            shutil.copy2(xml_path, output_dir / "annotations" / split_name / xml_path.name)
            with Image.open(p) as im:
                width, height = im.size

            root = ET.parse(xml_path).getroot()
            images.append({"id": img_id, "file_name": p.name, "width": width, "height": height})
            for obj in root.findall("object"):
                name = (obj.findtext("name") or "").strip()
                if not name:
                    continue
                bnd = obj.find("bndbox")
                if bnd is None:
                    continue
                xmin = float(bnd.findtext("xmin", "0"))
                ymin = float(bnd.findtext("ymin", "0"))
                xmax = float(bnd.findtext("xmax", "0"))
                ymax = float(bnd.findtext("ymax", "0"))
                w = xmax - xmin
                h = ymax - ymin
                if w <= 0 or h <= 0:
                    continue
                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": global_categories[name],
                    "bbox": [xmin, ymin, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                })
                ann_id += 1
            img_id += 1

        coco = {
            "images": images,
            "annotations": annotations,
            "categories": [{"id": cid, "name": name, "supercategory": "product"} for name, cid in global_categories.items()],
        }
        (output_dir / "annotations" / f"instances_{split_name}.json").write_text(
            json.dumps(coco, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"{split_name}: {len(images)} images | {len(annotations)} annotations | {len(global_categories)} classes")

    copy_and_build(train_paths, "train")
    copy_and_build(val_paths, "val")
    print(f"Selesai. Output di: {output_dir}")


if __name__ == "__main__":
    main()
