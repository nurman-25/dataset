import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def make_empty_voc_xml(filename: str, width: int, height: int, depth: int = 3) -> ET.ElementTree:
    annotation = ET.Element("annotation")
    ET.SubElement(annotation, "folder").text = "images"
    ET.SubElement(annotation, "filename").text = filename
    size = ET.SubElement(annotation, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = str(depth)
    ET.SubElement(annotation, "segmented").text = "0"
    return ET.ElementTree(annotation)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Buat ulang XML template VOC dari folder images. XML lama akan dipindahkan ke folder backup_annotations."
    )
    parser.add_argument("--images_dir", default="dataset_voc/images")
    parser.add_argument("--ann_dir", default="dataset_voc/annotations")
    parser.add_argument("--backup_dir", default="dataset_voc/backup_annotations")
    parser.add_argument("--copy_images", action="store_true", help="Salin gambar ke folder images baru bila diperlukan")
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    ann_dir = Path(args.ann_dir)
    backup_dir = Path(args.backup_dir)

    if not images_dir.exists():
        raise RuntimeError(f"Folder images tidak ditemukan: {images_dir}")
    if not ann_dir.exists():
        raise RuntimeError(f"Folder annotations tidak ditemukan: {ann_dir}")

    backup_dir.mkdir(parents=True, exist_ok=True)
    moved = 0
    for xml_path in ann_dir.glob("*.xml"):
        target = backup_dir / xml_path.name
        shutil.move(str(xml_path), str(target))
        moved += 1

    created = 0
    for img_path in sorted(images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
            continue
        with Image.open(img_path) as im:
            width, height = im.size
            depth = len(im.getbands())
        xml_tree = make_empty_voc_xml(img_path.name, width, height, depth)
        xml_tree.write(ann_dir / f"{img_path.stem}.xml", encoding="utf-8", xml_declaration=True)
        created += 1

    print(f"Selesai. XML lama dipindah: {moved}")
    print(f"Template XML baru dibuat: {created}")
    print(f"Backup XML lama: {backup_dir}")
    print("Sekarang buka LabelImg dan isi ulang class + bounding box secara manual.")


if __name__ == "__main__":
    main()
