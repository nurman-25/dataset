import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path


def normalize_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalisasi label pada XML VOC.")
    parser.add_argument("--ann_dir", default="dataset_voc/annotations")
    parser.add_argument("--map_file", default="label_map.json")
    args = parser.parse_args()

    ann_dir = Path(args.ann_dir)
    map_file = Path(args.map_file)
    if not ann_dir.exists():
        raise RuntimeError(f"Folder anotasi tidak ditemukan: {ann_dir}")
    if not map_file.exists():
        raise RuntimeError(f"File map label tidak ditemukan: {map_file}")

    rename_map = json.loads(map_file.read_text(encoding="utf-8"))
    rename_map = {normalize_text(k): normalize_text(v) for k, v in rename_map.items()}

    changed_files = 0
    changed_objects = 0

    for xml_path in ann_dir.glob("*.xml"):
        try:
            tree = ET.parse(xml_path)
        except Exception as e:
            print(f"[SKIP] {xml_path.name}: {e}")
            continue

        root = tree.getroot()
        file_changed = False
        for obj in root.findall("object"):
            name_el = obj.find("name")
            if name_el is None:
                continue
            raw = normalize_text(name_el.text or "")
            new_name = rename_map.get(raw, raw.replace(" ", "_"))
            if new_name != name_el.text:
                name_el.text = new_name
                file_changed = True
                changed_objects += 1

        if file_changed:
            tree.write(xml_path, encoding="utf-8", xml_declaration=True)
            changed_files += 1

    print(f"Selesai. XML berubah: {changed_files} | object berubah: {changed_objects}")


if __name__ == "__main__":
    main()
