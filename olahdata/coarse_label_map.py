import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path


def normalize(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"\s+", "_", text)
    text = text.replace("'", "")
    return text


def coarse_class(raw_name: str) -> str:
    n = normalize(raw_name)

    # Dairy / drinks
    if any(k in n for k in ["milk", "yakult", "cavins", "pepsi", "sprite", "juice", "nescafe", "floridas_natural", "malee"]):
        return "beverage_dairy"

    # Noodles / savory instant food
    if any(k in n for k in ["indomie", "mie_sedap", "lemonilo", "pronas", "indofood", "sardens", "chiken_nugget", "nugget"]):
        return "instant_food"

    # Chips / crackers / savory snacks
    if any(k in n for k in ["doritos", "lays", "ruffles", "pringles", "cheetos", "chipnik", "panchos", "pitatos", "tos_tos", "snax", "cheezy", "cheest", "chiki", "twister", "haku", "japota", "pota", "nabati", "waffle", "chips", "popcorn"]):
        return "savory_snack"

    # Cereal / breakfast
    if any(k in n for k in ["cereal", "cheerios", "krave", "coco_pops", "frosted_flakes", "frosties", "golden_grahams", "honey_crunch", "corn_flakes", "koko_krunch", "just_right", "trix"]):
        return "cereal_breakfast"

    # Candy / chocolate / sweet
    if any(k in n for k in ["oreo", "snickers", "mars", "twix", "kit_kat", "milky_way", "m&ms", "haribo", "mentos", "pocky", "pop_tarts", "chocolate", "ruby", "sponge", "softmints", "yupi", "fruity", "pepero"]):
        return "sweet_snack"

    # Household / personal care
    if any(k in n for k in ["surf", "tixan", "omo", "rebo", "duck", "more", "comfort", "menstruasi", "whiskas", "intimus", "active_day", "extra_comfort", "cooling_fresh", "para_zone"]):
        return "household_personal"

    # Default
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalisasi label VOC menjadi kelas coarse yang lebih sedikit.")
    parser.add_argument("--ann_dir", default="dataset_voc/annotations")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    ann_dir = Path(args.ann_dir)
    if not ann_dir.exists():
        raise RuntimeError(f"Folder anotasi tidak ditemukan: {ann_dir}")

    changed_files = 0
    changed_objects = 0
    classes = {}

    for xml_path in ann_dir.glob("*.xml"):
        try:
            tree = ET.parse(xml_path)
        except Exception:
            continue
        root = tree.getroot()
        file_changed = False
        for obj in root.findall("object"):
            name_el = obj.find("name")
            if name_el is None:
                continue
            old = name_el.text or ""
            new = coarse_class(old)
            classes[new] = classes.get(new, 0) + 1
            if new != old:
                name_el.text = new
                file_changed = True
                changed_objects += 1
        if file_changed and not args.dry_run:
            tree.write(xml_path, encoding="utf-8", xml_declaration=True)
            changed_files += 1

    print(f"Selesai. XML berubah: {changed_files} | object berubah: {changed_objects}")
    print(f"Classes coarse: {len(classes)}")
    for k, v in sorted(classes.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"{k}\t{v}")


if __name__ == "__main__":
    main()
