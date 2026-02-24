import json
import os
from pathlib import Path
from typing import Dict, List

def load_coco_annotations(coco_json_path: str):
    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco["images"]}
    annotations_by_image: Dict[int, List[dict]] = {}
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue  # YOLO-seg не любит RLE/маски толпы
        img_id = ann["image_id"]
        annotations_by_image.setdefault(img_id, []).append(ann)

    categories = {cat["id"]: cat["name"] for cat in coco["categories"]}
    return images, annotations_by_image, categories


def coco_seg_to_yolo_line(ann: dict, img_w: int, img_h: int, cat_id_to_yolo_id: Dict[int, int]) -> str:
    """
    Делает одну строку YOLO-seg:
    class x1 y1 x2 y2 ... xN yN
    """
    cat_id = ann["category_id"]
    if cat_id not in cat_id_to_yolo_id:
        return ""  # если вдруг категория не сопоставлена

    class_id = cat_id_to_yolo_id[cat_id]

    seg_all = ann.get("segmentation", [])
    if not seg_all:
        return ""

    # В COCO segmentation — список списков, каждый внутренний список — один полигон
    # Для простоты берём первый полигон (для хвоста обычно один)
    seg = seg_all[0]

    # seg: [x1, y1, x2, y2, ...]
    if len(seg) < 6:
        return ""

    coords = []
    # нормируем координаты в [0, 1]
    for i in range(0, len(seg), 2):
        x = seg[i] / img_w
        y = seg[i + 1] / img_h
        coords.append(f"{x:.6f} {y:.6f}")

    if not coords:
        return ""

    line = f"{class_id} " + " ".join(coords)
    return line


def convert_coco_to_yolo_seg(
    coco_json_path: str,
    images_dir: str,
    labels_dir: str,
    cat_name_to_yolo_id: Dict[str, int],
):
    os.makedirs(labels_dir, exist_ok=True)

    images, anns_by_img, categories = load_coco_annotations(coco_json_path)

    # Маппинг COCO category_id -> YOLO class_id
    cat_id_to_yolo_id = {}
    for cat_id, cat_name in categories.items():
        if cat_name in cat_name_to_yolo_id:
            cat_id_to_yolo_id[cat_id] = cat_name_to_yolo_id[cat_name]

    print("Категории COCO:", categories)
    print("Маппинг COCO->YOLO:", cat_id_to_yolo_id)

    for img_id, img_info in images.items():
        file_name = img_info["file_name"]
        img_w = img_info["width"]
        img_h = img_info["height"]

        stem = Path(file_name).stem
        label_path = os.path.join(labels_dir, f"{stem}.txt")

        anns = anns_by_img.get(img_id, [])
        lines = []
        for ann in anns:
            line = coco_seg_to_yolo_line(ann, img_w, img_h, cat_id_to_yolo_id)
            if line:
                lines.append(line)

        if not lines:
            # Можно либо создать пустой .txt, либо пропустить
            # Для YOLO лучше сделать пустой файл, чтобы картинка считалась "без объектов"
            open(label_path, "w", encoding="utf-8").close()
        else:
            with open(label_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))


if __name__ == "__main__":
    # === НАСТРОЙКА ПОД ТВОЙ ДАТАСЕТ ===
    # путь к COCO-аннотациям, которые выгрузил из CVAT
    coco_json_path = "dataset/annotations/instances_default.json"

    # папка с картинками (для YOLO важно совпадение имён, но не обязательно использовать здесь)
    images_dir = "dataset/images"  # можно не трогать

    # куда положить YOLO-лейблы
    labels_dir = "dataset/labels"

    # твой единственный класс
    cat_name_to_yolo_id = {
        "cat_tail": 0,  # имя категории в COCO (как в CVAT), индекс класса для YOLO
    }

    convert_coco_to_yolo_seg(
        coco_json_path=coco_json_path,
        images_dir=images_dir,
        labels_dir=labels_dir,
        cat_name_to_yolo_id=cat_name_to_yolo_id,
    )

    print("Готово: YOLO-seg .txt лежат в", labels_dir)
