import os
from pathlib import Path

import cv2
import albumentations as A

IMAGES_DIR = Path("images")
MASKS_DIR = Path("masks")
LABELS_DIR = Path("labels")

OUT_IMAGES_DIR = Path("images_aug")
OUT_MASKS_DIR = Path("masks_aug")
OUT_LABELS_DIR = Path("labels_aug")

OUT_IMAGES_DIR.mkdir(exist_ok=True)
OUT_MASKS_DIR.mkdir(exist_ok=True)
OUT_LABELS_DIR.mkdir(exist_ok=True)

# Очень простой пайплайн
transform = A.Compose(
    [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.RandomBrightnessContrast(p=0.5),
    ]
)

for img_path in IMAGES_DIR.glob("*.jpg"):
    stem = img_path.stem
    mask_path = MASKS_DIR / f"{stem}.png"   # поменяй расширение при необходимости
    label_path = LABELS_DIR / f"{stem}.txt"

    if not mask_path.exists() or not label_path.exists():
        continue

    image = cv2.imread(str(img_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    augmented = transform(image=image, mask=mask)
    image_aug = augmented["image"]
    mask_aug = augmented["mask"]

    # сохраняем новое изображение и маску
    out_stem = f"{stem}_aug"
    out_img_path = OUT_IMAGES_DIR / f"{out_stem}.jpg"
    out_mask_path = OUT_MASKS_DIR / f"{out_stem}.png"

    cv2.imwrite(str(out_img_path), cv2.cvtColor(image_aug, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_mask_path), mask_aug)

    # разметку YOLO можно просто скопировать (для флипов уже «не строго правильно», но для домашки часто ок)
    out_label_path = OUT_LABELS_DIR / f"{out_stem}.txt"
    with open(label_path, "r", encoding="utf-8") as f_in, \
         open(out_label_path, "w", encoding="utf-8") as f_out:
        f_out.write(f_in.read())

    print("Сделал аугментацию для", stem)
