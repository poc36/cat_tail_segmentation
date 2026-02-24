import os
import random
from pathlib import Path

import cv2
import numpy as np
import albumentations as A

IMAGES_DIR = Path("images")
MASKS_DIR = Path("masks")
BACKGROUNDS_DIR = Path("backgrounds")
LABELS_DIR = Path("labels")

OUT_IMAGES_DIR = Path("images_synth_bg")
OUT_LABELS_DIR = Path("labels_synth_bg")

OUT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
OUT_LABELS_DIR.mkdir(parents=True, exist_ok=True)

# Лёгкая аугментация результата (чтобы формально использовать albumentations)
transform = A.Compose(
    [
        A.RandomBrightnessContrast(p=0.5),
        A.HueSaturationValue(p=0.5),
    ]
)

bg_paths = list(BACKGROUNDS_DIR.glob("*.*"))
assert bg_paths, "Папка backgrounds пуста — положи туда картинки для фона"


def load_random_background(target_h, target_w):
    bg_path = random.choice(bg_paths)
    bg = cv2.imread(str(bg_path))
    bg = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)
    bg = cv2.resize(bg, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return bg


for img_path in IMAGES_DIR.glob("*.jpg"):
    stem = img_path.stem
    mask_path = MASKS_DIR / f"{stem}.png"   # поменяй расширение, если другое
    label_path = LABELS_DIR / f"{stem}.txt"

    if not mask_path.exists() or not label_path.exists():
        continue

    # читаем кота и маску
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    h, w = img.shape[:2]

    # случайный фон
    bg = load_random_background(h, w)

    # бинарная маска хвоста 0/1
    tail = (mask > 127).astype(np.uint8)
    tail_3 = np.repeat(tail[:, :, None], 3, axis=2)

    # вырезаем хвост
    tail_pixels = img * tail_3

    # результат: фон + хвост
    result = bg.copy()
    result[tail_3 == 1] = tail_pixels[tail_3 == 1]

    # лёгкая аугментация всего изображения
    result = transform(image=result)["image"]

    # сохраняем
    out_img_path = OUT_IMAGES_DIR / f"{stem}_bg.jpg"
    cv2.imwrite(str(out_img_path), cv2.cvtColor(result, cv2.COLOR_RGB2BGR))

    # разметка та же (хвост на тех же координатах)
    out_label_path = OUT_LABELS_DIR / f"{stem}_bg.txt"
    with open(label_path, "r", encoding="utf-8") as f_in, \
         open(out_label_path, "w", encoding="utf-8") as f_out:
        f_out.write(f_in.read())

    print("synthetic with bg:", stem)
