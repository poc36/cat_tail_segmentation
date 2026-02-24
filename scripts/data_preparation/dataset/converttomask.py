from pathlib import Path
import cv2
import numpy as np

SRC_DIR = Path("SegmentationClass")   # откуда
DST_DIR = Path("masks")               # куда
DST_DIR.mkdir(exist_ok=True)

for path in SRC_DIR.glob("*.png"):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    # все пиксели > 0 считаем хвостом
    bin_mask = np.where(mask > 0, 255, 0).astype("uint8")
    out_path = DST_DIR / path.name
    cv2.imwrite(str(out_path), bin_mask)

    print("saved", out_path)
