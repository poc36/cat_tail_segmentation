from pathlib import Path
import requests

# Папка с твоими YOLO-разметками
LABELS_DIR = Path("labels")

# Куда качаем фоны
OUT_DIR = Path("backgrounds")
OUT_DIR.mkdir(exist_ok=True)

def main():
    num_labels = len(list(LABELS_DIR.glob("*.txt")))
    if num_labels == 0:
        print("В папке labels нет .txt — нечего синтезировать.")
        return

    print(f"Найдено {num_labels} размеченных хвостов (.txt файлов).")
    print("Скачаем столько же фонов с picsum.photos")

    session = requests.Session()

    for i in range(1, num_labels + 1):
        # каждый запрос вернёт случайную картинку 800x600
        url = "https://picsum.photos/800/600"
        print(f"[{i}/{num_labels}] скачиваю {url}")
        try:
            resp = session.get(url, timeout=20)
            resp.raise_for_status()
            out_path = OUT_DIR / f"bg_{i:03d}.jpg"
            with open(out_path, "wb") as f:
                f.write(resp.content)
            print("  ->", out_path)
        except Exception as e:
            print("  !! ошибка:", e)

    print("Готово, фоны в папке", OUT_DIR)

if __name__ == "__main__":
    main()
