import requests
import os
import time

# Конфигурация
NUM_IMAGES = 500        # Сколько фото нужно
OUTPUT_DIR = "dataset\images"  # Куда сохранять
URL = "https://cataas.com/cat" # URL, который отдает случайного кота

def download_cats():
    # Создаем папку, если нет
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created folder: {OUTPUT_DIR}")

    print(f"Starting download of {NUM_IMAGES} cat images...")

    for i in range(NUM_IMAGES):
        try:
            # Делаем запрос (добавляем timestamp, чтобы избежать кэширования одинаковых фото)
            response = requests.get(f"{URL}?t={time.time()}", timeout=10)
            
            if response.status_code == 200:
                file_path = os.path.join(OUTPUT_DIR, f"cat_{i+1:03d}.jpg")
                with open(file_path, "wb") as f:
                    f.write(response.content)
                print(f"[{i+1}/{NUM_IMAGES}] Downloaded: {file_path}")
            else:
                print(f"[{i+1}/{NUM_IMAGES}] Error: Status code {response.status_code}")
            
            # Небольшая пауза, чтобы не дудосить сервис
            time.sleep(0.5)
            
        except Exception as e:
            print(f"Error downloading image {i+1}: {e}")

    print("\nDone! Images are in the 'dataset\images' folder.")

if __name__ == "__main__":
    download_cats()