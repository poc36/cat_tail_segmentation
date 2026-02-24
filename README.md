# Cat Tail Segmentation - Сегментация хвостов котов

## 📋 О проекте

Система компьютерного зрения для сегментации хвостов котов с использованием YOLOv8-seg и Transfer Learning.

**Автор**: Виталий Хатунцев  
**Телефон**: +7 (908) 133-89-12  
**Email**: hatvi@yandex.ru  
**Дата**: Февраль 2026


**Датасет**: 220 изображений (оригиналы + аугментации + синтетика)
**Модель**: YOLOv8n-seg с Transfer Learning

---

## 📚 Быстрая навигация

Если у вас уже есть готовый датасет:
1. `pip install -r requirements.txt`
2. `python scripts/check_dataset.py` - проверить данные
3. `python scripts/train.py --epochs 200 --batch 16 --freeze 5` - обучить
4. `python app/gui.py` - запустить GUI

Если делаете с нуля - читайте дальше! 👇

---

## 🔄 Полный процесс подготовки данных (как это было сделано)

### Шаг 1: Поиск и скачивание изображений котов

**Цель**: Собрать базу изображений котов с видимыми хвостами

**Скрипт**: `scripts/data_preparation/download_cats.py`

```bash
cd scripts/data_preparation
python download_cats.py
```

**Что настроить в скрипте**:
```python
NUM_IMAGES = 500          # Сколько скачать
OUTPUT_DIR = "dataset\images"  # Куда сохранить
```

**Что делает**:
- Скачивает случайные фото котов с https://cataas.com
- Сохраняет как `cat_001.jpg`, `cat_002.jpg`, и т.д.

**Результат**: Папка `dataset\images` с 500 изображениями котов

---

### Шаг 2: Ручная разметка хвостов в CVAT

**Цель**: Разметить хвосты полигонами для обучения модели

**Инструкция**:

1. Зайдите на https://cvat.ai (бесплатно, нужна регистрация)

2. Создайте новый проект:
   - Название: "Cat Tail Segmentation"
   - Добавьте label: `cat_tail`
   - Тип: **Polygon** (важно!)

3. Загрузите изображения из `dataset\images`

4. Разметьте хвосты:
   - Выберите инструмент **Polygon**
   - Обведите контур хвоста от основания до кончика
   - Старайтесь точно следовать контуру
   - Если хвост частично скрыт - размечайте только видимую часть

5. Экспортируйте данные:
   - Формат: **COCO 1.0** (важно!)
   - Формат: **Segmentation mask 1.1** (важно!)

6. Распакуйте экспорт COCO в папку `dataset\annotations`

Распакуйте экспорт Segmentation mask (только папку SegmentationClass) в папку `dataset`
**Скрипт**: `scripts\data_preparation\dataset\converttomask.py` конвертирует файлы из папки SegmentationClass в папку masks

**Результат**:
```
dataset/
├── images/              # Размеченные изображения
│   ├── cat_001.jpg
│   └── ...
├── masks/               # Маски (нужны для аугментации)
│   ├── cat_001.png
│   └── ...
└── annotations/
    └── instances_default.json  # COCO разметка
```

**Время**: 2-4 часа (основное время всего процесса!)

---

### Шаг 3: Конвертация COCO → YOLO

**Цель**: Преобразовать разметку из COCO формата в YOLO формат

**Скрипт**: `scripts/data_preparation/coco_to_yolo_seg.py`

**Что настроить в скрипте**:
```python
# В самом низу файла, в блоке if __name__ == "__main__":
coco_json_path = "dataset/annotations/instances_default.json"
images_dir = "dataset/images"
labels_dir = "dataset/labels"

cat_name_to_yolo_id = {
    "cat_tail": 0,  # Имя из CVAT → ID класса YOLO
}
```

Запустите:
```bash
cd scripts/data_preparation
python coco_to_yolo_seg.py
```

**Что делает**:
- Читает COCO JSON файл
- Конвертирует полигоны в YOLO формат
- Нормализует координаты (0-1)
- Создает `.txt` файлы с разметкой

**Формат YOLO**:
```
0 x1 y1 x2 y2 x3 y3 ... xn yn
```
- `0` - ID класса (cat_tail)
- `x, y` - нормализованные координаты точек полигона


### Шаг 4: Аугментация данных (простая)

**Цель**: Увеличить датасет в 2 раза с помощью аугментаций

**Скрипт**: `scripts\data_preparation\dataset\Albumentations.py`

**Что настроить в скрипте**:
```python
IMAGES_DIR = Path("images")      # Где изображения
MASKS_DIR = Path("masks")        # Где маски
LABELS_DIR = Path("labels")     # Где YOLO метки

OUT_IMAGES_DIR = Path("images_aug")
OUT_MASKS_DIR = Path("masks_aug")
OUT_LABELS_DIR = Path("labels_aug")
```

Запустите:
```bash
cd scripts/data_preparation/dataset
python Albumentations.py
```

**Что делает**:
- Применяет аугментации:
  - Горизонтальный flip (50%)
  - Вертикальный flip (20%)
  - Изменение яркости и контраста (50%)
- Сохраняет аугментированные изображения с суффиксом `_aug`
- Копирует соответствующие метки

**Результат**: 
```
images_aug/      # Аугментированные изображения
masks_aug/       # Аугментированные маски
labels_aug/      # Скопированные метки
```

---

### Шаг 5: Скачивание фонов для синтетики

**Цель**: Получить случайные фоны для создания синтетических данных

**Скрипт**: `scripts\data_preparation\dataset\auto_backgrounds_picsum.py`

**Что настроить в скрипте**:
```python
LABELS_DIR = Path("labels")  # Где YOLO метки
OUT_DIR = Path("backgrounds")             # Куда сохранить фоны
```

Запустите:
```bash
cd scripts/data_preparation/dataset
python auto_backgrounds_picsum.py
```

**Что делает**:
- Считает количество размеченных изображений
- Скачивает столько же случайных фонов с https://picsum.photos
- Размер каждого фона: 800x600

**Результат**: 
```
backgrounds/
├── bg_001.jpg
├── bg_002.jpg
└── ...
```

---

### Шаг 6: Создание синтетических данных с новыми фонами

**Цель**: Еще больше увеличить датасет, вставляя хвосты на разные фоны

**Скрипт**: `scripts/data_preparation/dataset/paste_tail_on_bg.py`

**Что настроить в скрипте**:
```python
IMAGES_DIR = Path("images")
MASKS_DIR = Path("masks")
BACKGROUNDS_DIR = Path("backgrounds")
LABELS_DIR = Path("labels")

OUT_IMAGES_DIR = Path("images_synth_bg")
OUT_LABELS_DIR = Path("labels_synth_bg")
```

Запустите:
```bash
cd scripts/data_preparation/dataset
python paste_tail_on_bg.py
```

**Что делает**:
- Для каждого изображения:
  - Загружает маску хвоста
  - Выбирает случайный фон
  - Вырезает хвост по маске
  - Вставляет на новый фон
  - Применяет легкую аугментацию (яркость, HSV)
  - Сохраняет с суффиксом `_bg`
- Координаты хвоста не меняются, поэтому метки просто копируются

**Результат**:
```
images_synth_bg/    # Синтетические изображения
labels_synth_bg/    # Скопированные метки
```

---

### Шаг 7: Объединение всех данных

**Цель**: Собрать все изображения и метки в одну папку

**Действия (вручную)**:


# 1. Оригиналы из images → data/images/train
# 2. Аугментированные из images_aug → data/images/train
# 3. Синтетику из images_synth_bg → data/images/train

# И соответствующие метки:
# 1. labels → data/labels/train
# 2. labels_aug → data/labels/train
# 3. labels_synth_bg → data/labels/train
```

---

### Шаг 8: Разделение на train/val

**Цель**: Разделить датасет 80/20 для обучения и валидации

**Действия (вручную или скриптом)**:

# Вручную или с помощью Python скрипта:
# - 80% (175 файлов) → data/images/train + data/labels/train
# - 20% (45 файла) → data/images/val + data/labels/val

# Важно: имена файлов должны совпадать!
# Например: cat_001.jpg → cat_001.txt
```

**Результат**:
```
data/
├── images/
│   ├── train/  (175 изображений)
│   └── val/    (45 изображения)
├── labels/
│   ├── train/  (175 .txt файлов)
│   └── val/    (45 .txt файла)
└── cat_tail.yaml
```

**Файл cat_tail.yaml**:
```yaml
# ВАЖНО: Используйте АБСОЛЮТНЫЙ путь с прямыми слэшами!
path: D:/полный/путь/к/проекту/data
train: images/train
val: images/val

names:
  0: cat_tail

nc: 1
```

---

## 🎓 Обучение модели

### Проверка датасета перед обучением

```bash
python scripts/check_dataset.py
```

Этот скрипт проверит:
- ✅ Наличие всех папок
- ✅ Количество изображений и меток
- ✅ Соответствие имен файлов
- ✅ Корректность формата YOLO

### Запуск обучения

**Для 220 изображений рекомендуется**:

```bash
python scripts/train.py --epochs 200 --batch 16 --freeze 5 --patience 40 --validate
```

**Параметры**:
- `--epochs 200` - достаточно для хорошей сходимости
- `--batch 16` - оптимальный размер для этого датасета
- `--freeze 5` - замораживаем только первые 5 слоев
- `--patience 40` - early stopping (остановка если нет улучшений)
- `--validate` - запустить валидацию после обучения


### Где найти результаты

```
runs/segment/cat_tail/
├── weights/
│   ├── best.pt           # Лучшая модель - используйте эту!
│   └── last.pt           # Последняя эпоха
├── results.png           # Графики обучения
├── confusion_matrix.png
├── F1_curve.png
└── val_batch0_pred.png   # Примеры предсказаний
```

---

## 🔮 Использование модели

### Предсказание на изображении

```bash
python scripts/predict.py \
    --model runs/segment/cat_tail/weights/best.pt \
    --source путь/к/фото/кота.jpg \
    --conf 0.25 \
    --show
```

### Предсказание на видео

```bash
python scripts/predict.py \
    --model runs/segment/cat_tail/weights/best.pt \
    --source путь/к/видео.mp4 \
    --output результат.mp4
```
python predict.py ^
  --model ../runs/segment/cat_tail/weights/best.pt ^
  --source ../data/test/test.jpg ^
  --output ../runs/segment/preds
  
### GUI приложение

```bash
python app/gui.py
```

**Возможности GUI**:
1. Загрузка модели (выбрать .pt файл)
2. Загрузка изображения
3. Настройка порога уверенности (слайдер)
4. Запуск сегментации
5. Просмотр результата
6. Сохранение результата


---

## 🐛 Решение проблем

### "Dataset images not found"

**Проблема**: YOLO не может найти изображения

**Решение**: В файле `data/cat_tail.yaml` используйте **абсолютный путь** с **прямыми слэшами**:

```yaml
# ❌ Неправильно:
path: data
path: D:\путь\с\обратными\слэшами

# ✅ Правильно:
path: D:/Job/Intehros/cat_tail_segmentation/data
```

### "CUDA out of memory"

**Проблема**: Недостаточно видеопамяти

**Решение**: Уменьшите batch size:
```bash
python scripts/train.py --batch 8  # или даже --batch 4
```

### "No labels found"

**Проблема**: Нет файлов `.txt` в `data/labels/train/`

**Решение**: 
1. Проверьте, что вы выполнили Шаг 3 (конвертация COCO → YOLO)
2. Убедитесь, что имена файлов совпадают: `cat_001.jpg` → `cat_001.txt`

### Модель переобучается

**Признаки**: Train метрики хорошие, val метрики плохие

**Решение**:
- Увеличьте `--freeze` до 10-15
- Добавьте больше данных
- Проверьте качество разметки

---

## 💡 Советы

1. **Качество разметки** - самое важное! Лучше 30 хорошо размеченных фото, чем 100 плохих

2. **Разнообразие данных** - разные породы котов, позы, освещение, фоны

3. **Аугментация** - увеличивает эффективность датасета в 2-3 раза

4. **Синтетические данные** - помогают модели обобщаться на новые фоны

5. **Мониторинг обучения** - следите за графиками в `results.png`

6. **Тестирование** - проверяйте модель на новых фото из интернета, не из датасета!


---

## 👨‍💻 Автор

**Виталий Хатунцев**

📞 **Телефон**: +7 (908) 133-89-12  
📧 **Email**: hatvi@yandex.ru

**Проект**: Cat Tail Segmentation  
**Назначение**: Тестовое задание "Инженер компьютерного зрения"  
**Год**: 2026

