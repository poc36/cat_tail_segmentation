"""
Скрипт для проверки готовности датасета к обучению
"""

from pathlib import Path
import sys


def check_dataset():
    """Проверка структуры и содержимого датасета"""
    
    # Определение корневой директории
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    
    print("=" * 60)
    print("ПРОВЕРКА ДАТАСЕТА")
    print("=" * 60)
    print(f"\n📁 Корень проекта: {project_root.absolute()}")
    
    # Проверка структуры директорий
    data_dir = project_root / 'data'
    images_train = data_dir / 'images' / 'train'
    images_val = data_dir / 'images' / 'val'
    labels_train = data_dir / 'labels' / 'train'
    labels_val = data_dir / 'labels' / 'val'
    config_file = data_dir / 'cat_tail.yaml'
    
    print("\n📋 Проверка структуры директорий:")
    
    dirs_to_check = {
        'data/': data_dir,
        'data/images/train/': images_train,
        'data/images/val/': images_val,
        'data/labels/train/': labels_train,
        'data/labels/val/': labels_val,
    }
    
    all_dirs_exist = True
    for name, path in dirs_to_check.items():
        exists = path.exists()
        status = "✅" if exists else "❌"
        print(f"   {status} {name}: {'Существует' if exists else 'НЕ НАЙДЕНА'}")
        if not exists:
            all_dirs_exist = False
    
    # Проверка конфигурационного файла
    print(f"\n📄 Конфигурационный файл:")
    config_exists = config_file.exists()
    status = "✅" if config_exists else "❌"
    print(f"   {status} {config_file.name}: {'Существует' if config_exists else 'НЕ НАЙДЕН'}")
    
    if not all_dirs_exist or not config_exists:
        print("\n" + "=" * 60)
        print("❌ ОШИБКА: Структура датасета неполная!")
        print("=" * 60)
        print("\n💡 РЕШЕНИЕ:")
        print("   Запустите команду для создания структуры:")
        print(f"   cd {project_root}")
        print("   mkdir -p data/images/train data/images/val data/labels/train data/labels/val")
        return False
    
    # Подсчет файлов
    print("\n📊 Содержимое датасета:")
    
    # Изображения
    train_images = list(images_train.glob('*.jpg')) + list(images_train.glob('*.png'))
    val_images = list(images_val.glob('*.jpg')) + list(images_val.glob('*.png'))
    
    print(f"   Обучающие изображения: {len(train_images)}")
    print(f"   Валидационные изображения: {len(val_images)}")
    
    # Метки
    train_labels = list(labels_train.glob('*.txt'))
    val_labels = list(labels_val.glob('*.txt'))
    
    print(f"   Обучающие метки: {len(train_labels)}")
    print(f"   Валидационные метки: {len(val_labels)}")
    
    # Анализ
    print("\n" + "=" * 60)
    
    if len(train_images) == 0:
        print("❌ КРИТИЧЕСКАЯ ОШИБКА: Нет обучающих изображений!")
        print("=" * 60)
        print("\n💡 ЧТО НУЖНО СДЕЛАТЬ:")
        print("\n1️⃣  Соберите изображения котов (минимум 30 штук)")
        print("    - Скачайте с Unsplash, Pexels, или используйте свои фото")
        print("    - Разнообразие: разные породы, позы, освещение")
        print("\n2️⃣  Разметьте хвосты в CVAT или LabelMe:")
        print("    • CVAT: https://cvat.ai")
        print("    • Создайте проект, добавьте класс 'cat_tail'")
        print("    • Разметьте хвосты полигонами")
        print("    • Экспортируйте в формате YOLO 1.1")
        print("\n3️⃣  Распределите файлы:")
        print(f"    • 80% в {images_train.relative_to(project_root)}")
        print(f"    • 20% в {images_val.relative_to(project_root)}")
        print(f"    • Соответствующие .txt в labels/train/ и labels/val/")
        print("\n📚 Подробные инструкции в QUICKSTART.md")
        return False
    
    if len(train_images) < 10:
        print("⚠️  ПРЕДУПРЕЖДЕНИЕ: Мало обучающих изображений!")
        print("=" * 60)
        print(f"   Найдено: {len(train_images)}")
        print("   Рекомендуется: минимум 30, оптимально 50+")
        print("\n   С таким количеством данных модель может:")
        print("   - Переобучиться")
        print("   - Показать низкую точность (mAP < 0.5)")
        print("   - Плохо работать на новых данных")
    
    if len(train_images) < len(train_labels):
        print("\n⚠️  ПРЕДУПРЕЖДЕНИЕ: Меток больше, чем изображений!")
        print(f"   Изображений: {len(train_images)}")
        print(f"   Меток: {len(train_labels)}")
        print("   Проверьте соответствие имен файлов")
    
    if len(train_images) > len(train_labels):
        print("\n⚠️  ПРЕДУПРЕЖДЕНИЕ: Изображений больше, чем меток!")
        print(f"   Изображений: {len(train_images)}")
        print(f"   Меток: {len(train_labels)}")
        missing = len(train_images) - len(train_labels)
        print(f"   Не размечено: {missing} изображений")
        print("\n   💡 Все изображения должны иметь соответствующие .txt файлы")
    
    # Проверка соответствия имен
    train_image_stems = {img.stem for img in train_images}
    train_label_stems = {lbl.stem for lbl in train_labels}
    
    missing_labels = train_image_stems - train_label_stems
    if missing_labels:
        print(f"\n⚠️  Не найдены метки для {len(missing_labels)} изображений:")
        for stem in list(missing_labels)[:5]:
            print(f"   - {stem}.txt")
        if len(missing_labels) > 5:
            print(f"   ... и еще {len(missing_labels) - 5}")
    
    # Проверка формата меток
    print("\n🔍 Проверка формата меток:")
    
    sample_labels = list(train_labels)[:3]
    format_ok = True
    
    for label_file in sample_labels:
        with open(label_file, 'r') as f:
            lines = f.readlines()
            
        if not lines:
            print(f"   ⚠️  {label_file.name}: пустой файл!")
            format_ok = False
            continue
        
        for i, line in enumerate(lines):
            parts = line.strip().split()
            if len(parts) < 8:  # class_id + минимум 3 точки (6 координат)
                print(f"   ⚠️  {label_file.name}, строка {i+1}: недостаточно координат!")
                format_ok = False
            
            try:
                class_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
                
                # Проверка нормализации
                if any(x < 0 or x > 1 for x in coords):
                    print(f"   ⚠️  {label_file.name}: координаты не нормализованы (должны быть 0-1)")
                    format_ok = False
            except ValueError:
                print(f"   ⚠️  {label_file.name}, строка {i+1}: ошибка формата!")
                format_ok = False
    
    if format_ok and sample_labels:
        print("   ✅ Формат меток корректный")
    
    # Итоговая оценка
    print("\n" + "=" * 60)
    
    if len(train_images) >= 30 and len(train_images) == len(train_labels) and format_ok:
        print("✅ ДАТАСЕТ ГОТОВ К ОБУЧЕНИЮ!")
        print("=" * 60)
        print("\n🚀 СЛЕДУЮЩИЕ ШАГИ:")
        print("\n   Запустите обучение:")
        print(f"   cd {project_root}")
        print("   python scripts/train.py --epochs 150 --batch 16 --freeze 10")
        print("\n   Или для быстрого теста:")
        print("   python scripts/train.py --epochs 50 --batch 8")
        return True
    
    elif len(train_images) >= 10:
        print("⚠️  ДАТАСЕТ ГОТОВ, НО РЕКОМЕНДУЮТСЯ УЛУЧШЕНИЯ")
        print("=" * 60)
        print("\n   Можно начать обучение, но результаты могут быть:")
        print("   - mAP50: 0.40-0.60 (низкая точность)")
        print("   - Переобучение на малом датасете")
        print("\n   💡 Рекомендуется добавить больше изображений (до 50+)")
        return True
    
    else:
        print("❌ ДАТАСЕТ НЕ ГОТОВ")
        print("=" * 60)
        print("\n   Следуйте инструкциям выше для подготовки данных")
        return False


if __name__ == "__main__":
    try:
        result = check_dataset()
        sys.exit(0 if result else 1)
    except Exception as e:
        print(f"\n❌ Ошибка при проверке датасета: {e}")
        sys.exit(1)
