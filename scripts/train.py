"""
Скрипт обучения модели YOLOv8-seg для сегментации хвостов котов
Transfer Learning с предобученной моделью

Автор: Виталий Хатунцев
Email: hatvi@yandex.ru
Телефон: +7 (908) 133-89-12
"""

from ultralytics import YOLO
import torch
import yaml
from pathlib import Path
import argparse


class CatTailTrainer:
    def __init__(self, config_path='data/cat_tail.yaml', model_name='yolov8n-seg.pt'):
        self.config_path = config_path
        self.model_name = model_name
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f"🖥️  Используется устройство: {self.device}")
        
        # Загрузка предобученной модели
        self.model = YOLO(model_name)
        print(f"✓ Загружена предобученная модель: {model_name}")
    
    def train(self, 
              epochs=100,
              imgsz=640,
              batch=8,
              patience=20,
              freeze_backbone=False,
              freeze_layers=10):
        """
        Обучение модели с Transfer Learning
        
        Args:
            epochs: количество эпох
            imgsz: размер входного изображения
            batch: размер батча
            patience: early stopping patience
            freeze_backbone: заморозить backbone
            freeze_layers: количество слоев для заморозки (если freeze_backbone=True)
        """
        
        print("\n" + "=" * 60)
        print("Начало обучения модели")
        print("=" * 60)
        
        # Параметры обучения оптимизированы для малого датасета
        training_args = {
            'data': self.config_path,
            'epochs': epochs,
            'imgsz': imgsz,
            'batch': batch,
            'device': self.device,
            'patience': patience,
            
            # Оптимизация для малого датасета
            'optimizer': 'AdamW',
            'lr0': 0.001,  # Начальная learning rate (меньше для fine-tuning)
            'lrf': 0.01,   # Финальная learning rate
            'momentum': 0.937,
            'weight_decay': 0.0005,
            
            # Аугментации (важно для малого датасета)
            'hsv_h': 0.015,  # Изменение оттенка
            'hsv_s': 0.7,    # Изменение насыщенности
            'hsv_v': 0.4,    # Изменение яркости
            'degrees': 30,    # Поворот
            'translate': 0.1, # Сдвиг
            'scale': 0.5,     # Масштабирование
            'shear': 0.0,     # Сдвиг
            'perspective': 0.0,
            'flipud': 0.0,    # Вертикальное отражение
            'fliplr': 0.5,    # Горизонтальное отражение
            'mosaic': 1.0,    # Mosaic аугментация
            'mixup': 0.1,     # MixUp аугментация
            
            # Другие параметры
            'save': True,
            'save_period': 10,
            'cache': False,  # Кэширование изображений (True если достаточно RAM)
            'workers': 4,
            'project': 'runs/segment',
            'name': 'cat_tail',
            'exist_ok': True,
            'pretrained': True,
            'verbose': True,
            'seed': 42,
            'deterministic': True,
            
            # Валидация
            'val': True,
            'plots': True,
        }
        
        # Заморозка backbone для Transfer Learning
        if freeze_backbone and freeze_layers > 0:
            print(f"🔒 Заморозка первых {freeze_layers} слоев backbone")
            for i, (name, param) in enumerate(self.model.model.named_parameters()):
                if i < freeze_layers:
                    param.requires_grad = False
                    print(f"   Заморожен слой: {name}")
        
        # Запуск обучения
        try:
            results = self.model.train(**training_args)
            print("\n✓ Обучение завершено успешно!")
            return results
        except Exception as e:
            print(f"\n❌ Ошибка при обучении: {e}")
            raise
    
    def validate(self):
        """Валидация модели на val датасете"""
        print("\n" + "=" * 60)
        print("Валидация модели")
        print("=" * 60)
        
        metrics = self.model.val(data=self.config_path)
        
        print(f"\n📊 Метрики валидации:")
        print(f"   mAP50: {metrics.box.map50:.4f}")
        print(f"   mAP50-95: {metrics.box.map:.4f}")
        
        return metrics
    
    def export_model(self, format='onnx'):
        """Экспорт модели в различные форматы"""
        print(f"\n📦 Экспорт модели в формат {format}")
        
        export_path = self.model.export(format=format)
        print(f"✓ Модель экспортирована: {export_path}")
        
        return export_path


def main():
    parser = argparse.ArgumentParser(description='Обучение YOLOv8-seg для сегментации хвостов котов')
    parser.add_argument('--config', type=str, default='data/cat_tail.yaml',
                        help='Путь к конфигурационному файлу')
    parser.add_argument('--model', type=str, default='yolov8n-seg.pt',
                        help='Предобученная модель (yolov8n-seg.pt, yolov8s-seg.pt, etc.)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Количество эпох обучения')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Размер входного изображения')
    parser.add_argument('--batch', type=int, default=8,
                        help='Размер батча')
    parser.add_argument('--freeze', type=int, default=0,
                        help='Количество слоев для заморозки (0 = не замораживать)')
    parser.add_argument('--patience', type=int, default=20,
                        help='Early stopping patience')
    parser.add_argument('--validate', action='store_true',
                        help='Запустить валидацию после обучения')
    parser.add_argument('--export', type=str, default=None,
                        help='Экспортировать модель (onnx, torchscript, etc.)')
    
    args = parser.parse_args()
    
    # Определение корневой директории проекта
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    
    # Проверка наличия данных
    config_path = Path(args.config)
    
    # Если путь относительный и файл не найден, попробуем относительно корня проекта
    if not config_path.is_absolute() and not config_path.exists():
        config_path = project_root / args.config
    
    if not config_path.exists():
        print(f"❌ Конфигурационный файл не найден: {args.config}")
        print(f"   Проверено:")
        print(f"   - {Path(args.config).absolute()}")
        print(f"   - {config_path.absolute()}")
        print(f"\n📁 Текущая директория: {Path.cwd()}")
        print(f"📁 Корень проекта: {project_root}")
        print(f"\n💡 Решение:")
        print(f"   1. Запустите из корневой директории проекта:")
        print(f"      cd {project_root}")
        print(f"      python scripts/train.py [аргументы]")
        print(f"\n   2. ИЛИ укажите полный путь к конфигу:")
        print(f"      python train.py --config {project_root / 'data' / 'cat_tail.yaml'} [аргументы]")
        print(f"\n   3. ИЛИ создайте датасет в папке data/")
        return
    
    # Обновляем args.config на корректный путь
    args.config = str(config_path)
    
    # Создание тренера
    trainer = CatTailTrainer(
        config_path=args.config,
        model_name=args.model
    )
    
    # Обучение
    freeze_backbone = args.freeze > 0
    results = trainer.train(
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        freeze_backbone=freeze_backbone,
        freeze_layers=args.freeze
    )
    
    # Валидация
    if args.validate:
        trainer.validate()
    
    # Экспорт
    if args.export:
        trainer.export_model(format=args.export)
    
    print("\n" + "=" * 60)
    print("✓ Скрипт выполнен успешно!")
    print("=" * 60)
    print(f"\nОбученная модель сохранена в: runs/segment/cat_tail/weights/best.pt")
    print("Используйте эту модель для инференса в predict.py или app/gui.py")


if __name__ == "__main__":
    main()
