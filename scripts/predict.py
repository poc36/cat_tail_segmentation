"""
Скрипт для инференса модели сегментации хвостов котов
Поддерживает изображения и видео
"""

from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import argparse


class CatTailPredictor:
    def __init__(self, model_path='runs/segment/cat_tail/weights/best.pt'):
        """
        Инициализация предиктора

        Args:
            model_path: путь к обученной модели
        """
        self.model = YOLO(model_path)
        print(f"✓ Модель загружена: {model_path}")

    def predict_image(self, image_path, conf_threshold=0.25, save_path=None, show=False):
        """
        Предсказание на одном изображении

        Args:
            image_path: путь к изображению
            conf_threshold: порог уверенности
            save_path: путь для сохранения результата
            show: показать результат

        Returns:
            annotated_image: изображение с наложенной маской
        """
        # Загрузка изображения
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Не удалось загрузить изображение: {image_path}")

        # Предсказание
        results = self.model.predict(
            source=image,
            conf=conf_threshold,
            save=False,
            verbose=False
        )

        # Получение результата
        result = results[0]

        # Создание копии изображения для отрисовки
        annotated_image = image.copy()

        # Если есть маски
        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()
            boxes = result.boxes.data.cpu().numpy()

            for mask, box in zip(masks, boxes):
                # Изменение размера маски до размера изображения
                mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]))
                mask_binary = (mask_resized > 0.5).astype(np.uint8)

                # Делаем маску 3‑канальной, чтобы совпала с H×W×3
                mask_3ch = np.repeat(mask_binary[:, :, np.newaxis], 3, axis=2).astype(bool)

                # Создание цветной маски (зеленый цвет с прозрачностью)
                color_mask = np.zeros_like(image)
                color_mask[:, :] = [0, 255, 0]  # Зеленый цвет

                # Наложение полупрозрачной маски
                alpha = 0.4
                annotated_image[mask_3ch] = (
                    alpha * color_mask[mask_3ch] +
                    (1 - alpha) * annotated_image[mask_3ch]
                ).astype(np.uint8)

                # Отрисовка контура (по 2D‑маске)
                contours, _ = cv2.findContours(
                    mask_binary,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(annotated_image, contours, -1, (0, 255, 0), 2)

                # Добавление текста с уверенностью
                confidence = float(box[4])
                x1, y1 = int(box[0]), int(box[1])
                label = f"Cat Tail: {confidence:.2f}"
                cv2.putText(
                    annotated_image,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        # Сохранение результата
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path), annotated_image)
            print(f"✓ Результат сохранен: {save_path}")

        # Показ результата
        if show:
            cv2.imshow('Cat Tail Segmentation', annotated_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return annotated_image

    def predict_video(self, video_path, conf_threshold=0.25, save_path=None, show=False):
        """
        Предсказание на видео

        Args:
            video_path: путь к видео
            conf_threshold: порог уверенности
            save_path: путь для сохранения результата
            show: показать результат
        """
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"Не удалось открыть видео: {video_path}")

        # Параметры видео
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Создание VideoWriter если нужно сохранить
        writer = None
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(save_path), fourcc, fps, (width, height))

        print(f"Обработка видео: {total_frames} кадров, {fps} FPS")

        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Предсказание на кадре
            results = self.model.predict(
                source=frame,
                conf=conf_threshold,
                save=False,
                verbose=False
            )

            # Отрисовка результатов
            annotated_frame = frame.copy()
            result = results[0]

            if result.masks is not None:
                masks = result.masks.data.cpu().numpy()
                boxes = result.boxes.data.cpu().numpy()

                for mask, box in zip(masks, boxes):
                    mask_resized = cv2.resize(mask, (width, height))
                    mask_binary = (mask_resized > 0.5).astype(np.uint8)

                    # 3‑канальная маска
                    mask_3ch = np.repeat(mask_binary[:, :, np.newaxis], 3, axis=2).astype(bool)

                    # Цветная маска
                    color_mask = np.zeros_like(frame)
                    color_mask[:, :] = [0, 255, 0]

                    # Наложение
                    alpha = 0.4
                    annotated_frame[mask_3ch] = (
                        alpha * color_mask[mask_3ch] +
                        (1 - alpha) * annotated_frame[mask_3ch]
                    ).astype(np.uint8)

                    # Контур
                    contours, _ = cv2.findContours(
                        mask_binary,
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE
                    )
                    cv2.drawContours(annotated_frame, contours, -1, (0, 255, 0), 2)

            # Сохранение кадра
            if writer:
                writer.write(annotated_frame)

            # Показ кадра
            if show:
                cv2.imshow('Cat Tail Segmentation - Video', annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            frame_count += 1
            if frame_count % 30 == 0:
                print(f"Обработано кадров: {frame_count}/{total_frames}")

        # Освобождение ресурсов
        cap.release()
        if writer:
            writer.release()
            print(f"✓ Видео сохранено: {save_path}")
        if show:
            cv2.destroyAllWindows()

        print(f"✓ Обработка завершена: {frame_count} кадров")

    def predict_batch(self, image_dir, output_dir, conf_threshold=0.25):
        """
        Пакетная обработка изображений из директории

        Args:
            image_dir: директория с изображениями
            output_dir: директория для сохранения результатов
            conf_threshold: порог уверенности
        """
        image_dir = Path(image_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Поддерживаемые форматы
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        for ext in image_extensions:
            image_files.extend(image_dir.glob(f'*{ext}'))
            image_files.extend(image_dir.glob(f'*{ext.upper()}'))

        print(f"Найдено изображений: {len(image_files)}")

        for i, image_path in enumerate(image_files, 1):
            print(f"[{i}/{len(image_files)}] Обработка: {image_path.name}")

            output_path = output_dir / f"{image_path.stem}_result{image_path.suffix}"

            try:
                self.predict_image(
                    image_path=image_path,
                    conf_threshold=conf_threshold,
                    save_path=output_path,
                    show=False
                )
            except Exception as e:
                print(f"   ❌ Ошибка: {e}")

        print(f"\n✓ Пакетная обработка завершена: {len(image_files)} изображений")


def main():
    parser = argparse.ArgumentParser(description='Предсказание сегментации хвостов котов')
    parser.add_argument('--model', type=str,
                        default='runs/segment/cat_tail/weights/best.pt',
                        help='Путь к обученной модели')
    parser.add_argument('--source', type=str, required=True,
                        help='Путь к изображению, видео или директории')
    parser.add_argument('--output', type=str, default='output',
                        help='Путь для сохранения результатов')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Порог уверенности (0-1)')
    parser.add_argument('--show', action='store_true',
                        help='Показать результат')

    args = parser.parse_args()

    # Создание предиктора
    predictor = CatTailPredictor(model_path=args.model)

    source_path = Path(args.source)

    # Определение типа источника
    if source_path.is_file():
        # Проверка расширения
        if source_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
            # Изображение
            output_path = Path(args.output) / f"{source_path.stem}_result{source_path.suffix}"
            predictor.predict_image(
                image_path=source_path,
                conf_threshold=args.conf,
                save_path=output_path,
                show=args.show
            )
        elif source_path.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
            # Видео
            output_path = Path(args.output) / f"{source_path.stem}_result.mp4"
            predictor.predict_video(
                video_path=source_path,
                conf_threshold=args.conf,
                save_path=output_path,
                show=args.show
            )
        else:
            print(f"❌ Неподдерживаемый формат файла: {source_path.suffix}")

    elif source_path.is_dir():
        # Директория с изображениями
        predictor.predict_batch(
            image_dir=source_path,
            output_dir=args.output,
            conf_threshold=args.conf
        )

    else:
        print(f"❌ Источник не найден: {source_path}")


if __name__ == "__main__":
    main()
