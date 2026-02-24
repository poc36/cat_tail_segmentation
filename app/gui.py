import sys
import cv2
import numpy as np
from pathlib import Path

# сначала ultralytics (внутри он подтянет torch)
from ultralytics import YOLO

# потом уже PyQt
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QSlider, QMessageBox, QGroupBox,
    QStatusBar, QProgressBar
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont


class PredictionThread(QThread):
    """Поток для выполнения предсказаний без блокировки GUI"""
    finished = pyqtSignal(np.ndarray)
    error = pyqtSignal(str)

    def __init__(self, model, image, conf_threshold):
        super().__init__()
        self.model = model
        self.image = image
        self.conf_threshold = conf_threshold

    def run(self):
        try:
            # Предсказание
            results = self.model.predict(
                source=self.image,
                conf=self.conf_threshold,
                save=False,
                verbose=False
            )

            # Отрисовка результатов
            annotated_image = self.image.copy()
            result = results[0]

            if result.masks is not None:
                masks = result.masks.data.cpu().numpy()
                boxes = result.boxes.data.cpu().numpy()

                for mask, box in zip(masks, boxes):
                    # Изменение размера маски
                    mask_resized = cv2.resize(
                        mask,
                        (self.image.shape[1], self.image.shape[0])
                    )
                    mask_binary = (mask_resized > 0.5).astype(np.uint8)

                    # Делаем маску 3‑канальной, чтобы совпала с H×W×3
                    mask_3ch = np.repeat(
                        mask_binary[:, :, np.newaxis], 3, axis=2
                    ).astype(bool)

                    # Цветная маска (зеленый)
                    color_mask = np.zeros_like(self.image)
                    color_mask[:, :] = [0, 255, 0]

                    # Наложение полупрозрачной маски
                    alpha = 0.4
                    annotated_image[mask_3ch] = (
                        alpha * color_mask[mask_3ch] +
                        (1 - alpha) * annotated_image[mask_3ch]
                    ).astype(np.uint8)

                    # Контур
                    contours, _ = cv2.findContours(
                        mask_binary,
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE
                    )
                    cv2.drawContours(annotated_image, contours, -1, (0, 255, 0), 2)

                    # Текст с уверенностью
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

            self.finished.emit(annotated_image)

        except Exception as e:
            self.error.emit(str(e))


class CatTailSegmentationGUI(QMainWindow):
    def __init__(self):
        super().__init__()

        # Параметры
        self.model = None
        self.current_image = None
        self.original_image = None
        self.result_image = None
        self.conf_threshold = 0.25

        # Инициализация GUI
        self.init_ui()

        # Загрузка модели по умолчанию
        self.load_default_model()

    def init_ui(self):
        """Инициализация интерфейса"""
        self.setWindowTitle("Cat Tail Segmentation - GUI Application")
        self.setGeometry(100, 100, 1200, 800)

        # Центральный виджет
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Основной layout
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)

        # Левая панель - управление
        left_panel = self.create_control_panel()
        main_layout.addWidget(left_panel, 1)

        # Правая панель - отображение изображений
        right_panel = self.create_image_panel()
        main_layout.addWidget(right_panel, 3)

        # Статус бар
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Готов к работе")

        # Прогресс бар
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.status_bar.addPermanentWidget(self.progress_bar)

    def create_control_panel(self):
        """Создание панели управления"""
        panel = QGroupBox("Управление")
        layout = QVBoxLayout()

        # Заголовок
        title = QLabel("Cat Tail Segmentation")
        title.setFont(QFont("Arial", 16, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        # Кнопка загрузки модели
        self.btn_load_model = QPushButton("Загрузить модель")
        self.btn_load_model.clicked.connect(self.load_model)
        layout.addWidget(self.btn_load_model)

        # Статус модели
        self.model_status = QLabel("Модель: Не загружена")
        self.model_status.setWordWrap(True)
        layout.addWidget(self.model_status)

        layout.addSpacing(20)

        # Кнопка загрузки изображения
        self.btn_load_image = QPushButton("Загрузить изображение")
        self.btn_load_image.clicked.connect(self.load_image)
        self.btn_load_image.setEnabled(False)
        layout.addWidget(self.btn_load_image)

        # Кнопка предсказания
        self.btn_predict = QPushButton("Запустить сегментацию")
        self.btn_predict.clicked.connect(self.run_prediction)
        self.btn_predict.setEnabled(False)
        layout.addWidget(self.btn_predict)

        layout.addSpacing(20)

        # Слайдер порога уверенности
        conf_label = QLabel(f"Порог уверенности: {self.conf_threshold:.2f}")
        layout.addWidget(conf_label)

        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setMinimum(1)
        self.conf_slider.setMaximum(100)
        self.conf_slider.setValue(int(self.conf_threshold * 100))
        self.conf_slider.valueChanged.connect(
            lambda v: self.update_confidence(v, conf_label)
        )
        layout.addWidget(self.conf_slider)

        layout.addSpacing(20)

        # Кнопка сохранения результата
        self.btn_save = QPushButton("Сохранить результат")
        self.btn_save.clicked.connect(self.save_result)
        self.btn_save.setEnabled(False)
        layout.addWidget(self.btn_save)

        # Кнопка очистки
        self.btn_clear = QPushButton("Очистить")
        self.btn_clear.clicked.connect(self.clear_all)
        layout.addWidget(self.btn_clear)

        layout.addStretch()

        # Информация
        info = QLabel(
            "Инструкция:\n"
            "1. Загрузите обученную модель\n"
            "2. Загрузите изображение кота\n"
            "3. Настройте порог уверенности\n"
            "4. Запустите сегментацию\n"
            "5. Сохраните результат"
        )
        info.setWordWrap(True)
        info.setStyleSheet("QLabel { background-color: #f0f0f0; padding: 10px; }")
        layout.addWidget(info)

        panel.setLayout(layout)
        return panel

    def create_image_panel(self):
        """Создание панели отображения изображений"""
        panel = QGroupBox("Изображения")
        layout = QVBoxLayout()

        # Оригинальное изображение
        original_group = QGroupBox("Оригинал")
        original_layout = QVBoxLayout()
        self.original_label = QLabel()
        self.original_label.setAlignment(Qt.AlignCenter)
        self.original_label.setMinimumSize(400, 300)
        self.original_label.setStyleSheet("QLabel { background-color: #e0e0e0; }")
        self.original_label.setText("Загрузите изображение")
        original_layout.addWidget(self.original_label)
        original_group.setLayout(original_layout)

        # Результат сегментации
        result_group = QGroupBox("Результат сегментации")
        result_layout = QVBoxLayout()
        self.result_label = QLabel()
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setMinimumSize(400, 300)
        self.result_label.setStyleSheet("QLabel { background-color: #e0e0e0; }")
        self.result_label.setText("Результат появится здесь")
        result_layout.addWidget(self.result_label)
        result_group.setLayout(result_layout)

        layout.addWidget(original_group)
        layout.addWidget(result_group)

        panel.setLayout(layout)
        return panel

    def load_default_model(self):
        """Загрузка модели по умолчанию"""
        default_model_path = Path('runs/segment/cat_tail/weights/best.pt')

        if default_model_path.exists():
            try:
                self.model = YOLO(str(default_model_path))
                self.model_status.setText(f"Модель: {default_model_path.name}")
                self.btn_load_image.setEnabled(True)
                self.status_bar.showMessage("Модель загружена успешно")
            except Exception as e:
                self.model_status.setText(f"Ошибка: {str(e)[:50]}")

    def load_model(self):
        """Загрузка модели из файла"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите модель YOLO",
            "",
            "YOLO Models (*.pt);;All Files (*)"
        )

        if file_path:
            try:
                self.model = YOLO(file_path)
                self.model_status.setText(f"Модель: {Path(file_path).name}")
                self.btn_load_image.setEnabled(True)
                self.status_bar.showMessage("Модель загружена успешно")
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Не удалось загрузить модель:\n{str(e)}")

    def load_image(self):
        """Загрузка изображения"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите изображение",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp);;All Files (*)"
        )

        if file_path:
            try:
                # Загрузка изображения
                self.original_image = cv2.imread(file_path)
                self.current_image = self.original_image.copy()

                # Отображение оригинала
                self.display_image(self.original_image, self.original_label)

                # Активация кнопки предсказания
                self.btn_predict.setEnabled(True)
                self.status_bar.showMessage(f"Изображение загружено: {Path(file_path).name}")

            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Не удалось загрузить изображение:\n{str(e)}")

    def run_prediction(self):
        """Запуск предсказания"""
        if self.model is None or self.current_image is None:
            return

        # Блокировка кнопок во время обработки
        self.btn_predict.setEnabled(False)
        self.btn_load_image.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Индикатор загрузки
        self.status_bar.showMessage("Выполняется сегментация...")

        # Запуск в отдельном потоке
        self.prediction_thread = PredictionThread(
            self.model,
            self.current_image,
            self.conf_threshold
        )
        self.prediction_thread.finished.connect(self.on_prediction_finished)
        self.prediction_thread.error.connect(self.on_prediction_error)
        self.prediction_thread.start()

    def on_prediction_finished(self, result_image):
        """Обработка завершения предсказания"""
        self.result_image = result_image
        self.display_image(result_image, self.result_label)

        # Разблокировка кнопок
        self.btn_predict.setEnabled(True)
        self.btn_load_image.setEnabled(True)
        self.btn_save.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_bar.showMessage("Сегментация завершена")

    def on_prediction_error(self, error_msg):
        """Обработка ошибки предсказания"""
        QMessageBox.critical(self, "Ошибка", f"Ошибка при сегментации:\n{error_msg}")

        self.btn_predict.setEnabled(True)
        self.btn_load_image.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_bar.showMessage("Ошибка сегментации")

    def display_image(self, cv_image, label):
        """Отображение изображения в QLabel"""
        # Конвертация BGR в RGB
        rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w

        # Создание QImage
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)

        # Масштабирование под размер label
        pixmap = QPixmap.fromImage(qt_image)
        scaled_pixmap = pixmap.scaled(
            label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        label.setPixmap(scaled_pixmap)

    def update_confidence(self, value, label):
        """Обновление порога уверенности"""
        self.conf_threshold = value / 100.0
        label.setText(f"Порог уверенности: {self.conf_threshold:.2f}")

    def save_result(self):
        """Сохранение результата"""
        if self.result_image is None:
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить результат",
            "result.png",
            "Images (*.png *.jpg *.jpeg *.bmp)"
        )

        if file_path:
            try:
                cv2.imwrite(file_path, self.result_image)
                self.status_bar.showMessage(f"Результат сохранен: {Path(file_path).name}")
                QMessageBox.information(self, "Успех", "Результат успешно сохранен!")
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Не удалось сохранить:\n{str(e)}")

    def clear_all(self):
        """Очистка всех данных"""
        self.current_image = None
        self.original_image = None
        self.result_image = None

        self.original_label.clear()
        self.original_label.setText("Загрузите изображение")
        self.result_label.clear()
        self.result_label.setText("Результат появится здесь")

        self.btn_predict.setEnabled(False)
        self.btn_save.setEnabled(False)

        self.status_bar.showMessage("Данные очищены")


def main():
    app = QApplication(sys.argv)

    # Установка стиля
    app.setStyle('Fusion')

    # Создание и отображение окна
    window = CatTailSegmentationGUI()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
