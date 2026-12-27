from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QPushButton
)

from PySide6.QtCore import QTimer, QThread, Signal

from ui.drawing_widget import DrawingWidget
from ui.probability_row import ProbabilityRow

from predict.image_processing import prepare_image
from predict.predict import PredictionWorker
from predict.predict_utils import (
    update_predictions,
    reset_rows
)


class MainWindow(QMainWindow):

    prediction_requested = Signal(int, object)

    def __init__(self):
        super().__init__()

        self.setWindowTitle("MNIST Recognizer")
        self.resize(1000, 600)

        # Основные состояния
        self.prediction_running = False
        self.prediction_token = 0

        # Создаём холст
        self.drawing_widget = DrawingWidget()

        # Создаём строки вероятностей
        self.rows_mlp = []
        self.rows_cnn = []

        layout_mlp = QVBoxLayout()
        layout_cnn = QVBoxLayout()

        layout_mlp.addWidget(QLabel("MLP"))
        layout_cnn.addWidget(QLabel("CNN"))

        for digit in range(10):
            row_mlp = ProbabilityRow(digit)
            row_cnn = ProbabilityRow(digit)

            self.rows_mlp.append(row_mlp)
            self.rows_cnn.append(row_cnn)

            layout_mlp.addWidget(row_mlp)
            layout_cnn.addWidget(row_cnn)

        # Кнопка очистки
        self.button_clear = QPushButton("Clear")
        self.button_clear.clicked.connect(self.clear_drawing)

        # Главный layout
        main_layout = QHBoxLayout()

        main_layout.addLayout(layout_mlp)
        main_layout.addLayout(layout_cnn)

        drawing_layout = QVBoxLayout()
        drawing_layout.addWidget(self.drawing_widget)
        drawing_layout.addWidget(self.button_clear)

        main_layout.addLayout(drawing_layout)

        central_widget = QWidget()
        central_widget.setLayout(main_layout)

        self.setCentralWidget(central_widget)

        # Создаём поток
        self.thread = QThread(self)

        self.worker = PredictionWorker()
        self.worker.moveToThread(self.thread)

        self.prediction_requested.connect(self.worker.predict)
        self.worker.prediction_ready.connect(
            self.handle_predictions
        )

        self.thread.start()

        # Таймер
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_prediction)
        self.timer.start(100)

    def update_prediction(self):
        if not self.drawing_widget.has_drawing:
            return

        # Не отправляем новое задание,
        # пока предыдущее ещё выполняется
        if self.prediction_running:
            return

        image_tensor = prepare_image(
            self.drawing_widget.image
        )

        self.prediction_running = True

        self.prediction_requested.emit(
            self.prediction_token,
            image_tensor
        )

    def handle_predictions(
        self,
        token,
        probs_mlp,
        probs_cnn
    ):
        self.prediction_running = False

        # Игнорируем устаревший результат
        if token != self.prediction_token:
            return

        update_predictions(
            self.rows_mlp,
            self.rows_cnn,
            probs_mlp,
            probs_cnn
        )

    def clear_drawing(self):
        self.prediction_token += 1

        self.drawing_widget.clear()

        reset_rows(
            self.rows_mlp,
            self.rows_cnn
        )

    def closeEvent(self, event):
        self.timer.stop()

        self.thread.quit()
        self.thread.wait()

        event.accept()