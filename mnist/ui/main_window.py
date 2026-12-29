from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QPushButton,
    QFrame
)

from PySide6.QtCore import QTimer, QThread, Signal, Qt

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

        self.setWindowTitle("Neural Vision")
        self.setMinimumSize(1050, 650)

        self.prediction_running = False
        self.prediction_token = 0

        self.rows_mlp = []
        self.rows_cnn = []

        self.setup_ui()
        self.setup_worker()
        self.setup_timer()

    def setup_ui(self):
        central = QWidget()
        central.setObjectName("centralWidget")

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(28, 24, 28, 24)
        root_layout.setSpacing(24)

        # HEADER
        header = QHBoxLayout()

        title_layout = QVBoxLayout()
        title_layout.setSpacing(3)

        title = QLabel("NEURAL VISION")
        title.setObjectName("mainTitle")

        subtitle = QLabel("MNIST DIGIT RECOGNITION")
        subtitle.setObjectName("subtitle")

        title_layout.addWidget(title)
        title_layout.addWidget(subtitle)

        self.status_label = QLabel("●  SYSTEM READY")
        self.status_label.setObjectName("statusLabel")

        header.addLayout(title_layout)
        header.addStretch()
        header.addWidget(self.status_label)

        root_layout.addLayout(header)

        # INTRO
        intro = QVBoxLayout()
        intro.setSpacing(5)

        heading = QLabel("Digit recognition")
        heading.setObjectName("heading")

        description = QLabel(
            "Draw a digit and compare predictions from two neural networks."
        )
        description.setObjectName("description")

        intro.addWidget(heading)
        intro.addWidget(description)

        root_layout.addLayout(intro)

        # MAIN CONTENT
        content = QHBoxLayout()
        content.setSpacing(18)

        # MLP CARD
        mlp_card, self.rows_mlp = self.create_model_card(
            "MLP",
            "MODEL 01",
            "blue"
        )

        # CNN CARD
        cnn_card, self.rows_cnn = self.create_model_card(
            "CNN",
            "MODEL 02",
            "purple"
        )

        # DRAWING CARD
        drawing_card = QFrame()
        drawing_card.setObjectName("card")

        drawing_layout = QVBoxLayout(drawing_card)
        drawing_layout.setContentsMargins(20, 20, 20, 20)
        drawing_layout.setSpacing(16)

        drawing_header = QHBoxLayout()

        drawing_title = QLabel("Drawing canvas")
        drawing_title.setObjectName("cardTitle")

        canvas_size = QLabel("280 × 280 PX")
        canvas_size.setObjectName("smallBadge")

        drawing_header.addWidget(drawing_title)
        drawing_header.addStretch()
        drawing_header.addWidget(canvas_size)

        drawing_layout.addLayout(drawing_header)

        self.drawing_widget = DrawingWidget()

        canvas_container = QHBoxLayout()
        canvas_container.addStretch()
        canvas_container.addWidget(self.drawing_widget)
        canvas_container.addStretch()

        drawing_layout.addLayout(canvas_container)

        hint = QLabel("Draw a digit using your mouse")
        hint.setObjectName("description")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)

        drawing_layout.addWidget(hint)

        self.button_clear = QPushButton("Clear canvas")
        self.button_clear.setObjectName("clearButton")
        self.button_clear.clicked.connect(self.clear_drawing)

        drawing_layout.addWidget(self.button_clear)

        content.addWidget(mlp_card, 1)
        content.addWidget(cnn_card, 1)
        content.addWidget(drawing_card, 1)

        root_layout.addLayout(content, 1)

        self.setCentralWidget(central)

        self.setStyleSheet("""
            QWidget#centralWidget {
                background-color: #0B1020;
                color: #E8EEF8;
                font-family: "Segoe UI";
            }

            QLabel {
                color: #E8EEF8;
            }

            QLabel#mainTitle {
                font-size: 19px;
                font-weight: 700;
                letter-spacing: 2px;
            }

            QLabel#subtitle {
                color: #71819B;
                font-size: 10px;
                letter-spacing: 2px;
            }

            QLabel#statusLabel {
                color: #65D6A0;
                background-color: #142B29;
                border-radius: 9px;
                padding: 8px 12px;
                font-size: 10px;
                font-weight: 600;
            }

            QLabel#heading {
                font-size: 27px;
                font-weight: 700;
            }

            QLabel#description {
                color: #8492A9;
                font-size: 12px;
            }

            QFrame#card {
                background-color: #141D30;
                border: 1px solid #26334A;
                border-radius: 16px;
            }

            QLabel#cardTitle {
                font-size: 16px;
                font-weight: 600;
            }

            QLabel#smallBadge {
                color: #91A1BA;
                background-color: #202D43;
                border-radius: 7px;
                padding: 6px 8px;
                font-size: 9px;
            }

            QLabel#digitLabel {
                color: #C6D1E2;
                font-size: 12px;
                min-width: 12px;
            }

            QLabel#probabilityLabel {
                color: #91A1BA;
                font-size: 10px;
            }

            QProgressBar {
                background-color: #27344A;
                border: none;
                border-radius: 3px;
                text-align: center;
            }

            QProgressBar::chunk {
                border-radius: 3px;
            }

            QProgressBar#blueProgress::chunk {
                background-color: #55B6FF;
            }

            QProgressBar#purpleProgress::chunk {
                background-color: #A98AFF;
            }

            QPushButton#clearButton {
                background-color: #263650;
                color: #E8EEF8;
                border: 1px solid #344661;
                border-radius: 9px;
                padding: 11px;
                font-size: 12px;
                font-weight: 600;
            }

            QPushButton#clearButton:hover {
                background-color: #344967;
            }

            QPushButton#clearButton:pressed {
                background-color: #1D2A40;
            }
        """)

    def create_model_card(self, name, badge_text, accent):
        card = QFrame()
        card.setObjectName("card")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 20, 18, 20)
        layout.setSpacing(15)

        header = QHBoxLayout()

        title = QLabel(name)
        title.setObjectName("cardTitle")

        badge = QLabel(badge_text)
        badge.setObjectName("smallBadge")

        header.addWidget(title)
        header.addStretch()
        header.addWidget(badge)

        layout.addLayout(header)

        rows = []

        for digit in range(10):
            row = ProbabilityRow(digit, accent)
            rows.append(row)
            layout.addWidget(row)

        layout.addStretch()

        return card, rows

    def setup_worker(self):
        self.thread = QThread(self)

        self.worker = PredictionWorker()
        self.worker.moveToThread(self.thread)

        self.prediction_requested.connect(self.worker.predict)

        self.worker.prediction_ready.connect(
            self.handle_predictions
        )

        self.thread.start()

    def setup_timer(self):
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_prediction)
        self.timer.start(100)

    def update_prediction(self):
        if not self.drawing_widget.has_drawing:
            return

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