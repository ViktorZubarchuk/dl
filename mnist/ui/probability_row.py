from PySide6.QtWidgets import (
    QWidget,
    QLabel,
    QHBoxLayout,
    QProgressBar
)
from PySide6.QtCore import Qt

class ProbabilityRow(QWidget):
    def __init__(self, digit, accent="blue"):
        super().__init__()

        self.label_digit = QLabel(str(digit))
        self.label_digit.setObjectName("digitLabel")

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(7)

        if accent == "purple":
            self.progress_bar.setObjectName("purpleProgress")
        else:
            self.progress_bar.setObjectName("blueProgress")

        self.label_text = QLabel("0.00%")
        self.label_text.setObjectName("probabilityLabel")
        self.label_text.setFixedWidth(55)
        self.label_text.setAlignment(
            Qt.AlignmentFlag.AlignRight |
            Qt.AlignmentFlag.AlignVCenter
        )

        layout = QHBoxLayout()
        layout.setContentsMargins(0, 3, 0, 3)
        layout.setSpacing(10)

        layout.addWidget(self.label_digit)
        layout.addWidget(self.progress_bar, 1)
        layout.addWidget(self.label_text)

        self.setLayout(layout)

    def set_probability(self, probability):
        percent = probability * 100

        self.progress_bar.setValue(round(percent))
        self.label_text.setText(f"{percent:.2f}%")