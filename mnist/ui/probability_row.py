from PySide6.QtWidgets import (
    QWidget,
    QLabel,
    QHBoxLayout,
    QProgressBar
)


class ProbabilityRow(QWidget):
    def __init__(self, digit):
        super().__init__()

        self.label_digit = QLabel(str(digit))

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)

        self.label_text = QLabel("0.00%")

        layout = QHBoxLayout()
        layout.addWidget(self.label_digit)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.label_text)

        self.setLayout(layout)

    def set_probability(self, probability):
        percent = probability * 100

        self.progress_bar.setValue(round(percent))
        self.label_text.setText(f"{percent:.2f}%")