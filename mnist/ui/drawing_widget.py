from PySide6.QtWidgets import QWidget
from PySide6.QtGui import QImage, QPainter, QPen
from PySide6.QtCore import Qt


class DrawingWidget(QWidget):
    def __init__(self):
        super().__init__()

        self.image = QImage(
            280, 280,
            QImage.Format.Format_Grayscale8
        )
        self.image.fill(Qt.GlobalColor.black)

        self.setFixedSize(280, 280)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setStyleSheet("""
            background-color: #050914;
            border: 1px solid #29364B;
            border-radius: 12px;
        """)

        self.pen = QPen(Qt.GlobalColor.white)
        self.pen.setWidth(15)
        self.pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        self.pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)

        self.last_point = None
        self.has_drawing = False

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.last_point = event.position().toPoint()
            self.has_drawing = True

            painter = QPainter(self.image)
            painter.setPen(self.pen)
            painter.drawPoint(self.last_point)
            painter.end()

            self.update()

    def mouseMoveEvent(self, event):
        if (
            self.last_point is not None
            and event.buttons() & Qt.MouseButton.LeftButton
        ):
            current_point = event.position().toPoint()

            painter = QPainter(self.image)
            painter.setPen(self.pen)
            painter.drawLine(self.last_point, current_point)
            painter.end()

            self.last_point = current_point
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.last_point = None

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawImage(0, 0, self.image)
        painter.end()

    def clear(self):
        self.has_drawing = False
        self.last_point = None
        self.image.fill(Qt.GlobalColor.black)
        self.update()