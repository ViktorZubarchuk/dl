import torch
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage


def prepare_image(image: QImage):
    image = image.convertToFormat(
        QImage.Format.Format_Grayscale8
    )

    image = image.scaled(
        28,
        28,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation
    )

    pixels = []

    for y in range(28):
        for x in range(28):
            pixel = image.pixelColor(x, y).value()
            pixels.append(pixel / 255.0)

    tensor = torch.tensor(
        pixels,
        dtype=torch.float32
    )

    tensor = tensor.reshape(1, 1, 28, 28)

    return tensor