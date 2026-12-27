import torch

from PySide6.QtCore import QObject, Signal, Slot

from models.architectures import build_mlp, build_cnn


class PredictionWorker(QObject):
    prediction_ready = Signal(int, object, object)

    def __init__(self):
        super().__init__()

        self.device = torch.device("cpu")

        self.model_mlp = build_mlp()
        self.model_cnn = build_cnn()

        self.model_mlp.load_state_dict(
            torch.load(
                "weights/model_mlp.pth",
                map_location=self.device,
                weights_only=True
            )
        )

        self.model_cnn.load_state_dict(
            torch.load(
                "weights/model_cnn.pth",
                map_location=self.device,
                weights_only=True
            )
        )

        self.model_mlp.eval()
        self.model_cnn.eval()

    @Slot(int, object)
    def predict(self, token, image_tensor):
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)

            mlp_input = image_tensor.flatten(start_dim=1)

            logits_mlp = self.model_mlp(mlp_input)
            logits_cnn = self.model_cnn(image_tensor)

            probs_mlp = torch.softmax(
                logits_mlp, dim=1
            )[0].tolist()

            probs_cnn = torch.softmax(
                logits_cnn, dim=1
            )[0].tolist()

        self.prediction_ready.emit(
            token,
            probs_mlp,
            probs_cnn
        )