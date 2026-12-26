import tkinter as tk
import torch
import torch.nn as nn
import torch.nn.functional as F
from models import MODEL_MLP, MODEL_CNN
from PIL import Image, ImageDraw

# Устройство
device = torch.device("cpu")

# Модеи
model_mlp = MODEL_MLP
model_cnn = MODEL_CNN

# Загружаем обученные веса
model_mlp.load_state_dict(
    torch.load("model_mlp.pth", map_location=device, weights_only=True)
)

model_cnn.load_state_dict(
    torch.load("model_cnn.pth", map_location=device, weights_only=True)
)

model_mlp.eval()
model_cnn.eval()


# Окно программы
root = tk.Tk()
root.title("MNIST - Draw a digit")
root.geometry("500x600")

# Холст для рисования
canvas_size = 280

canvas = tk.Canvas(
    root,
    width=canvas_size,
    height=canvas_size,
    bg="black",
    cursor="cross"
)

canvas.pack(pady=20)


# Изображение для нейросети
image = Image.new("L", (canvas_size, canvas_size), 0)
draw = ImageDraw.Draw(image)

last_x = None
last_y = None


# Рисование мышкой
def start_draw(event):
    global last_x, last_y
    last_x = event.x
    last_y = event.y


def draw_digit(event):
    global last_x, last_y

    if last_x is not None and last_y is not None:
        canvas.create_line(
            last_x, last_y,
            event.x, event.y,
            fill="white",
            width=20,
            capstyle=tk.ROUND,
            smooth=True
        )

        draw.line(
            (last_x, last_y, event.x, event.y),
            fill=255,
            width=20
        )

    last_x = event.x
    last_y = event.y


def stop_draw(event):
    global last_x, last_y
    last_x = None
    last_y = None


canvas.bind("<Button-1>", start_draw)
canvas.bind("<B1-Motion>", draw_digit)
canvas.bind("<ButtonRelease-1>", stop_draw)


# Предсказание
def predict():
    # Преобразуем рисунок в 28x28
    img = image.resize((28, 28), Image.Resampling.LANCZOS)

    # PIL -> Tensor
    x = torch.tensor(
        list(img.getdata()),
        dtype=torch.float32
    ).reshape(1, 1, 28, 28) / 255.0

    with torch.no_grad():

        # MLP
        mlp_input = x.flatten(start_dim=1)
        mlp_output = model_mlp(mlp_input)
        mlp_probs = F.softmax(mlp_output, dim=1)

        # CNN
        cnn_output = model_cnn(x)
        cnn_probs = F.softmax(cnn_output, dim=1)

    mlp_digit = mlp_probs.argmax(dim=1).item()
    cnn_digit = cnn_probs.argmax(dim=1).item()

    mlp_confidence = mlp_probs[0, mlp_digit].item() * 100
    cnn_confidence = cnn_probs[0, cnn_digit].item() * 100

    result.config(
        text=(
            f"MLP предсказывает: {mlp_digit}\n"
            f"Уверенность: {mlp_confidence:.2f}%\n\n"
            f"CNN предсказывает: {cnn_digit}\n"
            f"Уверенность: {cnn_confidence:.2f}%"
        )
    )


# Очистка холста
def clear():
    canvas.delete("all")

    draw.rectangle(
        (0, 0, canvas_size, canvas_size),
        fill=0
    )

    result.config(text="Нарисуй цифру!")


# Кнопки
predict_button = tk.Button(
    root,
    text="Предсказать",
    command=predict,
    font=("Arial", 14)
)

predict_button.pack(pady=10)

clear_button = tk.Button(
    root,
    text="Очистить",
    command=clear,
    font=("Arial", 12)
)

clear_button.pack(pady=5)


# Результат
result = tk.Label(
    root,
    text="Нарисуй цифру!",
    font=("Arial", 16),
    justify="center"
)

result.pack(pady=20)


root.mainloop()
