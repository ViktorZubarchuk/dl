import torch
from torch.nn import Sequential, Linear, ReLU, Sigmoid, CrossEntropyLoss
from torch.optim import SGD
from dataset import train_data, test_data

epochs = 500
lr = 0.01

loss_fn = CrossEntropyLoss()
model = Sequential(Linear(784, 128), ReLU(), Linear(128, 10))
optimizer = SGD(model.parameters(), lr=lr)

data = torch.load("train.pt", weights_only=True)
X_train, y_train = data["X"], data["y"]

for epoch in range(epochs):
    y_pred = model(X_train)
    loss = loss_fn(y_pred, y_train)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    if epoch % 10 == 0:
        scores = y_pred[0].detach()
        print(f"Эпоха {epoch + 1}, loss = {loss.item():.4f}")
        print("Оценки:", [round(x, 3) for x in scores.tolist()])
        print("Предсказание:", scores.argmax().item(), "| Ответ:", y_train[0].item(), '\n\n')

