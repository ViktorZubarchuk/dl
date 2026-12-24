import matplotlib.pyplot as plt
import torch
from torch.nn import Sequential, Linear, ReLU, Sigmoid, CrossEntropyLoss
from torch.optim import SGD
from utils import accuracy

torch.manual_seed(42)

data_train = torch.load("train.pt", weights_only=True)
data_test = torch.load("test.pt", weights_only=True)
X_train, y_train = data_train["X"], data_train["y"]
X_test, y_test = data_test["X"], data_test["y"]

epochs = 1500
lr = 0.015
loss_fn = CrossEntropyLoss()
model = Sequential(Linear(784, 128), ReLU(), Linear(128, 10))
optimizer = SGD(model.parameters(), lr=lr)

for epoch in range(epochs):
    y_pred = model(X_train)
    loss = loss_fn(y_pred, y_train)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    if (epoch + 1) % 100 == 0:
        scores = y_pred[0].detach()
        print(f"[TRAIN] Эпоха {epoch + 1}, loss = {loss.item():.4f}")
        print("[TRAIN] Оценки:", [round(x, 3) for x in scores.tolist()])
        print("[TRAIN] Предсказание:", scores.argmax().item(), "| Ответ:", y_train[0].item(), '\n\n')

with torch.no_grad():
    y_pred_train = model(X_train)
    loss_train = loss_fn(y_pred_train, y_test)
    acc_train = accuracy(y_pred_train, y_train)
    print(f'[TRAIN] Loss = {round(loss_train, 3)}')
    print(f'[TRAIN] Accuracy = {round(acc_train, 3)}')
    y_pred_test = model(X_test)
    loss_test = loss_fn(y_pred_test, y_test)
    acc_test = accuracy(y_pred_test, y_test)
    print(f'[TRAIN] Loss = {round(loss_test, 3)}')
    print(f'[TEST] Accuracy = {round(acc_test, 3)}')
    
