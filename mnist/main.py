import matplotlib.pyplot as plt
import torch
from torch.nn import Sequential, Linear, ReLU, Sigmoid, CrossEntropyLoss
from torch.optim import SGD
from dataset import train_data, test_data
from utils import accuracy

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
        print(f"Эпоха {epoch + 1}, loss = {loss.item():.4f}")
        print("Оценки:", [round(x, 3) for x in scores.tolist()])
        print("Предсказание:", scores.argmax().item(), "| Ответ:", y_train[0].item(), '\n\n')
    if (epoch == epochs - 1):
        acc = accuracy(y_pred, y_train)
        print(f'Accuracy = {round(acc, 3)}')

with torch.no_grad():
    y_pred = model(X_test)
    loss = loss_fn(y_pred, y_test)
    acc = accuracy(y_pred, y_test)
    print("Предсказание:", scores.argmax().item(), "| Ответ:", y_train[0].item(), '\n')
    
