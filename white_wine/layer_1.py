import torch
import utils

torch.manual_seed(42)

X_train = torch.load('X_train.pt')
X_test = torch.load('X_test.pt')
y_train = torch.load('y_train.pt')
y_test = torch.load('y_test.pt')

W = torch.rand(11, 1, requires_grad=True)
b = torch.rand(1, requires_grad=True)
n = 2000
lr = 0.01

for epoch in range(n+1):
    y_pred = (X_train @ W) + b
    loss = utils.calc_mse(y_pred = y_pred, y_true=y_train)
    loss.backward()
    with torch.no_grad():
        W -= lr * W.grad
        b -= lr * b.grad

    if epoch % 500 == 0:
        print(f'\n\nEpoch {epoch}, MSE: {loss:.3f}')
        # print(f'W.grad: {W.grad}')
        # print(f'b.grad: {b.grad}\n')
        # print(f'W: {W}')
        # print(f'b: {b}')

    W.grad = None
    b.grad = None

with torch.no_grad():
    y_pred = X_test @ W + b

test_mse = utils.calc_mse(y_pred=y_pred, y_true=y_test)
print(f'Test MSE: {test_mse:.3f}')
