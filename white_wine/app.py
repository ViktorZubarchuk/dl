import torch
import utils

torch.manual_seed(42)

X_train = torch.load("X_train.pt")
y_train = torch.load("y_train.pt")
X_test = torch.load("X_test.pt")
y_test = torch.load("y_test.pt")

W1 = torch.randn(11, 32, requires_grad=True)
b1 = torch.randn(32, requires_grad=True)
W2 = torch.randn(32, 1, requires_grad=True)
b2 = torch.randn(1, requires_grad=True)
n = 2000
lr = 0.01

for epoch in range(n + 1):
    y_pred = utils.relu(X_train @ W1 + b1) @ W2 + b2 
    loss = utils.calc_mse(y_pred = y_pred, y_true = y_train)
    loss.backward()
    with torch.no_grad():
        W1 -= lr * W1.grad
        b1 -= lr * b1.grad
        W2 -= lr * W2.grad
        b2 -= lr * b2.grad

    if epoch % 500 == 0:
        print(f'\n\nEpoch {epoch}, MSE: {loss:.3f}')

    W1.grad = None
    b1.grad = None
    W2.grad = None
    b2.grad = None

with torch.no_grad():
    y_pred = utils.relu(X_test @ W1 + b1) @ W2 + b2
    
test_mse = utils.calc_mse(y_pred = y_pred, y_true = y_test)
print(f'Test MSE: {test_mse:.3f}')