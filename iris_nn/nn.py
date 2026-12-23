import torch
from torch.nn import Sequential, ReLU, Linear, CrossEntropyLoss
from torch.optim import SGD
torch.manual_seed(42)

X = torch.load('data.pt')
y = torch.load('target.pt')

X_train, X_test = X[:100], X[100:]
y_train, y_test = y[:100], y[100:]

n = 1000
lr = 0.01
loss_fn = CrossEntropyLoss()

models = {
    'small_model': Sequential(Linear(4, 4), ReLU(), Linear(4,3)),
    'norm_model': Sequential(Linear(4, 8), ReLU(), Linear(8, 3)),
    'big_model': Sequential(Linear(4, 16), ReLU(), Linear(16, 32), ReLU(), Linear(32, 3)),
    'lin_model': Sequential(Linear(4, 8,), Linear(8,3))
}
# на маленьком датасете более сложная модель чаще переобучается и хуже обобщает.

for model_name, model in models.items():
    print(f'\n\n {model_name}')
    optimizer = SGD(model.parameters(), lr=lr)

    for epoch in range(n):
        y_pred = model(X_train)
        loss = loss_fn(y_pred, y_train)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if epoch%100 == 0:
            print(f'epoch: {epoch}, loss: {loss:.3f}')
            
    accuracy = (model(X_test).argmax(1) == y_test).sum() / len(y_test) * 100
    print(f'Test accuracy: {accuracy:.3f}%')
