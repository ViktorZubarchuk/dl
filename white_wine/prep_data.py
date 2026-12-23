import torch

white_wine = torch.load('wine-white.pt')
index = torch.randperm(white_wine.shape[0]) 
white_wine = white_wine[index]

X, y = white_wine[:, :-1], white_wine[:, -1:]

X_train, X_test = X[:1200], X[1200:]
y_train, y_test = y[:1200], y[1200:]

mean = X_train.mean()
std = X_train.std()

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

torch.save(X_train, 'X_train.pt')
torch.save(X_test, 'X_test.pt')
torch.save(y_train, 'y_train.pt')
torch.save(y_test, 'y_test.pt')
torch.save(mean, 'mean.pt')
torch.save(std, 'std.pt')