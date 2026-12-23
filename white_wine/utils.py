import torch
def calc_mse(y_pred, y_true):
    return ((y_pred - y_true)**2).mean()

def relu(x):
    return torch.maximum(x, torch.zeros_like(x))
