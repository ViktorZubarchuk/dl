import torch
def accuracy(y_pred, y_true):
    preds = torch.argmax(y_pred, dim=1)
    correct = (preds == y_true).sum().item()
    accuracy = correct / y_true.size(0)
    return accuracy