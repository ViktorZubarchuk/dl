import torch
def train_model(model, epochs, lr, optimizer, loss_fn, train_loader):
    for epoch in range (epochs):
        precision, recall, f1 =  0, 0, 0
        total_correct, total = 0, 0
        tp, tn, fp, fn = 0, 0, 0, 0
        for messages, labels in train_loader:
            optimizer.zero_grad()
            y_pred_logits = model(messages).squeeze(1)
            loss = loss_fn(y_pred_logits, labels)
            loss.backward()
            optimizer.step()
            y_pred = (torch.sigmoid(y_pred_logits) >= 0.5).int()
            total += len(labels)
            total_correct += (y_pred == labels).sum()
            tp += ((y_pred == labels) & (y_pred == 1)).sum()
            tn += ((y_pred == labels) & (y_pred == 0)).sum()
            fp += ((y_pred != labels) & (y_pred == 1)).sum()
            fn += ((y_pred != labels) & (y_pred == 0)).sum()

        accuracy = total_correct / total
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0

        print(f'epoch = {epoch}\n'
              f'accuracy = {accuracy:.2f}\n'
              f'precision = {precision:.2f}\n'
              f'recall = {recall:.2f}\n'
              f'f1 = {f1:.2f}\n\n')

def test_model(model, test_loader):
    pass
