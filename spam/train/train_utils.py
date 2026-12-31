import torch
def train_model(model, epochs, lr, optimizer, loss_fn, train_loader):
    for epoch in range (epochs):
        accuracy, precision, recall =  0, 0, 0
        tp, tn, fp, fn = 0, 0, 0, 0
        for messages, labels in train_loader:
            optimizer.zero_grad()
            y_pred_logits = model(messages).squeeze(1)
            loss = loss_fn(y_pred_logits, labels)
            loss.backward()
            optimizer.step()
            y_pred = (torch.sigmoid(y_pred_logits) >= 0.5).int()
            tp += ((y_pred == labels) & (y_pred == 1)).sum()
            tn += ((y_pred == labels) & (y_pred == 0)).sum()
            fp += ((y_pred != labels) & (y_pred == 1)).sum()
            fn += ((y_pred != labels) & (y_pred == 0)).sum()
            

        precision = tp / (tp + fp)
        recall = tp / (tp + fn)

        print(f'epoch = {epoch}'
              f'precision = {precision}'
              f'recall = {recall}')

