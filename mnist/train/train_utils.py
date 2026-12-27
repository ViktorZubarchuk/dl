import torch

def train_model(model, model_type, epochs, optimizer, loss_fn, train_loader):
    print(model_type)
    model.train()
    for epoch in range(epochs):
        total_loss, correct, total = 0, 0, 0
        for images, labels in train_loader:
            if model_type == 'model_mlp':
                images = images.flatten(start_dim = 1)
            
            optimizer.zero_grad()
            y_pred = model(images)
            loss = loss_fn(y_pred, labels)
            loss.backward()
            optimizer.step()

            preds = y_pred.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)
            
        avg_loss = total_loss / total
        accuracy = correct / total
        print(
            f'[TRAIN] Эпоха {epoch + 1}\n',
            f'Loss = {avg_loss:.2f}\n',
            f'Accuracy = {accuracy:.2f}\n',
            f'Preds: {preds[0]} | True: {labels[0]}\n\n'
        )
    torch.save(model.state_dict(), f'weights\\{model_type}.pth')

def test_model(model, model_type, loss_fn, test_loader):
    print(model_type)
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            if model_type == 'model_mlp':
                images = images.flatten(start_dim = 1)
            y_pred = model(images)
            loss = loss_fn(y_pred, labels)
            
            preds = y_pred.argmax(dim = 1)
            correct += (preds == labels).sum().item()
            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)

    avg_loss = total_loss / total
    avg_accuracy = correct / total
    print(
        f'[TEST] Loss = {avg_loss:.2f}\n',
        f'[TEST] Accuracy = {avg_accuracy:.2f}\n\n'
    )
