import torch
import torch.nn as nn
from torch.optim import SGD
from torch.utils.data import DataLoader, TensorDataset
from models.architectures import build_model
from train.train_utils import train_model

torch.manual_seed(42)

vocab = torch.load('data\\vocabulary.pt')
data_train = torch.load("data\\train.pt", weights_only=True)
data_test = torch.load("data\\test.pt", weights_only=True)
spam_count = (data_train['y'] == 1).sum().item()
ham_count = (data_train['y'] == 0).sum().item()

train_dataset = TensorDataset(
    data_train["X"],
    data_train["y"]
)

test_dataset = TensorDataset(
    data_test["X"],
    data_test["y"]
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

model = build_model(len(vocab))
lr = 0.01
optimizer = SGD(model.parameters(), lr=lr)
pos_weight = torch.tensor([ham_count / spam_count])

train_model(model = model, epochs = 10, lr = lr, optimizer = optimizer, loss_fn = nn.BCEWithLogitsLoss(pos_weight = pos_weight), train_loader = train_loader)

