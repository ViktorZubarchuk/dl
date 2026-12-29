import torch
import torch.nn as nn
from torch.optim import SGD
from train_utils import train_model, test_model
from torch.utils.data import DataLoader, TensorDataset
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))
from models.architectures import *

torch.manual_seed(42)

data_train = torch.load("data\\train.pt", weights_only=True)
data_test = torch.load("data\\test.pt", weights_only=True)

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

model_mlp = build_mlp()
model_cnn = build_cnn()

optimizer_mlp = SGD(model_mlp.parameters(), lr = 0.01)
optimizer_cnn = SGD(model_cnn.parameters(), lr = 0.01)

train_model(
    model = model_mlp,
    model_type = 'model_mlp',
    epochs = 10,
    optimizer=optimizer_mlp,
    loss_fn=nn.CrossEntropyLoss(),
    train_loader=train_loader
)
model_mlp.load_state_dict(
    torch.load('weights\\model_mlp.pth', weights_only=True)
)
test_model(model_mlp, 'model_mlp', loss_fn=nn.CrossEntropyLoss(), test_loader=test_loader)


train_model(
    model = model_cnn,
    model_type = 'model_cnn',
    epochs = 10,
    optimizer=optimizer_cnn,
    loss_fn=nn.CrossEntropyLoss(),
    train_loader=train_loader
)
model_cnn.load_state_dict(
    torch.load('weights\\model_cnn.pth', weights_only=True)
)
test_model(model_cnn, 'model_cnn', loss_fn=nn.CrossEntropyLoss(), test_loader=test_loader)

