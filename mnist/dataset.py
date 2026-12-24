import torch
import torchvision
from torchvision.transforms import ToTensor

train_data = torchvision.datasets.MNIST(
    root = '.\\data',
    train=True,
    download=True,
    transform=ToTensor()
)

test_data = torchvision.datasets.MNIST(
    root = '.\\data',
    train=False,
    download=True,
    transform=ToTensor()
)

X_train = torch.stack([train_data[i][0] for i in range(len(train_data))]).flatten(start_dim=1)
y_train = torch.tensor([train_data[i][1] for i in range(len(train_data))], dtype=torch.long)
X_test = torch.stack([test_data[i][0] for i in range(len(test_data))]).flatten(start_dim=1)
y_test = torch.tensor([test_data[i][1] for i in range(len(test_data))], dtype=torch.long)
torch.save({"X": X_train, "y": y_train}, "train.pt")
torch.save({"X": X_test, "y": y_test}, "test.pt")