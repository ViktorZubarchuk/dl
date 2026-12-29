import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(),
    nn.ReLU(),
    nn.Linear()
)