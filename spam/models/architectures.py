import torch
import torch.nn as nn

def build_model(vocab_len):
    model = nn.Sequential(
        nn.Linear(vocab_len, 128),
        nn.ReLU(),
        nn.Linear(128 ,1)
    )
    return model