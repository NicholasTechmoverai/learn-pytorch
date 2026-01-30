import torch.nn as nn


class MnistModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Softmax(
            nn.Linear(input_dim, 784),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.net(x)
