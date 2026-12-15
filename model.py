import torch
from torch import nn


class LogRegression(nn.Module):
  def __init__(self, size):
    super().__init__()
    self.w = nn.Parameter(torch.zeros(size, dtype=torch.float32))
    self.b = nn.Parameter(torch.zeros((), dtype=torch.float32))

  def forward(self, x):
    """Return the raw score z = xw + b; the probability is sigmoid(z)."""
    return x @ self.w + self.b

  def predict(self, x):
    # sigmoid(z) >= 0.5 exactly when z >= 0
    return self.forward(x) >= 0
