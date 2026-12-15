import torch
from torch import nn
import numpy as np
from sklearn import datasets, model_selection

class LogRegression(nn.Module):
  def __init__(self, size):
    super().__init__()
    self.w = nn.Parameter(torch.ones((size, )))
    self.b = nn.Parameter(torch.ones(1))

  def forward(self, x):
    x = self.w @ x + self.b
    x = torch.sigmoid(x)
    return x
  def predict(self, x):
    return self.forward(x) >= 0.5

D = 4
X, Y = datasets.make_classification(n_samples=1000, n_features= D, n_classes=2)
X_train, X_test, Y_train, Y_test = model_selection.train_test_split(X, Y, test_size=0.2, random_state=42)

num_epochs = 50

model = LogRegression(D)
lr = 0.01

# Note: Make sure 'data' is defined containing your training samples
for x, y in zip(X_train, Y_train):

  model.zero_grad()
  x = torch.tensor(x, dtype=torch.float32)
  y = torch.tensor(y, dtype=torch.float32)
  out = model(x)
  loss = nn.functional.binary_cross_entropy(out, y.unsqueeze(0))
  loss.backward()

  with torch.no_grad():
    model.w -= lr * model.w.grad
    model.b -= lr * model.b.grad

mistakes = 0
for x, y in zip(X_test, Y_test):
  x = torch.tensor(x, dtype=torch.float32)
  y = torch.tensor(y, dtype=torch.float32)
  out = model.predict(x)
  mistakes += out != y

print(1 - mistakes / len(X_test))