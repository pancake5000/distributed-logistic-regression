import argparse

import numpy as np
import torch

from model import LogRegression


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--model-input", required=True)
  parser.add_argument("--test-file", required=True)
  parser.add_argument("--output", required=True)
  args = parser.parse_args()

  with np.load(args.model_input) as saved:
    model = LogRegression(saved["w"].shape[0])
    model.load_state_dict({"w": torch.from_numpy(saved["w"]), "b": torch.tensor(saved["b"])})
  with np.load(args.test_file) as data:
    X = torch.from_numpy(data["X"].astype(np.float32, copy=False))

  with torch.no_grad():
    predictions = model.predict(X).numpy().astype(np.int64)
  # An open file keeps the exact name; np.save would append .npy to a path.
  with open(args.output, "wb") as f:
    np.save(f, predictions)


if __name__ == "__main__":
  main()
