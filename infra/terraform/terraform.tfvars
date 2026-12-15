# Cheap starting point: 2 regions x 2 workers.
# For the experiments: `make up CLUSTER=full`
regions = [
  { name = "europe-central2", zone = "europe-central2-a", workers = 2 },
  { name = "us-central1", zone = "us-central1-a", workers = 2 },
]
