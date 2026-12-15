# 4 regions x 4 workers. Pick subsets per run with `--dist`, without recreating VMs.
regions = [
  { name = "europe-central2", zone = "europe-central2-a", workers = 4 },
  { name = "us-central1", zone = "us-central1-a", workers = 4 },
  { name = "europe-west4", zone = "europe-west4-a", workers = 4 },
  { name = "asia-southeast1", zone = "asia-southeast1-a", workers = 4 },
]
