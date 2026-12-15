locals {
  ssh_user = "bml"

  workers = merge([
    for ri, r in var.regions : {
      for i in range(r.workers) : "bml-${ri}-${i}" => {
        region = r.name
        zone   = r.zone
      }
    }
  ]...)
}

resource "google_compute_network" "bml" {
  name                    = "bml"
  auto_create_subnetworks = false
}

# A VPC is global, so workers in different regions reach each other on internal IPs.
resource "google_compute_subnetwork" "bml" {
  for_each      = { for i, r in var.regions : r.name => i }
  name          = "bml-${each.key}"
  region        = each.key
  network       = google_compute_network.bml.id
  ip_cidr_range = "10.10.${each.value}.0/24"
}

# mpirun and gloo both use random ports, so everything is open between workers.
resource "google_compute_firewall" "internal" {
  name          = "bml-internal"
  network       = google_compute_network.bml.name
  source_ranges = ["10.10.0.0/16"]
  allow {
    protocol = "all"
  }
}

resource "google_compute_firewall" "ssh" {
  name          = "bml-ssh"
  network       = google_compute_network.bml.name
  source_ranges = var.ssh_source_ranges
  allow {
    protocol = "tcp"
    ports    = ["22"]
  }
}

data "google_compute_image" "ubuntu" {
  project = "ubuntu-os-cloud"
  family  = "ubuntu-2404-lts-amd64" # ships Python 3.12
}

resource "google_compute_instance" "worker" {
  for_each       = local.workers
  name           = each.key
  zone           = each.value.zone
  machine_type   = var.machine_type
  desired_status = "RUNNING" # `make up` restarts preempted VMs

  boot_disk {
    initialize_params {
      image = data.google_compute_image.ubuntu.self_link
      size  = var.disk_gb
      type  = "pd-balanced"
    }
  }

  network_interface {
    subnetwork = google_compute_subnetwork.bml[each.value.region].id
    access_config {}
  }

  scheduling {
    provisioning_model          = var.spot ? "SPOT" : "STANDARD"
    preemptible                 = var.spot
    automatic_restart           = false
    on_host_maintenance         = var.spot ? "TERMINATE" : "MIGRATE"
    instance_termination_action = "STOP"
    max_run_duration {
      seconds = var.max_run_hours * 3600
    }
  }

  metadata = {
    ssh-keys               = "${local.ssh_user}:${trimspace(file(var.ssh_public_key_file))}"
    block-project-ssh-keys = "true"
    enable-oslogin         = "FALSE"
  }

  lifecycle {
    ignore_changes = [boot_disk[0].initialize_params[0].image] # a new image must not rebuild the cluster
  }
}

resource "local_file" "inventory" {
  filename        = "${path.module}/../ansible/inventory.ini"
  file_permission = "0644"
  content = templatefile("${path.module}/inventory.tftpl", {
    ssh_user = local.ssh_user
    workers  = google_compute_instance.worker
    regions  = { for name, w in local.workers : name => w.region }
  })
}
