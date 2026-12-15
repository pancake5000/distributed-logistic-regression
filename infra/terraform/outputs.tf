output "head_ip" {
  value = google_compute_instance.worker["bml-0-0"].network_interface[0].access_config[0].nat_ip
}

output "workers" {
  value = { for name, w in google_compute_instance.worker : name => "${local.workers[name].region} ${w.network_interface[0].network_ip}" }
}
