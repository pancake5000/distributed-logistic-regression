variable "project" {
  type    = string
  default = "single-cistern-304609"
}

variable "regions" {
  description = "Worker placement. The first worker of the first region is the head node (rank 0)."
  type = list(object({
    name    = string
    zone    = string
    workers = number
  }))

  validation {
    condition     = length(var.regions) >= 1 && length(var.regions) <= 4
    error_message = "The assignment uses one to four regions."
  }
  validation {
    condition     = length(distinct(var.regions[*].name)) == length(var.regions)
    error_message = "List each region once."
  }
  validation {
    condition     = alltrue([for r in var.regions : r.workers >= 1 && r.workers <= 8])
    error_message = "Use 1-8 workers per region (quota: 8 external IPs per region)."
  }
  validation {
    condition     = sum(var.regions[*].workers) <= 32
    error_message = "At most 32 workers in total (quota: CPUS_ALL_REGIONS = 32)."
  }
}

variable "machine_type" {
  type    = string
  default = "t2d-standard-1"
}

variable "spot" {
  type    = bool
  default = true
}

variable "max_run_hours" {
  description = "Cost safety net: GCP stops each VM after this many hours."
  type        = number
  default     = 6
}

variable "disk_gb" {
  type    = number
  default = 15
}

variable "ssh_source_ranges" {
  description = "CIDRs allowed to SSH in. The Makefile fills in your current public IP."
  type        = list(string)
}

variable "ssh_public_key_file" {
  type    = string
  default = "../.ssh/id_ed25519.pub"
}
