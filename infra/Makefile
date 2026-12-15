# CLUSTER=full uses terraform/full.tfvars; the default is terraform/terraform.tfvars.
# Pass the same CLUSTER to plan, up and down.
CLUSTER ?=
TF      := terraform -chdir=terraform
TFVARS   = $(if $(CLUSTER),-var-file=$(CLUSTER).tfvars) -var 'ssh_source_ranges=["$(shell curl -4fsS https://checkip.amazonaws.com)/32"]'
PLAY    := cd ansible && ansible-playbook
SSH      = ssh -i .ssh/id_ed25519 -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR bml@$$($(TF) output -raw head_ip)

.PHONY: init plan up setup sync smoke run netem-on netem-off ssh down

.ssh/id_ed25519:
	mkdir -p -m 700 .ssh
	ssh-keygen -q -t ed25519 -N "" -C bml -f $@

init: .ssh/id_ed25519
	$(TF) init

plan: init
	$(TF) plan $(TFVARS)

up: init            ## create (or restart) the VMs, then configure them
	$(TF) apply $(TFVARS)
	$(MAKE) setup

setup:
	$(PLAY) setup.yml

sync:               ## push code changes
	$(PLAY) sync.yml

smoke:
	$(SSH) 'cd bml && python3 launch.py -- smoke.py'

run:                ## make run ARGS="--dist europe-central2=2 -- train.py --mode torch ..."
	$(SSH) 'cd bml && python3 launch.py $(ARGS)'

netem-on:           ## make netem-on NETEM="-e groups_n=2 -e rtt_ms=100 -e rate_mbit=200"
	$(PLAY) netem.yml $(NETEM)

netem-off:
	$(PLAY) netem.yml -e state=absent

ssh:
	$(SSH)

down:               ## delete everything
	$(TF) destroy $(TFVARS)
