"""Run a Python script with mpirun, one process per VM. Use on the head node.

  python3 launch.py -- smoke.py
  python3 launch.py --dist europe-central2=3,us-central1=1 --order interleaved -- \
      train.py --mode torch --epochs 10 --lr 0.1 --train-prefix data/train --model-output model.npz

Rank 0 is always the head node. Region names only select VMs here; they are not
passed to the program, which has to discover the topology itself.
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
from itertools import zip_longest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def select(cluster, dist):
    regions = {}
    for host in cluster:
        regions.setdefault(host["region"], []).append(host)
    if not dist:
        return list(regions.values())
    groups = []
    for part in dist.split(","):
        name, count = part.split("=")
        if len(regions.get(name, [])) < int(count):
            sys.exit(f"{name}: asked for {count} workers, have {len(regions.get(name, []))}")
        groups.append(regions[name][: int(count)])
    return groups


def arrange(groups, order, seed, head):
    hosts = [h for g in groups for h in g]
    if order == "interleaved":
        hosts = [h for row in zip_longest(*groups) for h in row if h]
    elif order == "random":
        random.Random(seed).shuffle(hosts)
    if head not in hosts:
        sys.exit(f"--dist must include the head node's region ({head['region']})")
    hosts.remove(head)
    return [head] + hosts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dist", help="region=count,... (default: every worker)")
    p.add_argument("--order", choices=["grouped", "interleaved", "random"], default="grouped")
    p.add_argument("--seed", type=int, default=0, help="seed for --order random")
    p.add_argument("--port", default="29500")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("command", nargs="+", help="script.py and its arguments, after --")
    args = p.parse_args()

    cluster = json.loads((HERE / "cluster.json").read_text())
    hosts = arrange(select(cluster, args.dist), args.order, args.seed, cluster[0])
    for rank, h in enumerate(hosts):
        print(f"# rank {rank}: {h['name']} {h['ip']} {h['region']}", file=sys.stderr)

    hostfile = HERE / "hostfile"
    hostfile.write_text("".join(f"{h['ip']} slots=1\n" for h in hosts))
    cmd = [
        "mpirun", "-np", str(len(hosts)), "--hostfile", str(hostfile),
        "--map-by", "node", "--bind-to", "none", "--wdir", str(HERE),
        "--mca", "btl_tcp_if_include", "10.10.0.0/16",
        "--mca", "oob_tcp_if_include", "10.10.0.0/16",
        "--mca", "plm_rsh_no_tree_spawn", "1",
        "-x", f"MASTER_ADDR={hosts[0]['ip']}", "-x", f"MASTER_PORT={args.port}",
        "-x", "OMP_NUM_THREADS=1",
    ]
    if not args.dry_run:
        # Gloo resolves the hostname by default; pin it to the VPC interface instead.
        route = subprocess.check_output(["ip", "-o", "route", "get", "10.10.0.1"], text=True)
        cmd += ["-x", "GLOO_SOCKET_IFNAME=" + re.search(r"dev (\S+)", route)[1]]
    cmd += [str(HERE.parent / "venv/bin/python"), "-u", *args.command]
    if args.dry_run:
        print(" ".join(cmd))
        return
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
